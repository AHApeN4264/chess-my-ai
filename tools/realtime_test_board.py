import argparse
import ctypes
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request

import chess
import chess.svg


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Chess REALTIME local benchmark</title>
<style>body{margin:0;background:#1c2636;color:#f0f4fb;font:18px system-ui}header{padding:16px 24px;height:48px}#board{width:640px;height:640px;margin:20px 40px;touch-action:none}#board svg{display:block;width:640px;height:640px}#status{margin:16px 40px}button{font:inherit;padding:8px 20px;margin-left:20px}</style></head>
<body><header>REALTIME / FAST — локальная доска<button id="reset">Новая партия</button></header><div id="board"></div><div id="status"></div>
<script>
let revision=-1,busy=false,down=null;
const board=document.getElementById('board'),status=document.getElementById('status');
async function refresh(){if(busy)return;busy=true;try{const s=await(await fetch('/state',{cache:'no-store'})).json();if(s.revision!==revision){const response=await fetch('/board.svg?revision='+s.revision,{cache:'no-store'});const svg=await response.text();board.innerHTML=svg;revision=s.revision;status.textContent='Ход: '+s.turn+' | полуходов: '+s.plies+' | '+s.result;requestAnimationFrame(()=>requestAnimationFrame(()=>fetch('/present',{method:'POST',body:JSON.stringify({revision:s.revision})})));}}finally{busy=false;}}
function square(e){const r=board.getBoundingClientRect();const col=Math.floor((e.clientX-r.left)*8/r.width),row=Math.floor((e.clientY-r.top)*8/r.height);return col>=0&&col<8&&row>=0&&row<8?(7-row)*8+col:null;}
board.addEventListener('mousedown',e=>{down=square(e);e.preventDefault();});
board.addEventListener('mouseup',async e=>{const to=square(e);if(to===null||down===null)return;const from=down;down=null;await fetch(from===to?'/click':'/move',{method:'POST',body:JSON.stringify(from===to?{square:to}:{from,to})});refresh();});
document.getElementById('reset').onclick=async()=>{await fetch('/reset',{method:'POST',body:'{}'});refresh();};
setInterval(refresh,16);refresh();
</script></body></html>"""


class TestBoard:
    def __init__(self):
        self.lock = threading.RLock()
        self.board = chess.Board()
        self.selected = None
        self.revision = 1
        self.events = []
        self.presented = {}
        self.wrong_inputs = 0
        self.games = []

    def state(self):
        with self.lock:
            return {"fen": self.board.fen(), "revision": self.revision,
                    "selected": self.selected, "plies": len(self.board.move_stack),
                    "turn": "white" if self.board.turn else "black",
                    "result": self.board.result(claim_draw=True), "wrong_inputs": self.wrong_inputs,
                    "events": list(self.events), "presented": dict(self.presented), "games": self.games}

    def push(self, move, source):
        if move not in self.board.legal_moves:
            self.wrong_inputs += 1
            return False
        before = self.board.fen()
        self.board.push(move)
        self.selected = None
        self.revision += 1
        self.events.append({"revision": self.revision, "move": move.uci(), "source": source,
                            "fen_before": before, "fen_after": self.board.fen(),
                            "requested_ns": time.perf_counter_ns()})
        return True


def _create_server(port):
    model = TestBoard()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, mime="application/json", status=200):
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            route = self.path.split("?")[0]
            if route == "/":
                self.send(PAGE, "text/html; charset=utf-8")
            elif route == "/state":
                self.send(json.dumps(model.state()))
            elif route == "/board.svg":
                with model.lock:
                    fill = {model.selected: "#e9c85088"} if model.selected is not None else {}
                    self.send(chess.svg.board(model.board, size=640, coordinates=False,
                                              fill=fill, colors={"square light": "#f0d9b5", "square dark": "#b58863"}),
                              "image/svg+xml")
            else:
                self.send("{}", status=404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with model.lock:
                if self.path == "/reset":
                    if model.board.move_stack:
                        model.games.append({"fen": model.board.fen(), "result": model.board.result(claim_draw=True),
                                            "plies": len(model.board.move_stack)})
                    model.board = chess.Board(payload.get("fen", chess.STARTING_FEN))
                    model.selected = None
                    model.revision += 1
                elif self.path == "/present":
                    model.presented.setdefault(str(payload["revision"]), time.perf_counter_ns())
                elif self.path == "/opponent":
                    model.push(chess.Move.from_uci(payload["move"]), "opponent")
                elif self.path == "/click":
                    sq = int(payload["square"])
                    if model.selected is None:
                        piece = model.board.piece_at(sq)
                        if piece is not None and piece.color == model.board.turn:
                            model.selected = sq
                            model.revision += 1
                    else:
                        move = chess.Move(model.selected, sq)
                        piece = model.board.piece_at(model.selected)
                        if piece and piece.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7):
                            move.promotion = chess.QUEEN
                        model.push(move, "physical-input")
                elif self.path == "/move":
                    move = chess.Move(int(payload["from"]), int(payload["to"]))
                    piece = model.board.piece_at(move.from_square)
                    if piece and piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
                        move.promotion = chess.QUEEN
                    model.push(move, "physical-input")
                else:
                    self.send("{}", status=404)
                    return
            self.send(json.dumps(model.state()))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, model


def serve(port):
    server, _model = _create_server(port)
    print(f"http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


def show_window(port, wx=200, wy=120):
    import threading as _threading
    _server, _model = _create_server(port)
    _threading.Thread(target=_server.serve_forever, daemon=True,
                      name="test-board-server").start()
    print(f"http://127.0.0.1:{port} + window", flush=True)
    import tkinter as tk
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except OSError:
        pass
    root = tk.Tk()
    root.title("Chess REALTIME local screen benchmark")
    root.geometry(f"760x840+{int(wx)}+{int(wy)}")
    root.configure(bg="#1c2636")
    root.attributes("-topmost", True)
    canvas = tk.Canvas(root, width=640, height=640, highlightthickness=0)
    canvas.place(x=40, y=90)
    status = tk.StringVar(value="REALTIME / FAST")
    tk.Label(root, textvariable=status, bg="#1c2636", fg="#f0f4fb", font=("Segoe UI", 14)).place(x=40, y=20)
    revision, down = [-1], [None]

    def request(route, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=data), timeout=1) as response:
            return json.loads(response.read())

    busy = [False]

    def refresh():
        if busy[0]:
            root.after(16, refresh)
            return
        busy[0] = True
        try:
            state = request("/state")
            if state["revision"] != revision[0]:
                board = chess.Board(state["fen"])
                canvas.delete("all")
                for square in chess.SQUARES:
                    col, row = chess.square_file(square), 7 - chess.square_rank(square)
                    color = "#f0d9b5" if (row + col) % 2 == 0 else "#b58863"
                    if state["selected"] == square:
                        color = "#c9c252"
                    canvas.create_rectangle(col * 80, row * 80, (col + 1) * 80, (row + 1) * 80, fill=color, outline=color)
                    piece = board.piece_at(square)
                    if piece:
                        glyph = piece.unicode_symbol()
                        canvas.create_text(col * 80 + 40, row * 80 + 40, text=glyph,
                                           fill="#fffaf2" if piece.color else "#101318",
                                           font=("Segoe UI Symbol", 52))
                revision[0] = state["revision"]
                status.set(f"REALTIME / FAST | {state['turn']} | полуходов: {state['plies']} | {state['result']}")
                root.update_idletasks()
                request("/present", {"revision": revision[0]})
        except Exception as exc:
            status.set(str(exc))
        finally:
            busy[0] = False
        root.after(16, refresh)

    def square(event):
        col, row = event.x // 80, event.y // 80
        return chess.square(col, 7 - row) if 0 <= col < 8 and 0 <= row < 8 else None

    def release(event):
        to = square(event)
        if down[0] is not None and to is not None:
            request("/click" if down[0] == to else "/move",
                    {"square": to} if down[0] == to else {"from": down[0], "to": to})
        down[0] = None

    canvas.bind("<ButtonPress-1>", lambda event: down.__setitem__(0, square(event)))
    canvas.bind("<ButtonRelease-1>", release)
    root.after(16, refresh)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--wx", type=int, default=200)
    parser.add_argument("--wy", type=int, default=120)
    args = parser.parse_args()
    if args.window:
        show_window(args.port, args.wx, args.wy)
    else:
        serve(args.port)
