import json
import shutil
import subprocess
import unittest
from pathlib import Path


class TestWebStateOrdering(unittest.TestCase):
    def test_promotion_destinations_are_unique_and_all_old_markers_are_removed(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js unavailable")
        page = (Path(__file__).resolve().parents[1] / "gui" / "index.html").read_text(encoding="utf-8")
        start = page.index("    function renderPieces(")
        end = page.index("    function onSquareClick(", start)
        script = """
const assert = require('node:assert/strict');
let gameState = {fen:'8/8/8/8/8/8/8/8 w - - 0 1'}, hintMoveUci = null;
let selectedSquare = 'b7';
let validMovesForSelected = ['b7b8q','b7b8r','b7b8b','b7b8n','b7c8q','b7c8r','b7c8b','b7c8n'];
const squares = new Map();
function marker(owner) { return {remove(){owner.markers.splice(owner.markers.indexOf(this),1);}}; }
for (let file of 'abcdefgh') for (let rank of '12345678') {
  const square = {markers:[], classList:{add(){},remove(){}},
    querySelector(){return null;}, querySelectorAll(){return [...this.markers];},
    appendChild(item){ item.remove = () => this.markers.splice(this.markers.indexOf(item),1); this.markers.push(item); }};
  square.markers = Array.from({length:4},()=>marker(square));
  squares.set(file+rank,square);
}
const document = {querySelectorAll(){return [...squares.values()];},
  querySelector(selector){return squares.get(selector.match(/data-square="([a-h][1-8])"/)[1]);},
  createElement(){return {};}};
""" + page[start:end] + """
renderPieces();
assert.equal(squares.get('b8').markers.length,1);
assert.equal(squares.get('c8').markers.length,1);
assert.equal([...squares.values()].reduce((n,s)=>n+s.markers.length,0),2);
selectedSquare = null; validMovesForSelected = [];
renderPieces();
assert.equal([...squares.values()].reduce((n,s)=>n+s.markers.length,0),0);
"""
        result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_delayed_animation_and_cached_switch_preserve_latest_position(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js unavailable")
        page = (Path(__file__).resolve().parents[1] / "gui" / "index.html").read_text(encoding="utf-8")
        start = page.index("    function updateGameStateImmediate(")
        end = page.index("    function showMatchResultCard(", start)
        script = """
const assert = require('node:assert/strict');
let activeGameId = 'game_2', renderedGameId = null, gameState = null;
let matchStartMs = 0, autoRestartEnabled = false, autoRestartTimer = null;
const gameStateCache = new Map(), _lastStateByGame = new Map();
const rendered = [];
const elements = new Map();
const document = {getElementById(id) {
  if (!elements.has(id)) elements.set(id, {style:{}, classList:{add(){},remove(){}}});
  return elements.get(id);
}};
function renderPieces() { rendered.push(gameState.fen); }
function renderClocks() {}
function updateEvalBar() {}
function renderMovesList() {}
function renderCaptured() {}
function formatDurationText() {return '';}
function updateStatusBadge() {}
""" + page[start:end] + """
const state = (revision, fen) => ({revision, fen, move_history:[], is_game_over:false});
updateGameStateImmediate(state(22, 'before-opponent'));
updateGameStateImmediate(state(23, 'after-opponent'));
updateGameStateImmediate(state(22, 'delayed-own-animation'));
assert.equal(gameState.fen, 'after-opponent');
assert.equal(gameStateCache.get('game_2').revision, 23);
updateGameStateImmediate(state(23, 'after-opponent'));
assert.equal(rendered.length, 2);
activeGameId = 'default';
updateGameStateImmediate(state(5, 'other-game'));
activeGameId = 'game_2';
updateGameStateImmediate(gameStateCache.get('game_2'), 'game_2');
assert.equal(gameState.fen, 'after-opponent');
assert.equal(rendered.length, 4);
updateGameStateImmediate(state(24, 'new-startpos'));
assert.equal(gameState.fen, 'new-startpos');
console.log(JSON.stringify({rendered, final_revision:_lastStateByGame.get('game_2')}));
"""
        result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["final_revision"], 24)


if __name__ == "__main__":
    unittest.main()
