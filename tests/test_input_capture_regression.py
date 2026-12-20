import ast
import json
import os
import sys
import time
import types
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1].joinpath('screen_autoplay.py').read_text(encoding='utf-8')
TREE = ast.parse(SOURCE)

def method(cls_name, method_name, globals_dict):
    cls = next(x for x in TREE.body if isinstance(x, ast.ClassDef) and x.name == cls_name)
    fn = next(x for x in cls.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == method_name)
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    ns = dict(globals_dict)
    exec(compile(module, '<method>', 'exec'), ns)
    return ns[method_name]

class FakeMouseInput:
    def __init__(self, **values): self.values = values

class FakeInputEvent:
    def __init__(self, **values): self.values = values

class Tests(unittest.TestCase):
    def test_no_visual_selection_gate_in_active_move_path(self):
        method('RealtimeController', 'execute', {})
        tree = ast.parse(ast.get_source_segment(SOURCE, next(
            m for c in TREE.body if isinstance(c, ast.ClassDef) and c.name == 'RealtimeController'
            for m in c.body if isinstance(m, ast.FunctionDef) and m.name == 'execute')))
        calls = [x.func.attr for x in ast.walk(tree) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)]
        self.assertNotIn('_confirm_source_selection', calls)
        self.assertNotIn('_selection_not_proven', calls)
        self.assertIn('_send_move_input', calls)
        input_tree = ast.parse(ast.get_source_segment(SOURCE, next(
            m for c in TREE.body if isinstance(c, ast.ClassDef) and c.name == 'RealtimeController'
            for m in c.body if isinstance(m, ast.FunctionDef) and m.name == '_send_move_input_impl')))
        input_calls = [x.func.attr for x in ast.walk(input_tree)
                       if isinstance(x, ast.Call)
                       and isinstance(x.func, ast.Attribute)]
        self.assertIn('_input_move_is_current', input_calls)
        self.assertTrue(any(name in input_calls for name in ('drag', 'click')))
    def test_retry_budget_three(self):
        self.assertIn('self._input_attempt_count >= 3:', SOURCE)
        self.assertIn('INPUT_UNCERTAIN', SOURCE)
        self.assertIn('if getattr(self, "_input_attempt_rev", None) != revision:', SOURCE)
    def test_native_drag_has_real_motion_and_release(self):
        drag = method('NativeInput','drag', {
            'InputEvent': FakeInputEvent,
            'MouseInput': FakeMouseInput,
            'time': types.SimpleNamespace(sleep=lambda _seconds: None)})
        class Fake:
            def __init__(self):
                self.sent=[]
                self.position=(0, 0)
                self.user32=types.SimpleNamespace(
                    GetSystemMetrics=lambda _index: 0)
            def _send(self,items): self.sent.extend(items)
            def _set_cursor(self,x,y): self.position=(int(x), int(y))
            def _absolute_move_event(self,x,y):
                return FakeInputEvent(x=int(x), y=int(y))
            def verify_cursor(self,x,y,tol=6):
                return (abs(self.position[0]-int(x)) <= tol
                        and abs(self.position[1]-int(y)) <= tol)
        f=Fake()
        drag(f,(100,100),(300,500))
        moves = [(e.values['x'],e.values['y']) for e in f.sent if 'x' in e.values]
        flags=[e.values['mi'].values['dwFlags'] for e in f.sent if 'mi' in e.values]
        self.assertEqual(moves,[(99,100),(100,100),(125,150),(150,200),
                                (175,250),(200,300),(225,350),(250,400),
                                (275,450),(300,500)])
        self.assertEqual(flags,[2,4])
    def test_gui_shows_true_vs_target(self):
        ns={'time':time}
        gui_tree=ast.parse((Path(__file__).resolve().parents[1] / 'chess_ai_pro_launcher.py').read_text(encoding='utf-8'))
        render=next(n for n in gui_tree.body if isinstance(n,ast.FunctionDef) and n.name=='format_stats_snapshot')
        stale_fn=next(n for n in gui_tree.body if isinstance(n,ast.FunctionDef) and n.name=='stats_is_stale')
        code=ast.Module(body=[stale_fn,render], type_ignores=[])
        ast.fix_missing_locations(code)
        exec(compile(code,'<format>','exec'),ns)
        line, detail, stale=ns['format_stats_snapshot']({'schema':1,'updated_at':time.monotonic(),'profile':'165 Hz Ultra', 'backend':'dxcam', 'target_hz':165,'display_hz':165,'delivered_hz':92,'content_revision_hz':20,'processed_hz':3, 'capture_p95_ms':12})
        self.assertFalse(stale)
        self.assertIn('цель 165 Hz',line)
        self.assertIn('захват 92 Hz',line)
        self.assertIn('backend DXCAM',line)
    def test_backend_preference_uses_dxcam_for_ultra(self):
        choose=method('RealtimeController','_select_capture_backend',{
            'Path':Path,'__file__':'/path/to/screen_autoplay.py',
            'json':json,'os':os})
        class C:
            def __init__(self,target):
                self.profile=types.SimpleNamespace(name='Ultra' if target==165 else 'Stable',target_capture_hz=target)
                self.broker=types.SimpleNamespace(use_dxcam=False)
                self.player=types.SimpleNamespace(log=lambda *a: None)
        fake=types.ModuleType('dxcam')
        prev=sys.modules.get('dxcam')
        sys.modules['dxcam']=fake
        try:
            ultra=C(165)
            self.assertTrue(choose(ultra))
            self.assertTrue(ultra.broker.use_dxcam)
            stable=C(60)
            self.assertFalse(choose(stable))
            self.assertFalse(stable.broker.use_dxcam)
        finally:
            if prev is None: sys.modules.pop('dxcam',None)
            else: sys.modules['dxcam']=prev

if __name__=='__main__': unittest.main(verbosity=2)
