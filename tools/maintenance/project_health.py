import importlib.util
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REQUIRED = ["torch", "numpy", "chess"]
OPTIONAL = ["numba", "requests", "pandas", "mss", "cv2", "pyautogui", "ollama"]

def check():
    result = {"python": sys.version, "required": {}, "optional": {}, "stockfish": None, "models_dir": os.path.isdir(os.path.join(BASE_DIR, "models"))}
    for name in REQUIRED:
        result["required"][name] = importlib.util.find_spec(name) is not None
    for name in OPTIONAL:
        result["optional"][name] = importlib.util.find_spec(name) is not None
    env = os.environ.get("STOCKFISH_PATH")
    if env and os.path.isfile(env):
        result["stockfish"] = env
    else:
        result["stockfish"] = shutil.which("stockfish") or shutil.which("stockfish.exe")
    result["ready"] = all(result["required"].values())
    return result

if __name__ == "__main__":
    import json
    print(json.dumps(check(), ensure_ascii=False, indent=2))
