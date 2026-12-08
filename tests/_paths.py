import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT, "Network", "Models_Def")

for p in (ROOT, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
