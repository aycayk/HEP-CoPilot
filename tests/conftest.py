import os
import sys
from pathlib import Path


# Prevent import-time DB/Ollama/model initialization during test collection.
os.environ.setdefault("HEP_COPILOT_DISABLE_SINGLETONS", "1")


def pytest_configure(config):
    # Ensure hep_copilot package-style imports work when running pytest from repo root.
    hep_root = Path(__file__).resolve().parents[1]
    if str(hep_root) not in sys.path:
        sys.path.insert(0, str(hep_root))
