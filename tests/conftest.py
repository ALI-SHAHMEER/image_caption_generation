import sys
from pathlib import Path

# Make root module packages importable from tests (e.g., `from config import ...`)
sys.path.insert(0, str(Path(__file__).parent.parent))
