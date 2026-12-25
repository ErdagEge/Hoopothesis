"""Make `hoopothesis` importable where only its dependencies are installed.

Online hosts may skip installing the project itself. Import this before anything that needs it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
