"""EchoBat image, acoustics, mapping, game, and evaluation components."""

# The voice module extends this package. Keep the three sibling folders together.
from pathlib import Path as _Path
import sys as _sys
_team = _Path(__file__).resolve().parents[2]
__path__.append(str(_team / "02_Voice" / "echobat"))
_sys.path.insert(0,str(_team / "03_Gesture"))
