"""Assets work from source and PyInstaller onedir; user data live separately."""

import os
from pathlib import Path
import sys

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
ASSETS = ROOT/"assets"


def user_data():
    base = Path(os.environ.get("LOCALAPPDATA", Path.home()/".local"/"share"))
    return Path(os.environ.get("ECHOBAT_DATA_DIR", base/"EchoBat"))
