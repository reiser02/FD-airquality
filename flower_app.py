"""Flower entry points that import the source shipped inside the app bundle."""

import sys
from pathlib import Path

# Flower puts the bundle root on sys.path, but does not install its src-layout app.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fd_airquality.client_app import app as client_app
from fd_airquality.server_app import app as server_app

__all__ = ["client_app", "server_app"]
