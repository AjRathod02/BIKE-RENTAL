"""Streamlit Cloud entry point.

Use this file (not deployment/app.py) when deploying to Streamlit Community Cloud.
deployment/app.py is the Flask REST API for local use only.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOY = ROOT / "deployment"
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

_APP = DEPLOY / "streamlit_app.py"
_spec = importlib.util.spec_from_file_location("bike_rental_streamlit", _APP)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
