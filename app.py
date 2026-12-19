"""Root entrypoint wrapper for LOWLIGHT AI - Image Enhancement & Denoising.

Allows launching via either `streamlit run app.py` or `streamlit run app/app.py`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_APP_PATH = PROJECT_ROOT / "app" / "app.py"
_SPEC = importlib.util.spec_from_file_location("lowlight_streamlit_app", _APP_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load Streamlit application from {_APP_PATH}")

_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


if __name__ == "__main__":
    _MODULE.main()
