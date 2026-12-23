"""Filesystem locations shared by the experiment entry points."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SATELLITE_DATA_DIR", ROOT / "data")).resolve()
ARTIFACTS = Path(os.environ.get("SATELLITE_ARTIFACTS_DIR", ROOT / "artifacts")).resolve()
REPORT = ARTIFACTS / "Satellite anomaly detection results.docx"
