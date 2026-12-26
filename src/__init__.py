"""Pattern Recognition Student Attendance System core package."""

import os
import tempfile
import warnings
from pathlib import Path

# Suppress upstream deprecation warning emitted by face_recognition_models importing pkg_resources.
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

if "MPLCONFIGDIR" not in os.environ:
    default_mpl = Path.home() / ".config" / "matplotlib"
    if not (default_mpl.exists() and os.access(default_mpl, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "smart_attendance_mpl")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_STUDENTS_DIR = DATA_DIR / "raw_students"
TEST_DATASET_DIR = DATA_DIR / "test_dataset"
STUDENTS_JSON_PATH = DATA_DIR / "students.json"
ENCODINGS_PKL_PATH = DATA_DIR / "encodings.pkl"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ATTENDANCE_LOGS_DIR = OUTPUTS_DIR / "attendance_logs"
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_STUDENTS_DIR",
    "TEST_DATASET_DIR",
    "STUDENTS_JSON_PATH",
    "ENCODINGS_PKL_PATH",
    "OUTPUTS_DIR",
    "ATTENDANCE_LOGS_DIR",
    "EVALUATION_DIR",
]
