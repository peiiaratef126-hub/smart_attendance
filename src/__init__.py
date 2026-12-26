"""Core package for the Streamlit Cloud in-memory Student Attendance System."""

import warnings
from pathlib import Path

# Suppress upstream deprecation warning if face_recognition_models is imported.
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

__all__ = [
    "PROJECT_ROOT",
]
