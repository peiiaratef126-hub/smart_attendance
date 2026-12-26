"""Thread-safe face detection, 68-point landmark, and 128-d embedding backend using dlib."""

from __future__ import annotations

import importlib.util
import threading
from functools import lru_cache
from pathlib import Path

import dlib
import numpy as np

# Serialize dlib detector/predictor/ResNet calls across concurrent WebRTC visitor threads.
_DLIB_LOCK = threading.Lock()


def _models_dir() -> Path:
    """Locate the directory containing dlib .dat model files without requiring pkg_resources."""
    spec = importlib.util.find_spec("face_recognition_models")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidate = Path(loc) / "models"
            if candidate.is_dir():
                return candidate
    import face_recognition_models  # Fallback if package uses custom loader

    return Path(face_recognition_models.face_recognition_model_location()).parent


@lru_cache(maxsize=1)
def _get_hog_detector():
    return dlib.get_frontal_face_detector()


@lru_cache(maxsize=1)
def _get_cnn_detector():
    model_path = _models_dir() / "mmod_human_face_detector.dat"
    return dlib.cnn_face_detection_model_v1(str(model_path))


@lru_cache(maxsize=1)
def _get_pose_predictor_68():
    model_path = _models_dir() / "shape_predictor_68_face_landmarks.dat"
    return dlib.shape_predictor(str(model_path))


@lru_cache(maxsize=1)
def _get_pose_predictor_5():
    model_path = _models_dir() / "shape_predictor_5_face_landmarks.dat"
    return dlib.shape_predictor(str(model_path))


@lru_cache(maxsize=1)
def _get_face_encoder():
    model_path = _models_dir() / "dlib_face_recognition_resnet_model_v1.dat"
    return dlib.face_recognition_model_v1(str(model_path))


def _rect_to_css(rect: dlib.rectangle) -> tuple[int, int, int, int]:
    return rect.top(), rect.right(), rect.bottom(), rect.left()


def _css_to_rect(css: tuple[int, int, int, int]) -> dlib.rectangle:
    return dlib.rectangle(css[3], css[0], css[1], css[2])


def _trim_css_to_bounds(
    css: tuple[int, int, int, int],
    image_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    return (
        max(css[0], 0),
        min(css[1], image_shape[1]),
        min(css[2], image_shape[0]),
        max(css[3], 0),
    )


def _raw_face_locations_unlocked(
    img: np.ndarray,
    number_of_times_to_upsample: int = 1,
    model: str = "hog",
):
    if model == "cnn":
        return _get_cnn_detector()(img, number_of_times_to_upsample)
    return _get_hog_detector()(img, number_of_times_to_upsample)


def _raw_face_landmarks_unlocked(
    face_image: np.ndarray,
    face_locations: list[tuple[int, int, int, int]] | None = None,
    model: str = "large",
):
    if face_locations is None:
        rects = _raw_face_locations_unlocked(face_image)
    else:
        rects = [_css_to_rect(loc) for loc in face_locations]
    predictor = _get_pose_predictor_5() if model == "small" else _get_pose_predictor_68()
    return [predictor(face_image, rect) for rect in rects]


def face_locations(
    img: np.ndarray,
    number_of_times_to_upsample: int = 1,
    model: str = "hog",
) -> list[tuple[int, int, int, int]]:
    """Detect faces and return bounding boxes in (top, right, bottom, left) order."""
    with _DLIB_LOCK:
        raw = _raw_face_locations_unlocked(img, number_of_times_to_upsample, model)
    if model == "cnn":
        return [_trim_css_to_bounds(_rect_to_css(face.rect), img.shape) for face in raw]
    return [_trim_css_to_bounds(_rect_to_css(face), img.shape) for face in raw]


def face_landmarks(
    face_image: np.ndarray,
    face_locations: list[tuple[int, int, int, int]] | None = None,
    model: str = "large",
) -> list[dict[str, list[tuple[int, int]]]]:
    """Return facial landmark dictionaries for each detected face."""
    if model not in {"small", "large"}:
        raise ValueError("Invalid landmarks model type. Supported models are ['small', 'large'].")
    with _DLIB_LOCK:
        landmarks = _raw_face_landmarks_unlocked(face_image, face_locations, model)
    landmarks_as_tuples = [[(p.x, p.y) for p in lm.parts()] for lm in landmarks]

    if model == "large":
        return [
            {
                "chin": points[0:17],
                "left_eyebrow": points[17:22],
                "right_eyebrow": points[22:27],
                "nose_bridge": points[27:31],
                "nose_tip": points[31:36],
                "left_eye": points[36:42],
                "right_eye": points[42:48],
                "top_lip": points[48:55] + [points[64], points[63], points[62], points[61], points[60]],
                "bottom_lip": points[54:60] + [points[48], points[60], points[67], points[66], points[65], points[64]],
            }
            for points in landmarks_as_tuples
        ]

    return [
        {
            "nose_tip": [points[4]],
            "left_eye": points[2:4],
            "right_eye": points[0:2],
        }
        for points in landmarks_as_tuples
    ]


def face_encodings(
    face_image: np.ndarray,
    known_face_locations: list[tuple[int, int, int, int]] | None = None,
    num_jitters: int = 1,
    model: str = "small",
) -> list[np.ndarray]:
    """Compute 128-d face embeddings for each face in the RGB image."""
    with _DLIB_LOCK:
        raw_landmarks = _raw_face_landmarks_unlocked(face_image, known_face_locations, model)
        encoder = _get_face_encoder()
        return [
            np.array(encoder.compute_face_descriptor(face_image, raw_lm, num_jitters))
            for raw_lm in raw_landmarks
        ]


def face_distance(face_encodings: np.ndarray, face_to_compare: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance from each known encoding vector to face_to_compare."""
    if len(face_encodings) == 0:
        return np.empty((0,))
    return np.linalg.norm(face_encodings - face_to_compare, axis=1)
