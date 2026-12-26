"""In-memory face image preprocessing (CLAHE) and 128-d embedding extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src import face_backend

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class EncodingRecord:
    """Single enrolled face embedding record kept strictly in session memory."""

    student_id: str
    name: str
    course: str
    photo_id: str
    filename: str
    encoding: np.ndarray


@dataclass
class EncodingReport:
    """Summary returned after encoding in-memory student photos."""

    total_images: int = 0
    encoded_count: int = 0
    failed_files: list[dict[str, str]] = field(default_factory=list)
    encoded_student_ids: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""


def parse_student_filename(filename: str) -> tuple[str, str]:
    """Extract (student_id, student_name) from '<student_id>_<student_name>.jpg'."""
    stem = Path(filename).stem.strip()
    if "_" not in stem:
        raise ValueError(
            f"Filename '{filename}' must follow '<student_id>_<student_name>.jpg' convention."
        )
    student_id, raw_name = stem.split("_", 1)
    student_id = student_id.strip()
    # Strip optional duplicate photo suffix such as '__2' or '_02' at the end.
    cleaned_name = re.sub(r"(?:__|_)\d+$", "", raw_name).replace("_", " ").strip()
    if not student_id or not cleaned_name:
        raise ValueError(f"Filename '{filename}' produced empty student ID or name.")
    return student_id, cleaned_name


def decode_image_bytes(image_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a BGR NumPy array in memory."""
    if not image_bytes:
        return None
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


class FaceEncoder:
    """Preprocesses face images with CIE-LAB CLAHE and computes 128-d ResNet embeddings."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        detection_model: str = "hog",
        encoding_model: str = "large",
        num_jitters: int = 1,
        max_image_dim: int = 1600,
    ) -> None:
        if detection_model not in {"hog", "cnn"}:
            raise ValueError("detection_model must be 'hog' or 'cnn'")
        if encoding_model not in {"small", "large"}:
            raise ValueError("encoding_model must be 'small' or 'large'")
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = tuple(tile_grid_size)
        self.detection_model = detection_model
        self.encoding_model = encoding_model
        self.num_jitters = int(num_jitters)
        self.max_image_dim = int(max_image_dim)

    def resize_if_needed(self, image_bgr: np.ndarray) -> np.ndarray:
        """Downscale oversized images while preserving aspect ratio."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or unreadable.")
        h, w = image_bgr.shape[:2]
        max_dim = max(h, w)
        if self.max_image_dim > 0 and max_dim > self.max_image_dim:
            scale = self.max_image_dim / float(max_dim)
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)
        return image_bgr

    def apply_clahe_bgr(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply CLAHE on the L-channel in CIE LAB space to normalize lighting without color drift."""
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )
        l_enhanced = clahe.apply(l_channel)
        merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    def preprocess_image(
        self,
        image_bgr: np.ndarray,
        apply_clahe: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resize if oversized, optionally apply CLAHE, and return (bgr_out, rgb_out)."""
        resized = self.resize_if_needed(image_bgr)
        processed_bgr = self.apply_clahe_bgr(resized) if apply_clahe else resized.copy()
        processed_rgb = np.ascontiguousarray(cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB))
        return processed_bgr, processed_rgb

    def extract_embedding(
        self,
        image_bgr: np.ndarray,
        apply_clahe: bool = True,
        upsample: int = 1,
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, dict[str, Any]]:
        """Detect the primary face and extract its 128-d face embedding."""
        _, rgb = self.preprocess_image(image_bgr, apply_clahe=apply_clahe)
        locations = face_backend.face_locations(
            rgb,
            number_of_times_to_upsample=upsample,
            model=self.detection_model,
        )
        if not locations and upsample < 2:
            locations = face_backend.face_locations(
                rgb,
                number_of_times_to_upsample=2,
                model=self.detection_model,
            )

        info: dict[str, Any] = {
            "num_faces_detected": len(locations),
            "clahe_applied": apply_clahe,
            "image_shape": tuple(rgb.shape),
        }
        if not locations:
            return None, None, info

        # Select the largest bounding box when multiple faces appear in an enrollment frame.
        primary_box = max(
            locations,
            key=lambda box: max(0, box[2] - box[0]) * max(0, box[1] - box[3]),
        )
        encodings = face_backend.face_encodings(
            rgb,
            known_face_locations=[primary_box],
            num_jitters=self.num_jitters,
            model=self.encoding_model,
        )
        if not encodings:
            return None, primary_box, info

        embedding = np.asarray(encodings[0], dtype=np.float64)
        return embedding, primary_box, info

    def encode_memory_photos(
        self,
        photos: list[dict[str, Any]],
        roster: dict[str, dict[str, str]],
        auto_register_missing: bool = False,
        default_course: str = "Pattern Recognition",
    ) -> tuple[EncodingReport, dict[str, dict[str, str]]]:
        """Encode in-memory student photos and return (EncodingReport, updated_roster) without disk I/O."""
        updated_roster = {str(k): dict(v) for k, v in roster.items()}
        sorted_photos = sorted(photos, key=lambda item: str(item.get("filename", "")))

        report = EncodingReport(
            total_images=len(sorted_photos),
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        records: list[dict[str, Any]] = []

        for photo in sorted_photos:
            filename = str(photo.get("filename", "unnamed.jpg"))
            assigned_sid = photo.get("student_id")
            parsed_name = ""

            if assigned_sid:
                student_id = str(assigned_sid).strip()
            else:
                try:
                    student_id, parsed_name = parse_student_filename(filename)
                except ValueError as exc:
                    report.failed_files.append({"file": filename, "reason": str(exc)})
                    continue

            if student_id not in updated_roster:
                if auto_register_missing:
                    if not parsed_name:
                        try:
                            _, parsed_name = parse_student_filename(filename)
                        except ValueError:
                            parsed_name = f"Student {student_id}"
                    updated_roster[student_id] = {
                        "name": parsed_name,
                        "course": default_course,
                    }
                else:
                    report.failed_files.append(
                        {
                            "file": filename,
                            "reason": f"Student ID '{student_id}' is not registered in the session roster.",
                        }
                    )
                    continue

            image_bytes = photo.get("image_bytes", b"")
            image_bgr = decode_image_bytes(image_bytes)
            if image_bgr is None:
                report.failed_files.append(
                    {"file": filename, "reason": "OpenCV could not decode image bytes."}
                )
                continue

            embedding, box, info = self.extract_embedding(image_bgr, apply_clahe=True)
            if embedding is None:
                report.failed_files.append(
                    {"file": filename, "reason": "No detectable face found in image."}
                )
                continue

            student_meta = updated_roster[student_id]
            records.append(
                {
                    "student_id": student_id,
                    "name": student_meta.get("name", parsed_name),
                    "course": student_meta.get("course", default_course),
                    "photo_id": str(photo.get("photo_id", filename)),
                    "filename": filename,
                    "face_location": list(box) if box else None,
                    "num_faces_in_image": info.get("num_faces_detected", 1),
                    "encoding": embedding,
                }
            )
            if student_id not in report.encoded_student_ids:
                report.encoded_student_ids.append(student_id)

        report.encoded_count = len(records)
        report.records = records
        return report, updated_roster
