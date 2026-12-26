"""Face image preprocessing (CLAHE) and 128-d embedding extraction."""

from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import numpy as np

from src import ENCODINGS_PKL_PATH, RAW_STUDENTS_DIR, STUDENTS_JSON_PATH

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class EncodingRecord:
    """Single enrolled face embedding record."""

    student_id: str
    name: str
    course: str
    image_path: str
    encoding: np.ndarray


@dataclass
class EncodingReport:
    """Summary returned after encoding the raw student photos directory."""

    total_images: int = 0
    encoded_count: int = 0
    failed_files: list[dict[str, str]] = field(default_factory=list)
    encoded_student_ids: list[str] = field(default_factory=list)
    encodings_path: str = str(ENCODINGS_PKL_PATH)
    records: list[dict[str, Any]] = field(default_factory=list)


def load_students_roster(students_json_path: Path = STUDENTS_JSON_PATH) -> dict[str, dict[str, str]]:
    """Load the course roster mapping student_id -> {name, course}."""
    if not students_json_path.exists():
        return {}
    with open(students_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {students_json_path}, got {type(data).__name__}")
    return {str(k): dict(v) for k, v in data.items()}


def save_students_roster(
    roster: dict[str, dict[str, str]],
    students_json_path: Path = STUDENTS_JSON_PATH,
) -> None:
    """Atomically write the course roster JSON file."""
    students_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = students_json_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(roster, fh, indent=4, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, students_json_path)


def load_encodings_database(encodings_pkl_path: Path = ENCODINGS_PKL_PATH) -> dict[str, Any]:
    """Load the serialized 128-d face embeddings database."""
    if not encodings_pkl_path.exists():
        return {
            "version": 1,
            "created_at": None,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid": [8, 8],
            "detection_model": "hog",
            "records": [],
        }
    with open(encodings_pkl_path, "rb") as fh:
        data = pickle.load(fh)
    if not isinstance(data, dict) or "records" not in data:
        raise ValueError(f"Invalid encodings database format in {encodings_pkl_path}")
    return data


def save_encodings_database(
    payload: dict[str, Any],
    encodings_pkl_path: Path = ENCODINGS_PKL_PATH,
) -> None:
    """Atomically save the 128-d face embeddings database to pickle."""
    encodings_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = encodings_pkl_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, encodings_pkl_path)


def parse_student_filename(file_path: Path) -> tuple[str, str]:
    """Extract (student_id, student_name) from '<student_id>_<student_name>.jpg'."""
    stem = file_path.stem.strip()
    if "_" not in stem:
        raise ValueError(
            f"Filename '{file_path.name}' must follow '<student_id>_<student_name>.jpg' convention."
        )
    student_id, raw_name = stem.split("_", 1)
    student_id = student_id.strip()
    # Strip optional duplicate photo suffix such as '__2' or '_02' at the end.
    cleaned_name = re.sub(r"(?:__|_)\d+$", "", raw_name).replace("_", " ").strip()
    if not student_id or not cleaned_name:
        raise ValueError(
            f"Filename '{file_path.name}' produced empty student ID or name."
        )
    return student_id, cleaned_name


def delete_student_photos(
    student_id: str,
    raw_dir: Path = RAW_STUDENTS_DIR,
) -> list[str]:
    """Delete all enrolled raw photo files belonging to student_id and return deleted filenames."""
    sid = str(student_id).strip()
    if not sid or not raw_dir.exists():
        return []

    deleted_files: list[str] = []
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        stem = path.stem.strip()
        if stem == sid or stem.startswith(f"{sid}_"):
            path.unlink()
            deleted_files.append(path.name)
    return deleted_files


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
        locations = face_recognition.face_locations(
            rgb,
            number_of_times_to_upsample=upsample,
            model=self.detection_model,
        )
        if not locations and upsample < 2:
            locations = face_recognition.face_locations(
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
        encodings = face_recognition.face_encodings(
            rgb,
            known_face_locations=[primary_box],
            num_jitters=self.num_jitters,
            model=self.encoding_model,
        )
        if not encodings:
            return None, primary_box, info

        embedding = np.asarray(encodings[0], dtype=np.float64)
        return embedding, primary_box, info

    def encode_directory(
        self,
        raw_dir: Path = RAW_STUDENTS_DIR,
        students_json_path: Path = STUDENTS_JSON_PATH,
        encodings_pkl_path: Path = ENCODINGS_PKL_PATH,
        auto_register_missing: bool = False,
        default_course: str = "Pattern Recognition",
    ) -> EncodingReport:
        """Encode all student photos in raw_dir and persist embeddings to encodings_pkl_path."""
        raw_dir.mkdir(parents=True, exist_ok=True)
        roster = load_students_roster(students_json_path)
        roster_updated = False

        image_files = sorted(
            p
            for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        report = EncodingReport(
            total_images=len(image_files),
            encodings_path=str(encodings_pkl_path),
        )
        records: list[dict[str, Any]] = []

        for image_path in image_files:
            try:
                student_id, parsed_name = parse_student_filename(image_path)
            except ValueError as exc:
                report.failed_files.append({"file": image_path.name, "reason": str(exc)})
                continue

            if student_id not in roster:
                if auto_register_missing:
                    roster[student_id] = {
                        "name": parsed_name,
                        "course": default_course,
                    }
                    roster_updated = True
                else:
                    report.failed_files.append(
                        {
                            "file": image_path.name,
                            "reason": f"Student ID '{student_id}' is not registered in {students_json_path.name}.",
                        }
                    )
                    continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                report.failed_files.append(
                    {"file": image_path.name, "reason": "OpenCV could not decode image."}
                )
                continue

            embedding, box, info = self.extract_embedding(image_bgr, apply_clahe=True)
            if embedding is None:
                report.failed_files.append(
                    {"file": image_path.name, "reason": "No detectable face found in image."}
                )
                continue

            student_meta = roster[student_id]
            record = {
                "student_id": student_id,
                "name": student_meta.get("name", parsed_name),
                "course": student_meta.get("course", default_course),
                "image_path": str(image_path),
                "face_location": list(box) if box else None,
                "num_faces_in_image": info.get("num_faces_detected", 1),
                "encoding": embedding,
            }
            records.append(record)
            if student_id not in report.encoded_student_ids:
                report.encoded_student_ids.append(student_id)

        if roster_updated:
            save_students_roster(roster, students_json_path)

        payload = {
            "version": 1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "clahe_clip_limit": self.clip_limit,
            "clahe_tile_grid": list(self.tile_grid_size),
            "detection_model": self.detection_model,
            "encoding_model": self.encoding_model,
            "records": records,
        }
        save_encodings_database(payload, encodings_pkl_path)

        report.encoded_count = len(records)
        report.records = records
        return report
