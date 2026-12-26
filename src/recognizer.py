"""In-memory face recognition and per-visitor attendance table engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src import face_backend
from src.encoder import FaceEncoder
from src.liveness import (
    BlinkLivenessDetector,
    LivenessResult,
    draw_liveness_overlay,
)


class AttendanceStatus(str, Enum):
    """Classification labels produced by the attendance matching engine."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    NOT_REGISTERED = "NOT REGISTERED"


@dataclass
class FaceDetectionResult:
    """Recognition and liveness classification result for a single detected face."""

    face_location: tuple[int, int, int, int]
    status: AttendanceStatus
    student_id: str | None
    name: str
    course: str | None
    distance: float | None
    confidence: float
    liveness: LivenessResult | None = None
    pending_liveness: bool = False


@dataclass
class FrameProcessingResult:
    """Aggregated output from processing a single camera/image frame."""

    annotated_bgr: np.ndarray
    detections: list[FaceDetectionResult] = field(default_factory=list)
    verified_present_detections: list[FaceDetectionResult] = field(default_factory=list)
    timestamp: str = ""


class AttendanceRecognizer:
    """Matches faces against in-memory 128-d embeddings and updates in-memory attendance tables."""

    LOG_COLUMNS = [
        "student_id",
        "name",
        "course",
        "status",
        "date",
        "timestamp",
        "distance",
        "liveness_verified",
        "points",
        "notes",
    ]

    def __init__(
        self,
        distance_threshold: float = 0.50,
        detection_model: str = "hog",
        encoding_model: str = "large",
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: tuple[int, int] = (8, 8),
        roster: dict[str, dict[str, str]] | None = None,
        records: list[dict[str, Any]] | None = None,
    ) -> None:
        self.distance_threshold = float(distance_threshold)
        self.detection_model = detection_model
        self.encoding_model = encoding_model

        self.encoder = FaceEncoder(
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
            detection_model=detection_model,
            encoding_model=encoding_model,
        )

        self.roster: dict[str, dict[str, str]] = {}
        self.known_encodings: np.ndarray = np.empty((0, 128), dtype=np.float64)
        self.known_records: list[dict[str, Any]] = []
        self.set_database(roster or {}, records or [])

    def set_database(
        self,
        roster: dict[str, dict[str, str]],
        records: list[dict[str, Any]],
    ) -> None:
        """Load roster and 128-d embeddings strictly from in-memory session state."""
        self.roster = {str(k): dict(v) for k, v in roster.items()}
        valid_records: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []
        for rec in records:
            vec = np.asarray(rec.get("encoding"), dtype=np.float64)
            if vec.shape == (128,):
                valid_records.append(dict(rec))
                vectors.append(vec)
        self.known_records = valid_records
        self.known_encodings = (
            np.vstack(vectors) if vectors else np.empty((0, 128), dtype=np.float64)
        )

    @staticmethod
    def resolve_date_str(log_date: date | str | None = None) -> str:
        """Normalize a date, string, or None into an ISO YYYY-MM-DD string."""
        if log_date is None:
            return date.today().isoformat()
        if isinstance(log_date, date):
            return log_date.isoformat()
        return str(log_date)

    @classmethod
    def normalize_attendance_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure consistent columns and dtypes on an in-memory attendance DataFrame."""
        normalized = df.copy()
        defaults: dict[str, Any] = {
            "student_id": "",
            "name": "",
            "course": "",
            "status": AttendanceStatus.ABSENT.value,
            "date": "",
            "timestamp": "",
            "distance": np.nan,
            "liveness_verified": False,
            "points": 0,
            "notes": "",
        }
        for col, default_val in defaults.items():
            if col not in normalized.columns:
                normalized[col] = default_val

        normalized["student_id"] = normalized["student_id"].fillna("").astype(str)
        normalized["name"] = normalized["name"].fillna("").astype(str)
        normalized["course"] = normalized["course"].fillna("").astype(str)
        normalized["status"] = normalized["status"].fillna(AttendanceStatus.ABSENT.value).astype(str)
        normalized["date"] = normalized["date"].fillna("").astype(str)
        normalized["timestamp"] = normalized["timestamp"].fillna("").astype(str)
        normalized["distance"] = pd.to_numeric(normalized["distance"], errors="coerce")
        normalized["liveness_verified"] = normalized["liveness_verified"].fillna(False).astype(bool)

        pts = pd.to_numeric(normalized["points"], errors="coerce").fillna(0)
        if not pts.empty and (pts % 1 == 0).all():
            normalized["points"] = pts.astype(int)
        else:
            normalized["points"] = pts.astype(float)

        normalized["notes"] = normalized["notes"].fillna("").astype(str)
        return normalized[cls.LOG_COLUMNS]

    @classmethod
    def sync_daily_attendance_df(
        cls,
        existing_df: pd.DataFrame | None,
        roster: dict[str, dict[str, str]],
        log_date: date | str | None = None,
    ) -> pd.DataFrame:
        """Build or synchronize a daily attendance DataFrame in memory from the current roster."""
        date_str = cls.resolve_date_str(log_date)
        existing_by_id: dict[str, dict[str, Any]] = {}
        if existing_df is not None and not existing_df.empty:
            df_existing = cls.normalize_attendance_dataframe(existing_df)
            for _, row in df_existing.iterrows():
                existing_by_id[str(row["student_id"])] = row.to_dict()

        rows: list[dict[str, Any]] = []
        for sid in sorted(roster.keys()):
            meta = roster[sid]
            prev = existing_by_id.get(sid)
            prev_points = 0 if not prev else prev.get("points", 0)
            prev_notes = "" if not prev else str(prev.get("notes", ""))

            if prev and str(prev.get("status")) == AttendanceStatus.PRESENT.value:
                rows.append(
                    {
                        "student_id": sid,
                        "name": meta.get("name", prev.get("name", "")),
                        "course": meta.get("course", prev.get("course", "")),
                        "status": AttendanceStatus.PRESENT.value,
                        "date": date_str,
                        "timestamp": "" if pd.isna(prev.get("timestamp")) else str(prev.get("timestamp")),
                        "distance": prev.get("distance"),
                        "liveness_verified": bool(prev.get("liveness_verified", False)),
                        "points": prev_points,
                        "notes": prev_notes,
                    }
                )
            else:
                rows.append(
                    {
                        "student_id": sid,
                        "name": meta.get("name", ""),
                        "course": meta.get("course", ""),
                        "status": AttendanceStatus.ABSENT.value,
                        "date": date_str,
                        "timestamp": "",
                        "distance": np.nan,
                        "liveness_verified": False,
                        "points": prev_points,
                        "notes": prev_notes,
                    }
                )

        return cls.normalize_attendance_dataframe(pd.DataFrame(rows, columns=cls.LOG_COLUMNS))

    @classmethod
    def mark_present_in_df(
        cls,
        existing_df: pd.DataFrame | None,
        roster: dict[str, dict[str, str]],
        student_id: str,
        distance: float,
        liveness_verified: bool,
        log_date: date | str | None = None,
        timestamp_str: str | None = None,
    ) -> tuple[pd.DataFrame, bool]:
        """Mark a student PRESENT in an in-memory DataFrame. Returns (updated_df, newly_marked)."""
        df = cls.sync_daily_attendance_df(existing_df, roster, log_date=log_date)
        sid = str(student_id).strip()
        mask = df["student_id"] == sid
        if not mask.any():
            return df, False

        if df.loc[mask, "status"].iloc[0] == AttendanceStatus.PRESENT.value:
            return df, False

        now_str = timestamp_str or datetime.now().strftime("%H:%M:%S")
        df.loc[mask, "status"] = AttendanceStatus.PRESENT.value
        df.loc[mask, "timestamp"] = now_str
        df.loc[mask, "distance"] = round(float(distance), 4)
        df.loc[mask, "liveness_verified"] = bool(liveness_verified)
        return df, True

    @classmethod
    def set_student_status_in_df(
        cls,
        existing_df: pd.DataFrame | None,
        roster: dict[str, dict[str, str]],
        student_id: str,
        status: AttendanceStatus | str,
        log_date: date | str | None = None,
        notes: str | None = None,
    ) -> tuple[pd.DataFrame, bool]:
        """Manually toggle a student's status between PRESENT and ABSENT in memory."""
        target_status = AttendanceStatus(status) if not isinstance(status, AttendanceStatus) else status
        if target_status not in {AttendanceStatus.PRESENT, AttendanceStatus.ABSENT}:
            raise ValueError("Manual roster status must be PRESENT or ABSENT.")

        df = cls.sync_daily_attendance_df(existing_df, roster, log_date=log_date)
        sid = str(student_id).strip()
        mask = df["student_id"] == sid
        if not mask.any():
            return df, False

        if target_status == AttendanceStatus.PRESENT:
            existing_ts = str(df.loc[mask, "timestamp"].iloc[0]).strip()
            df.loc[mask, "status"] = AttendanceStatus.PRESENT.value
            if not existing_ts:
                df.loc[mask, "timestamp"] = datetime.now().strftime("%H:%M:%S")
        else:
            df.loc[mask, "status"] = AttendanceStatus.ABSENT.value
            df.loc[mask, "timestamp"] = ""
            df.loc[mask, "distance"] = np.nan
            df.loc[mask, "liveness_verified"] = False

        if notes is not None:
            df.loc[mask, "notes"] = str(notes)

        return df, True

    @classmethod
    def update_student_points_in_df(
        cls,
        existing_df: pd.DataFrame | None,
        roster: dict[str, dict[str, str]],
        student_id: str,
        delta: int | float,
        log_date: date | str | None = None,
        notes: str | None = None,
    ) -> tuple[pd.DataFrame, int | float]:
        """Apply bonus (+delta) or minus (-delta) points to an in-memory daily DataFrame."""
        df = cls.sync_daily_attendance_df(existing_df, roster, log_date=log_date)
        sid = str(student_id).strip()
        mask = df["student_id"] == sid
        if not mask.any():
            raise ValueError(f"Student ID '{sid}' is not in the roster.")

        current_val = float(df.loc[mask, "points"].iloc[0])
        updated_raw = current_val + float(delta)
        updated_val: int | float = (
            int(round(updated_raw))
            if float(updated_raw).is_integer()
            else round(updated_raw, 2)
        )
        if isinstance(updated_val, float) and pd.api.types.is_integer_dtype(df["points"].dtype):
            df["points"] = df["points"].astype(float)

        df.loc[mask, "points"] = updated_val
        if notes is not None:
            df.loc[mask, "notes"] = str(notes)

        return df, updated_val

    def classify_embedding(
        self,
        embedding: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[AttendanceStatus, dict[str, Any] | None, float | None]:
        """Classify a 128-d face embedding against enrolled in-memory references."""
        thr = self.distance_threshold if threshold is None else float(threshold)
        if self.known_encodings.shape[0] == 0:
            return AttendanceStatus.NOT_REGISTERED, None, None

        distances = face_backend.face_distance(self.known_encodings, embedding)
        best_idx = int(np.argmin(distances))
        min_dist = float(distances[best_idx])

        if min_dist <= thr:
            return AttendanceStatus.PRESENT, self.known_records[best_idx], min_dist
        return AttendanceStatus.NOT_REGISTERED, None, min_dist

    @staticmethod
    def distance_to_confidence(distance: float | None) -> float:
        """Convert Euclidean face distance to a bounded [0, 100]% confidence score."""
        if distance is None:
            return 0.0
        return round(max(0.0, min(1.0, 1.0 - float(distance))) * 100.0, 2)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        apply_clahe: bool = True,
        liveness_detector: BlinkLivenessDetector | None = None,
        require_liveness: bool = True,
        detection_scale: float = 0.5,
    ) -> FrameProcessingResult:
        """Run CLAHE preprocessing, face detection, 128-d matching, and blink liveness in memory."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Empty frame passed to process_frame.")

        clahe_bgr, clahe_rgb = self.encoder.preprocess_image(frame_bgr, apply_clahe=apply_clahe)
        annotated = clahe_bgr.copy()
        scale = float(detection_scale)
        if not (0.2 <= scale <= 1.0):
            raise ValueError("detection_scale must be between 0.2 and 1.0")

        if scale < 1.0:
            small_rgb = cv2.resize(
                clahe_rgb,
                (0, 0),
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            small_boxes = face_backend.face_locations(
                small_rgb,
                number_of_times_to_upsample=1,
                model=self.detection_model,
            )
            inv = 1.0 / scale
            face_locations = [
                (
                    int(round(t * inv)),
                    int(round(r * inv)),
                    int(round(b * inv)),
                    int(round(l * inv)),
                )
                for (t, r, b, l) in small_boxes
            ]
        else:
            face_locations = face_backend.face_locations(
                clahe_rgb,
                number_of_times_to_upsample=1,
                model=self.detection_model,
            )

        liveness_results: list[LivenessResult | None]
        if liveness_detector is not None and face_locations:
            liveness_results = list(liveness_detector.analyze_frame(clahe_rgb, face_locations))
        else:
            liveness_results = [None] * len(face_locations)

        encodings = (
            face_backend.face_encodings(
                clahe_rgb,
                known_face_locations=face_locations,
                num_jitters=1,
                model=self.encoding_model,
            )
            if face_locations
            else []
        )

        detections: list[FaceDetectionResult] = []
        verified_present: list[FaceDetectionResult] = []

        for idx, box in enumerate(face_locations):
            liveness_res = liveness_results[idx] if idx < len(liveness_results) else None
            if idx >= len(encodings):
                continue

            embedding = np.asarray(encodings[idx], dtype=np.float64)
            raw_status, best_rec, min_dist = self.classify_embedding(embedding)
            confidence = self.distance_to_confidence(min_dist)

            if raw_status == AttendanceStatus.PRESENT and best_rec is not None:
                sid = str(best_rec["student_id"])
                name = str(best_rec["name"])
                course = str(best_rec.get("course", ""))
                is_live = True if not require_liveness else bool(liveness_res and liveness_res.is_live)

                if is_live:
                    final_status = AttendanceStatus.PRESENT
                    pending_liveness = False
                else:
                    final_status = AttendanceStatus.ABSENT
                    pending_liveness = True

                det = FaceDetectionResult(
                    face_location=box,
                    status=final_status,
                    student_id=sid,
                    name=name,
                    course=course,
                    distance=min_dist,
                    confidence=confidence,
                    liveness=liveness_res,
                    pending_liveness=pending_liveness,
                )
                if final_status == AttendanceStatus.PRESENT:
                    verified_present.append(det)
            else:
                det = FaceDetectionResult(
                    face_location=box,
                    status=AttendanceStatus.NOT_REGISTERED,
                    student_id=None,
                    name="Unknown",
                    course=None,
                    distance=min_dist,
                    confidence=confidence,
                    liveness=liveness_res,
                    pending_liveness=False,
                )

            detections.append(det)
            self._draw_detection_box(annotated, det)
            if liveness_res is not None:
                draw_liveness_overlay(annotated, box, liveness_res)

        return FrameProcessingResult(
            annotated_bgr=annotated,
            detections=detections,
            verified_present_detections=verified_present,
            timestamp=datetime.now().strftime("%H:%M:%S"),
        )

    @staticmethod
    def _draw_detection_box(frame_bgr: np.ndarray, det: FaceDetectionResult) -> None:
        top, right, bottom, left = det.face_location
        if det.status == AttendanceStatus.PRESENT:
            color = (40, 200, 60)
            dist_txt = f" d={det.distance:.2f}" if det.distance is not None else ""
            label = f"PRESENT: {det.student_id} {det.name}{dist_txt}"
        elif det.pending_liveness:
            color = (0, 185, 255)
            label = f"BLINK TO VERIFY: {det.student_id} {det.name}"
        else:
            color = (40, 40, 230)
            dist_txt = f" d={det.distance:.2f}" if det.distance is not None else ""
            label = f"NOT REGISTERED{dist_txt}"

        cv2.rectangle(frame_bgr, (left, top), (right, bottom), color, 2)
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        label_y = max(top - 8, text_size[1] + 8)
        cv2.rectangle(
            frame_bgr,
            (left, label_y - text_size[1] - 6),
            (left + text_size[0] + 10, label_y + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame_bgr,
            label,
            (left + 5, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
