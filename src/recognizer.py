"""Core face recognition, V4L2 camera capture, and daily CSV attendance engine."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import numpy as np
import pandas as pd

from src import (
    ATTENDANCE_LOGS_DIR,
    ENCODINGS_PKL_PATH,
    RAW_STUDENTS_DIR,
    STUDENTS_JSON_PATH,
)
from src.encoder import (
    FaceEncoder,
    delete_student_photos,
    load_encodings_database,
    load_students_roster,
    save_students_roster,
)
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
    newly_marked_ids: list[str] = field(default_factory=list)
    timestamp: str = ""


def open_v4l2_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> cv2.VideoCapture:
    """Open a local webcam explicitly using the Linux V4L2 backend."""
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_V4L2)
    if not cap.isOpened():
        # Fallback to default backend only if V4L2 failed to bind on non-V4L2 test devices.
        cap.release()
        cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open V4L2 camera device at index {camera_index} (/dev/video{camera_index})."
        )

    # MJPG improves throughput and reduces USB bandwidth stalls on Fedora V4L2 webcams.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, int(fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def list_v4l2_devices() -> list[int]:
    """Discover readable /dev/video* device indices on Linux."""
    indices: list[int] = []
    dev_dir = Path("/dev")
    if dev_dir.exists():
        for dev in sorted(dev_dir.glob("video*")):
            suffix = dev.name.replace("video", "")
            if suffix.isdigit():
                indices.append(int(suffix))
    return indices or [0]


class AttendanceRecognizer:
    """Matches live/static faces against enrolled 128-d embeddings and manages CSV logs."""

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
        students_json_path: Path = STUDENTS_JSON_PATH,
        encodings_pkl_path: Path = ENCODINGS_PKL_PATH,
        attendance_logs_dir: Path = ATTENDANCE_LOGS_DIR,
    ) -> None:
        self.distance_threshold = float(distance_threshold)
        self.detection_model = detection_model
        self.encoding_model = encoding_model
        self.students_json_path = Path(students_json_path)
        self.encodings_pkl_path = Path(encodings_pkl_path)
        self.attendance_logs_dir = Path(attendance_logs_dir)

        self.encoder = FaceEncoder(
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
            detection_model=detection_model,
            encoding_model=encoding_model,
        )

        self.roster: dict[str, dict[str, str]] = {}
        self.known_encodings: np.ndarray = np.empty((0, 128), dtype=np.float64)
        self.known_records: list[dict[str, Any]] = []
        self.reload_database()

    def reload_database(self) -> None:
        """Reload roster JSON and 128-d embeddings pickle from disk."""
        self.roster = load_students_roster(self.students_json_path)
        db = load_encodings_database(self.encodings_pkl_path)
        records = db.get("records", [])
        valid_records: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []
        for rec in records:
            vec = np.asarray(rec.get("encoding"), dtype=np.float64)
            if vec.shape == (128,):
                valid_records.append(rec)
                vectors.append(vec)
        self.known_records = valid_records
        self.known_encodings = (
            np.vstack(vectors) if vectors else np.empty((0, 128), dtype=np.float64)
        )

    def get_log_path(self, log_date: date | str | None = None) -> Path:
        """Return the daily attendance CSV path: attendance_YYYY-MM-DD.csv."""
        if log_date is None:
            date_str = date.today().isoformat()
        elif isinstance(log_date, date):
            date_str = log_date.isoformat()
        else:
            date_str = str(log_date)
        return self.attendance_logs_dir / f"attendance_{date_str}.csv"

    @classmethod
    def normalize_attendance_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure backward compatibility by adding and typing missing log columns."""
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

    def load_daily_attendance(self, log_date: date | str | None = None) -> pd.DataFrame:
        """Load or initialize the daily attendance CSV with all roster students."""
        date_str = (
            log_date.isoformat()
            if isinstance(log_date, date)
            else (str(log_date) if log_date else date.today().isoformat())
        )
        log_path = self.get_log_path(date_str)
        self.attendance_logs_dir.mkdir(parents=True, exist_ok=True)
        self.roster = load_students_roster(self.students_json_path)

        existing_by_id: dict[str, dict[str, Any]] = {}
        if log_path.exists():
            df_existing = self.normalize_attendance_dataframe(
                pd.read_csv(log_path, dtype={"student_id": str})
            )
            for _, row in df_existing.iterrows():
                sid = str(row["student_id"])
                existing_by_id[sid] = row.to_dict()

        rows: list[dict[str, Any]] = []
        for sid in sorted(self.roster.keys()):
            meta = self.roster[sid]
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

        df = self.normalize_attendance_dataframe(pd.DataFrame(rows, columns=self.LOG_COLUMNS))
        self._write_csv_atomic(df, log_path)
        return df

    @staticmethod
    def _write_csv_atomic(df: pd.DataFrame, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".csv.tmp")
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)

    def mark_present(
        self,
        student_id: str,
        distance: float,
        liveness_verified: bool,
        log_date: date | str | None = None,
    ) -> bool:
        """Mark a registered student PRESENT in today's CSV log. Returns True if newly marked."""
        df = self.load_daily_attendance(log_date)
        mask = df["student_id"] == str(student_id)
        if not mask.any():
            return False

        current_status = df.loc[mask, "status"].iloc[0]
        if current_status == AttendanceStatus.PRESENT.value:
            return False

        now_str = datetime.now().strftime("%H:%M:%S")
        df.loc[mask, "status"] = AttendanceStatus.PRESENT.value
        df.loc[mask, "timestamp"] = now_str
        df.loc[mask, "distance"] = round(float(distance), 4)
        df.loc[mask, "liveness_verified"] = bool(liveness_verified)
        self._write_csv_atomic(df, self.get_log_path(log_date))
        return True

    def set_student_status(
        self,
        student_id: str,
        status: AttendanceStatus | str,
        date_str: date | str | None = None,
        notes: str | None = None,
    ) -> bool:
        """Manually toggle a student's attendance status between PRESENT and ABSENT."""
        target_status = AttendanceStatus(status) if not isinstance(status, AttendanceStatus) else status
        if target_status not in {AttendanceStatus.PRESENT, AttendanceStatus.ABSENT}:
            raise ValueError("Manual roster status must be PRESENT or ABSENT.")

        df = self.load_daily_attendance(date_str)
        sid = str(student_id).strip()
        mask = df["student_id"] == sid
        if not mask.any():
            return False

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

        self._write_csv_atomic(df, self.get_log_path(date_str))
        return True

    def update_student_points(
        self,
        student_id: str,
        delta: int | float,
        date_str: date | str | None = None,
        notes: str | None = None,
    ) -> int | float:
        """Apply a bonus (+delta) or minus (-delta) to a student's points in the daily log."""
        df = self.load_daily_attendance(date_str)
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

        self._write_csv_atomic(df, self.get_log_path(date_str))
        return updated_val

    def delete_student_permanently(
        self,
        student_id: str,
        raw_dir: Path = RAW_STUDENTS_DIR,
        remove_from_all_logs: bool = True,
    ) -> dict[str, Any]:
        """Permanently delete a student from roster, photos, attendance logs, and encodings.pkl."""
        sid = str(student_id).strip()
        if not sid:
            raise ValueError("student_id must not be empty.")

        # 1. Remove from students.json roster.
        roster = load_students_roster(self.students_json_path)
        removed_from_roster = sid in roster
        if removed_from_roster:
            del roster[sid]
            save_students_roster(roster, self.students_json_path)

        # 2. Delete all matching raw photos in data/raw_students/.
        deleted_photos = delete_student_photos(sid, raw_dir=raw_dir)

        # 3. Remove student's entries from attendance CSV logs.
        updated_logs: list[str] = []
        if self.attendance_logs_dir.exists():
            if remove_from_all_logs:
                log_paths = sorted(self.attendance_logs_dir.glob("attendance_*.csv"))
            else:
                today_log = self.get_log_path()
                log_paths = [today_log] if today_log.exists() else []

            for log_path in log_paths:
                df_log = self.normalize_attendance_dataframe(
                    pd.read_csv(log_path, dtype={"student_id": str})
                )
                if (df_log["student_id"] == sid).any():
                    df_filtered = df_log[df_log["student_id"] != sid].reset_index(drop=True)
                    self._write_csv_atomic(df_filtered, log_path)
                    updated_logs.append(log_path.name)

        # 4. Rebuild data/encodings.pkl and refresh in-memory embeddings database.
        encode_report = self.encoder.encode_directory(
            raw_dir=raw_dir,
            students_json_path=self.students_json_path,
            encodings_pkl_path=self.encodings_pkl_path,
        )
        self.reload_database()

        return {
            "student_id": sid,
            "removed_from_roster": removed_from_roster,
            "deleted_photos": deleted_photos,
            "updated_logs": updated_logs,
            "remaining_embeddings": encode_report.encoded_count,
        }

    def classify_embedding(
        self,
        embedding: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[AttendanceStatus, dict[str, Any] | None, float | None]:
        """Classify a 128-d face embedding against enrolled references.

        Returns (status, best_record_or_None, min_euclidean_distance).
        Note: For a matched registered identity, returns AttendanceStatus.PRESENT;
        for an unknown/impostor embedding or empty database, returns AttendanceStatus.NOT_REGISTERED.
        """
        thr = self.distance_threshold if threshold is None else float(threshold)
        if self.known_encodings.shape[0] == 0:
            return AttendanceStatus.NOT_REGISTERED, None, None

        distances = face_recognition.face_distance(self.known_encodings, embedding)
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
        mark_attendance: bool = True,
        log_date: date | str | None = None,
    ) -> FrameProcessingResult:
        """Run CLAHE preprocessing, face detection, 128-d matching, liveness, and logging."""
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
            small_boxes = face_recognition.face_locations(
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
            face_locations = face_recognition.face_locations(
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
            face_recognition.face_encodings(
                clahe_rgb,
                known_face_locations=face_locations,
                num_jitters=1,
                model=self.encoding_model,
            )
            if face_locations
            else []
        )

        detections: list[FaceDetectionResult] = []
        newly_marked: list[str] = []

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
                    if mark_attendance and min_dist is not None:
                        if self.mark_present(
                            student_id=sid,
                            distance=min_dist,
                            liveness_verified=(liveness_res.is_live if liveness_res else False),
                            log_date=log_date,
                        ):
                            newly_marked.append(sid)
                else:
                    # Identity matched, waiting for blink liveness proof -> remains ABSENT until verified.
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
            newly_marked_ids=newly_marked,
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

    def run_v4l2_attendance_loop(
        self,
        camera_index: int = 0,
        require_liveness: bool = True,
        required_blinks: int = 1,
        ear_threshold: float = 0.21,
        max_frames: int | None = None,
        show_window: bool = True,
    ) -> list[str]:
        """Run interactive CLI attendance capture using the Fedora V4L2 camera backend."""
        cap = open_v4l2_camera(camera_index=camera_index)
        liveness_detector = (
            BlinkLivenessDetector(
                ear_close_threshold=ear_threshold,
                ear_open_threshold=max(ear_threshold + 0.03, 0.24),
                required_blinks=required_blinks,
            )
            if require_liveness
            else None
        )
        marked_session: list[str] = []
        frame_count = 0
        prev_ts = time.monotonic()

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frame_count += 1
                result = self.process_frame(
                    frame,
                    apply_clahe=True,
                    liveness_detector=liveness_detector,
                    require_liveness=require_liveness,
                )
                for sid in result.newly_marked_ids:
                    if sid not in marked_session:
                        marked_session.append(sid)

                now_ts = time.monotonic()
                fps_val = 1.0 / max(1e-4, now_ts - prev_ts)
                prev_ts = now_ts
                cv2.putText(
                    result.annotated_bgr,
                    f"V4L2 cam:{camera_index} | FPS:{fps_val:.1f} | Threshold:{self.distance_threshold:.2f} | Press Q to quit",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )

                if show_window:
                    cv2.imshow("Pattern Recognition Attendance (V4L2)", result.annotated_bgr)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

        return marked_session
