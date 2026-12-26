"""State-machine Eye Aspect Ratio (EAR) blink detector for anti-spoofing liveness."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial.distance import euclidean

from src import face_backend


class LivenessState(str, Enum):
    """Finite-state-machine states for blink-based liveness detection."""

    WAITING_FOR_OPEN = "WAITING_FOR_OPEN"
    EYES_OPEN = "EYES_OPEN"
    BLINK_CLOSING = "BLINK_CLOSING"
    VERIFIED = "VERIFIED"


@dataclass
class LivenessResult:
    """Per-face liveness evaluation output for a single frame."""

    track_id: int
    state: LivenessState
    is_live: bool
    ear_avg: float
    ear_left: float
    ear_right: float
    blink_count: int
    required_blinks: int
    left_eye_pts: list[tuple[int, int]] = field(default_factory=list)
    right_eye_pts: list[tuple[int, int]] = field(default_factory=list)
    ear_history: list[float] = field(default_factory=list)


@dataclass
class _FaceTrack:
    """Internal FSM track state for a detected face."""

    track_id: int
    centroid: tuple[float, float]
    state: LivenessState = LivenessState.WAITING_FOR_OPEN
    open_frames: int = 0
    closed_frames: int = 0
    blink_count: int = 0
    last_ear: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    last_seen_ts: float = 0.0
    verified_at_ts: float | None = None
    ear_history: deque[float] = field(default_factory=lambda: deque(maxlen=60))


def compute_ear(eye_points: Sequence[Sequence[float]]) -> float:
    """Compute the Eye Aspect Ratio (EAR) from 6 ordered 2D eye landmark points.

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    if len(eye_points) != 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = eye_points
    horizontal = float(euclidean(p1, p4))
    if horizontal < 1e-6:
        return 0.0
    vertical_1 = float(euclidean(p2, p6))
    vertical_2 = float(euclidean(p3, p5))
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def _box_centroid(face_location: tuple[int, int, int, int]) -> tuple[float, float]:
    """Return (cx, cy) centroid for a (top, right, bottom, left) face box."""
    top, right, bottom, left = face_location
    return ((left + right) / 2.0, (top + bottom) / 2.0)


class BlinkLivenessDetector:
    """Multi-face state-machine Eye Aspect Ratio (EAR) blink detector.

    Enforces a full OPEN -> CLOSING -> OPEN cycle before marking a face LIVE,
    defeating static printed photographs and closed-eye spoof frames.
    """

    def __init__(
        self,
        ear_close_threshold: float = 0.21,
        ear_open_threshold: float = 0.24,
        min_open_frames: int = 2,
        min_closed_frames: int = 2,
        max_closed_frames: int = 20,
        required_blinks: int = 1,
        verification_ttl_sec: float | None = 15.0,
        max_centroid_distance_px: float = 110.0,
        stale_track_timeout_sec: float = 3.0,
    ) -> None:
        if ear_close_threshold >= ear_open_threshold:
            raise ValueError("ear_close_threshold must be strictly less than ear_open_threshold")
        self.ear_close_threshold = float(ear_close_threshold)
        self.ear_open_threshold = float(ear_open_threshold)
        self.min_open_frames = int(min_open_frames)
        self.min_closed_frames = int(min_closed_frames)
        self.max_closed_frames = int(max_closed_frames)
        self.required_blinks = max(1, int(required_blinks))
        self.verification_ttl_sec = verification_ttl_sec
        self.max_centroid_distance_px = float(max_centroid_distance_px)
        self.stale_track_timeout_sec = float(stale_track_timeout_sec)

        self._tracks: dict[int, _FaceTrack] = {}
        self._next_track_id: int = 1

    def reset(self) -> None:
        """Clear all tracked faces and FSM states."""
        self._tracks.clear()
        self._next_track_id = 1

    def _prune_stale_tracks(self, now: float) -> None:
        stale_ids = [
            tid
            for tid, tr in self._tracks.items()
            if (now - tr.last_seen_ts) > self.stale_track_timeout_sec
        ]
        for tid in stale_ids:
            del self._tracks[tid]

    def _match_faces_to_tracks(
        self,
        face_locations: list[tuple[int, int, int, int]],
        now: float,
    ) -> list[_FaceTrack]:
        """Assign each detected face box to an existing track or allocate a new track."""
        self._prune_stale_tracks(now)
        centroids = [_box_centroid(box) for box in face_locations]
        assigned: dict[int, _FaceTrack] = {}
        used_track_ids: set[int] = set()

        # Greedy closest-pair matching so multiple faces keep independent FSM states.
        candidate_pairs: list[tuple[float, int, int]] = []
        for idx, c in enumerate(centroids):
            for tid, track in self._tracks.items():
                dist = float(euclidean(c, track.centroid))
                if dist <= self.max_centroid_distance_px:
                    candidate_pairs.append((dist, idx, tid))
        candidate_pairs.sort(key=lambda item: item[0])

        for _, face_idx, tid in candidate_pairs:
            if face_idx in assigned or tid in used_track_ids:
                continue
            track = self._tracks[tid]
            track.centroid = centroids[face_idx]
            track.last_seen_ts = now
            assigned[face_idx] = track
            used_track_ids.add(tid)

        for idx, c in enumerate(centroids):
            if idx not in assigned:
                tid = self._next_track_id
                self._next_track_id += 1
                track = _FaceTrack(track_id=tid, centroid=c, last_seen_ts=now)
                self._tracks[tid] = track
                assigned[idx] = track

        return [assigned[idx] for idx in range(len(face_locations))]

    def _advance_fsm(self, track: _FaceTrack, ear_avg: float, now: float) -> None:
        """Advance a single face track through the EAR blink state machine."""
        track.last_ear = ear_avg
        track.ear_history.append(ear_avg)

        if (
            track.state == LivenessState.VERIFIED
            and self.verification_ttl_sec is not None
            and track.verified_at_ts is not None
            and (now - track.verified_at_ts) > self.verification_ttl_sec
        ):
            track.blink_count = 0
            track.verified_at_ts = None
            track.closed_frames = 0
            if ear_avg >= self.ear_open_threshold:
                track.state = LivenessState.EYES_OPEN
                track.open_frames = self.min_open_frames
            else:
                track.state = LivenessState.WAITING_FOR_OPEN
                track.open_frames = 0

        if track.state == LivenessState.VERIFIED:
            return

        if track.state == LivenessState.WAITING_FOR_OPEN:
            if ear_avg >= self.ear_open_threshold:
                track.open_frames += 1
                if track.open_frames >= self.min_open_frames:
                    track.state = LivenessState.EYES_OPEN
            else:
                track.open_frames = 0
            return

        if track.state == LivenessState.EYES_OPEN:
            if ear_avg < self.ear_close_threshold:
                track.state = LivenessState.BLINK_CLOSING
                track.closed_frames = 1
            return

        if track.state == LivenessState.BLINK_CLOSING:
            if ear_avg < self.ear_close_threshold:
                track.closed_frames += 1
                if track.closed_frames > self.max_closed_frames:
                    # Eyes stayed shut too long (e.g., static closed-eye photo): reset FSM.
                    track.closed_frames = 0
                    track.open_frames = 0
                    track.state = LivenessState.WAITING_FOR_OPEN
            elif ear_avg >= self.ear_open_threshold:
                if track.closed_frames >= self.min_closed_frames:
                    track.blink_count += 1
                    track.closed_frames = 0
                    if track.blink_count >= self.required_blinks:
                        track.state = LivenessState.VERIFIED
                        track.verified_at_ts = now
                    else:
                        track.state = LivenessState.EYES_OPEN
                else:
                    # Drop brief single-frame jitter below threshold.
                    track.closed_frames = 0
                    track.state = LivenessState.EYES_OPEN

    def process_ear_sample(
        self,
        ear_avg: float,
        track_id: int | None = None,
        now: float | None = None,
    ) -> LivenessResult:
        """Directly feed an EAR scalar into the FSM (useful for deterministic unit tests)."""
        ts = time.monotonic() if now is None else float(now)
        if track_id is None:
            track_id = 1
        track = self._tracks.get(track_id)
        if track is None:
            track = _FaceTrack(track_id=track_id, centroid=(0.0, 0.0), last_seen_ts=ts)
            self._tracks[track_id] = track
            self._next_track_id = max(self._next_track_id, track_id + 1)
        track.last_seen_ts = ts
        track.ear_left = ear_avg
        track.ear_right = ear_avg
        self._advance_fsm(track, float(ear_avg), ts)
        return LivenessResult(
            track_id=track.track_id,
            state=track.state,
            is_live=(track.state == LivenessState.VERIFIED),
            ear_avg=track.last_ear,
            ear_left=track.ear_left,
            ear_right=track.ear_right,
            blink_count=track.blink_count,
            required_blinks=self.required_blinks,
            ear_history=list(track.ear_history),
        )

    def analyze_frame(
        self,
        rgb_image: np.ndarray,
        face_locations: list[tuple[int, int, int, int]],
        now: float | None = None,
    ) -> list[LivenessResult]:
        """Compute 68-pt eye landmarks, EAR, and FSM liveness state for each detected face."""
        ts = time.monotonic() if now is None else float(now)
        if not face_locations:
            self._prune_stale_tracks(ts)
            return []

        tracks = self._match_faces_to_tracks(face_locations, ts)
        landmarks_list = face_backend.face_landmarks(
            rgb_image,
            face_locations=face_locations,
            model="large",
        )

        results: list[LivenessResult] = []
        for idx, track in enumerate(tracks):
            landmarks = landmarks_list[idx] if idx < len(landmarks_list) else {}
            left_eye = [tuple(map(int, pt)) for pt in landmarks.get("left_eye", [])]
            right_eye = [tuple(map(int, pt)) for pt in landmarks.get("right_eye", [])]

            if len(left_eye) == 6 and len(right_eye) == 6:
                ear_left = compute_ear(left_eye)
                ear_right = compute_ear(right_eye)
                ear_avg = (ear_left + ear_right) / 2.0
                track.ear_left = ear_left
                track.ear_right = ear_right
                self._advance_fsm(track, ear_avg, ts)
            else:
                ear_avg = track.last_ear

            results.append(
                LivenessResult(
                    track_id=track.track_id,
                    state=track.state,
                    is_live=(track.state == LivenessState.VERIFIED),
                    ear_avg=ear_avg,
                    ear_left=track.ear_left,
                    ear_right=track.ear_right,
                    blink_count=track.blink_count,
                    required_blinks=self.required_blinks,
                    left_eye_pts=left_eye,
                    right_eye_pts=right_eye,
                    ear_history=list(track.ear_history),
                )
            )
        return results


def draw_liveness_overlay(
    frame_bgr: np.ndarray,
    face_location: tuple[int, int, int, int],
    liveness: LivenessResult,
) -> None:
    """Draw eye landmark contours and EAR/liveness badge onto a BGR frame in-place."""
    if len(liveness.left_eye_pts) == 6:
        pts_l = np.array(liveness.left_eye_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame_bgr, [pts_l], isClosed=True, color=(0, 255, 255), thickness=1)
    if len(liveness.right_eye_pts) == 6:
        pts_r = np.array(liveness.right_eye_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame_bgr, [pts_r], isClosed=True, color=(0, 255, 255), thickness=1)

    top, right, bottom, left = face_location
    badge_color = (0, 200, 80) if liveness.is_live else (0, 180, 255)
    badge = (
        f"EAR:{liveness.ear_avg:.2f} | "
        f"Blinks:{liveness.blink_count}/{liveness.required_blinks} | "
        f"{'LIVE' if liveness.is_live else liveness.state.value}"
    )
    cv2.putText(
        frame_bgr,
        badge,
        (left, bottom + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        badge_color,
        1,
        cv2.LINE_AA,
    )
