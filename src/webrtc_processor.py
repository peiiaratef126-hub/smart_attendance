"""WebRTC TURN/STUN configuration and thread-safe per-visitor video processor."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase
from streamlit_webrtc.credentials import (
    get_cloudflare_ice_servers,
    get_twilio_ice_servers,
)

from src.liveness import BlinkLivenessDetector
from src.recognizer import AttendanceRecognizer, AttendanceStatus

DEFAULT_STUN_SERVER = {"urls": ["stun:stun.l.google.com:19302"]}


@dataclass(frozen=True)
class IceConfigStatus:
    """Human-readable ICE/TURN status without exposing secret credentials."""

    has_turn: bool
    mode: str
    detail: str


def _safe_read_secrets() -> dict[str, Any]:
    """Read st.secrets safely without raising when no secrets.toml is configured."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def _normalize_urls(raw_urls: Any) -> list[str] | str | None:
    if isinstance(raw_urls, str):
        cleaned = raw_urls.strip()
        return [cleaned] if cleaned else None
    if isinstance(raw_urls, (list, tuple)):
        urls = [str(u).strip() for u in raw_urls if str(u).strip()]
        return urls or None
    return None


def _build_turn_entry(
    urls_val: Any,
    username: Any = None,
    credential: Any = None,
) -> dict[str, Any] | None:
    urls = _normalize_urls(urls_val)
    if not urls:
        return None
    entry: dict[str, Any] = {"urls": urls}
    if username:
        entry["username"] = str(username)
    if credential:
        entry["credential"] = str(credential)
    return entry


def build_rtc_configuration(
    secrets_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], IceConfigStatus]:
    """Build RTCConfiguration using TURN servers from st.secrets with STUN fallback.

    Supported st.secrets layouts (never hardcoded or committed):
      1. ice_servers = [{urls = ..., username = ..., credential = ...}] (or JSON string)
      2. [turn] section with urls (or url), username, credential
      3. Top-level TURN_URL / TURN_URLS, TURN_USERNAME, TURN_CREDENTIAL
      4. Cloudflare Realtime TURN: CLOUDFLARE_TURN_KEY_ID + CLOUDFLARE_TURN_KEY_API_TOKEN (or [cloudflare])
      5. Twilio NTS: TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN (or [twilio])
    """
    secrets = _safe_read_secrets() if secrets_override is None else dict(secrets_override)
    ice_servers: list[dict[str, Any]] = []
    turn_provider: str | None = None

    # 1. Explicit ice_servers list or JSON string.
    raw_ice = secrets.get("ice_servers")
    if isinstance(raw_ice, str):
        try:
            raw_ice = json.loads(raw_ice)
        except json.JSONDecodeError:
            raw_ice = None
    if isinstance(raw_ice, list):
        for item in raw_ice:
            if isinstance(item, dict) and item.get("urls"):
                entry = _build_turn_entry(
                    item.get("urls"),
                    item.get("username"),
                    item.get("credential"),
                )
                if entry:
                    ice_servers.append(entry)
                    if any("turn" in str(u).lower() for u in (entry["urls"] if isinstance(entry["urls"], list) else [entry["urls"]])):
                        turn_provider = "custom ice_servers"

    # 2. [turn] table in st.secrets.
    turn_sec = secrets.get("turn")
    if isinstance(turn_sec, dict) or hasattr(turn_sec, "items"):
        turn_dict = dict(turn_sec)
        entry = _build_turn_entry(
            turn_dict.get("urls") or turn_dict.get("url"),
            turn_dict.get("username"),
            turn_dict.get("credential") or turn_dict.get("password"),
        )
        if entry:
            ice_servers.append(entry)
            turn_provider = "static TURN secret"

    # 3. Flat TURN_* keys in st.secrets.
    flat_entry = _build_turn_entry(
        secrets.get("TURN_URLS") or secrets.get("TURN_URL") or secrets.get("turn_url"),
        secrets.get("TURN_USERNAME") or secrets.get("turn_username"),
        secrets.get("TURN_CREDENTIAL") or secrets.get("turn_credential"),
    )
    if flat_entry:
        ice_servers.append(flat_entry)
        turn_provider = turn_provider or "static TURN secret"

    # 4. Cloudflare Realtime TURN credentials (1,000 GB/month free tier).
    cf_section = secrets.get("cloudflare")
    cf_dict = dict(cf_section) if (isinstance(cf_section, dict) or hasattr(cf_section, "items")) else {}
    cf_key_id = secrets.get("CLOUDFLARE_TURN_KEY_ID") or cf_dict.get("turn_key_id") or cf_dict.get("key_id")
    cf_api_token = (
        secrets.get("CLOUDFLARE_TURN_KEY_API_TOKEN")
        or cf_dict.get("turn_key_api_token")
        or cf_dict.get("api_token")
    )
    if cf_key_id and cf_api_token:
        try:
            cf_servers = get_cloudflare_ice_servers(str(cf_key_id), str(cf_api_token))
            for srv in cf_servers:
                if isinstance(srv, dict) and srv.get("urls"):
                    ice_servers.append(dict(srv))
            if cf_servers:
                turn_provider = "Cloudflare Realtime TURN"
        except Exception:
            pass

    # 5. Twilio Network Traversal Service credentials.
    tw_section = secrets.get("twilio")
    tw_dict = dict(tw_section) if (isinstance(tw_section, dict) or hasattr(tw_section, "items")) else {}
    tw_sid = secrets.get("TWILIO_ACCOUNT_SID") or tw_dict.get("account_sid")
    tw_token = secrets.get("TWILIO_AUTH_TOKEN") or tw_dict.get("auth_token")
    if tw_sid and tw_token:
        try:
            tw_servers = get_twilio_ice_servers(str(tw_sid), str(tw_token))
            for srv in tw_servers:
                if isinstance(srv, dict) and srv.get("urls"):
                    ice_servers.append(dict(srv))
            if tw_servers:
                turn_provider = "Twilio TURN"
        except Exception:
            pass

    # Always include public Google STUN alongside TURN or as fallback.
    has_stun = any(
        "stun:" in str(srv.get("urls", "")).lower()
        for srv in ice_servers
    )
    if not has_stun:
        ice_servers.append(dict(DEFAULT_STUN_SERVER))

    has_turn = turn_provider is not None
    if has_turn:
        status = IceConfigStatus(
            has_turn=True,
            mode=f"TURN + STUN ({turn_provider})",
            detail="Configured via st.secrets. Direct P2P or TURN relay will be used.",
        )
    else:
        status = IceConfigStatus(
            has_turn=False,
            mode="STUN fallback (stun.l.google.com:19302)",
            detail="No TURN secret found in st.secrets. Use Browser Snapshot fallback if WebRTC fails behind strict NAT.",
        )
    return {"iceServers": ice_servers}, status


class AttendanceVideoProcessor(VideoProcessorBase):
    """Per-visitor WebRTC processor running CLAHE, 128-d matching, and EAR blink liveness."""

    def __init__(self) -> None:
        self._config_lock = threading.Lock()
        self._output_lock = threading.Lock()

        self._distance_threshold: float = 0.50
        self._detection_model: str = "hog"
        self._apply_clahe: bool = True
        self._clahe_clip: float = 2.0
        self._require_liveness: bool = True
        self._ear_threshold: float = 0.21
        self._required_blinks: int = 1
        self._min_closed_frames: int = 1
        self._detection_scale: float = 0.5

        self._roster: dict[str, dict[str, str]] = {}
        self._records: list[dict[str, Any]] = []
        self._recognizer_sig: tuple[Any, ...] | None = None
        self._recognizer = AttendanceRecognizer()
        self._liveness_cfg: tuple[float, int, int] = (0.21, 1, 1)
        self._liveness_detector = BlinkLivenessDetector(
            ear_close_threshold=0.21,
            ear_open_threshold=0.24,
            min_open_frames=2,
            min_closed_frames=1,
            required_blinks=1,
        )
        self._pending_reset: bool = False

        self._pending_present_marks: list[dict[str, Any]] = []
        self._recent_events: list[dict[str, str]] = []
        self._ear_samples: list[float] = []
        self._latest_status: tuple[str, str] = (
            "caption",
            "Scanning browser webcam feed for faces...",
        )

    def update_runtime_config(
        self,
        *,
        distance_threshold: float,
        detection_model: str,
        apply_clahe: bool,
        clahe_clip: float,
        require_liveness: bool,
        ear_threshold: float,
        required_blinks: int,
        min_closed_frames: int,
        roster: dict[str, dict[str, str]],
        records: list[dict[str, Any]],
        detection_scale: float = 0.5,
    ) -> None:
        """Push updated visitor settings and enrolled embeddings from the main thread."""
        with self._config_lock:
            self._distance_threshold = float(distance_threshold)
            self._detection_model = str(detection_model)
            self._apply_clahe = bool(apply_clahe)
            self._clahe_clip = float(clahe_clip)
            self._require_liveness = bool(require_liveness)
            self._ear_threshold = float(ear_threshold)
            self._required_blinks = int(required_blinks)
            self._min_closed_frames = int(min_closed_frames)
            self._detection_scale = float(detection_scale)
            self._roster = {str(k): dict(v) for k, v in roster.items()}
            self._records = [dict(r) for r in records]

            rec_sig = (
                round(self._distance_threshold, 4),
                self._detection_model,
                round(self._clahe_clip, 4),
                tuple(sorted((k, v.get("name", ""), v.get("course", "")) for k, v in self._roster.items())),
                tuple(
                    (str(r.get("student_id", "")), str(r.get("photo_id", "")), len(r.get("encoding", [])))
                    for r in self._records
                ),
            )
            if rec_sig != self._recognizer_sig:
                self._recognizer_sig = rec_sig
                self._recognizer = AttendanceRecognizer(
                    distance_threshold=self._distance_threshold,
                    detection_model=self._detection_model,
                    clahe_clip_limit=self._clahe_clip,
                    roster=self._roster,
                    records=self._records,
                )

            new_liv_cfg = (
                round(self._ear_threshold, 3),
                self._required_blinks,
                self._min_closed_frames,
            )
            if new_liv_cfg != self._liveness_cfg:
                self._liveness_cfg = new_liv_cfg
                self._liveness_detector = BlinkLivenessDetector(
                    ear_close_threshold=self._ear_threshold,
                    ear_open_threshold=max(self._ear_threshold + 0.03, 0.24),
                    min_open_frames=2,
                    min_closed_frames=self._min_closed_frames,
                    required_blinks=self._required_blinks,
                )

    def request_liveness_reset(self) -> None:
        """Signal the WebRTC thread to reset its blink FSM state."""
        with self._config_lock:
            self._pending_reset = True
        with self._output_lock:
            self._ear_samples.clear()

    def drain_telemetry(self) -> dict[str, Any]:
        """Pop buffered attendance marks, events, EAR samples, and status for the visitor session."""
        with self._output_lock:
            marks = list(self._pending_present_marks)
            self._pending_present_marks.clear()
            events = list(self._recent_events)
            self._recent_events.clear()
            ears = list(self._ear_samples)
            self._ear_samples.clear()
            status = self._latest_status
        return {
            "present_marks": marks,
            "events": events,
            "ear_samples": ears,
            "status": status,
        }

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process incoming WebRTC video frame in the background worker thread."""
        bgr = frame.to_ndarray(format="bgr24")
        with self._config_lock:
            recognizer = self._recognizer
            apply_clahe = self._apply_clahe
            require_liveness = self._require_liveness
            detection_scale = self._detection_scale
            liveness_detector = self._liveness_detector if require_liveness else None
            if self._pending_reset:
                self._liveness_detector.reset()
                self._pending_reset = False

        result = recognizer.process_frame(
            bgr,
            apply_clahe=apply_clahe,
            liveness_detector=liveness_detector,
            require_liveness=require_liveness,
            detection_scale=detection_scale,
        )

        with self._output_lock:
            if result.detections:
                for det in result.detections:
                    if det.status == AttendanceStatus.PRESENT:
                        status_label = "PRESENT"
                    elif det.pending_liveness:
                        status_label = "PENDING BLINK"
                    else:
                        status_label = "NOT REGISTERED"

                    entry = {
                        "time": result.timestamp,
                        "status": status_label,
                        "student_id": det.student_id or "-",
                        "name": det.name,
                        "distance": f"{det.distance:.3f}" if det.distance is not None else "N/A",
                        "ear": f"{det.liveness.ear_avg:.2f}" if det.liveness is not None else "-",
                    }
                    if not self._recent_events or (
                        self._recent_events[-1]["status"] != entry["status"]
                        or self._recent_events[-1]["student_id"] != entry["student_id"]
                    ):
                        self._recent_events.append(entry)
                self._recent_events = self._recent_events[-15:]

                for det in result.verified_present_detections:
                    if det.student_id and det.distance is not None:
                        self._pending_present_marks.append(
                            {
                                "student_id": det.student_id,
                                "distance": float(det.distance),
                                "liveness_verified": bool(det.liveness and det.liveness.is_live),
                                "timestamp": result.timestamp,
                            }
                        )

                primary = result.detections[0]
                if primary.liveness is not None:
                    self._ear_samples.append(float(primary.liveness.ear_avg))
                    self._ear_samples = self._ear_samples[-50:]

                if primary.pending_liveness:
                    self._latest_status = (
                        "info",
                        f"Matched {primary.name} ({primary.student_id}) — blink naturally to verify liveness.",
                    )
                elif primary.status == AttendanceStatus.NOT_REGISTERED:
                    self._latest_status = (
                        "error",
                        "Detected face classified as NOT REGISTERED.",
                    )
                else:
                    self._latest_status = (
                        "success",
                        f"Verified PRESENT: {primary.student_id} — {primary.name}",
                    )
            else:
                self._latest_status = (
                    "caption",
                    "Scanning browser webcam feed for faces...",
                )

        return av.VideoFrame.from_ndarray(result.annotated_bgr, format="bgr24")
