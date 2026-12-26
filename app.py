"""Streamlit Community Cloud Demo Application (Browser Camera + Session-Memory Only)."""

from __future__ import annotations

import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.encoder import (  # noqa: E402
    SUPPORTED_IMAGE_EXTENSIONS,
    FaceEncoder,
    decode_image_bytes,
    parse_student_filename,
)
from src.evaluator import BiometricEvaluator  # noqa: E402
from src.recognizer import AttendanceRecognizer, AttendanceStatus  # noqa: E402
from src.webrtc_processor import (  # noqa: E402
    AttendanceVideoProcessor,
    IceConfigStatus,
    build_rtc_configuration,
)

st.set_page_config(
    page_title="Pattern Recognition Attendance (Cloud Demo)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Initialize strictly per-visitor in-memory session storage."""
    today = date.today()
    defaults: dict[str, Any] = {
        "roster": {},
        "enrollment_photos": [],
        "encoding_records": [],
        "attendance_logs": {},
        "test_probes": [],
        "recent_events": [],
        "ear_series": [],
        "last_eval_report": None,
        "auto_follow_today": True,
        "last_system_date": today,
        "sidebar_attendance_date": today,
        "photo_seq": 0,
        "probe_seq": 0,
        "webrtc_status": (
            "caption",
            "Start the browser webcam stream or use Browser Snapshot fallback.",
        ),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_all_session_data() -> None:
    """Wipe all per-visitor data stored in session memory."""
    today = date.today()
    st.session_state.roster = {}
    st.session_state.enrollment_photos = []
    st.session_state.encoding_records = []
    st.session_state.attendance_logs = {}
    st.session_state.test_probes = []
    st.session_state.recent_events = []
    st.session_state.ear_series = []
    st.session_state.last_eval_report = None
    st.session_state.auto_follow_today = True
    st.session_state.last_system_date = today
    st.session_state.sidebar_attendance_date = today
    st.session_state.webrtc_status = (
        "caption",
        "Session memory cleared. Add students and upload photos to begin.",
    )


def _on_attendance_date_change() -> None:
    """Keep auto-follow active only when the selected date matches system today."""
    picked = st.session_state.get("sidebar_attendance_date")
    today = date.today()
    st.session_state.auto_follow_today = picked == today
    st.session_state.last_system_date = today


def _get_session_daily_df(target_date: date | str) -> pd.DataFrame:
    """Retrieve and synchronize a daily attendance DataFrame from session memory only."""
    date_str = AttendanceRecognizer.resolve_date_str(target_date)
    existing = st.session_state.attendance_logs.get(date_str)
    synced = AttendanceRecognizer.sync_daily_attendance_df(
        existing_df=existing,
        roster=st.session_state.roster,
        log_date=date_str,
    )
    st.session_state.attendance_logs[date_str] = synced
    return synced


def _status_badge_style(val: str) -> str:
    if val == AttendanceStatus.PRESENT.value:
        return "background-color: #d1fae5; color: #065f46; font-weight: 600;"
    if val == AttendanceStatus.ABSENT.value:
        return "background-color: #fef3c7; color: #92400e; font-weight: 600;"
    if val == AttendanceStatus.NOT_REGISTERED.value:
        return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
    return ""


def _points_badge_style(val: float | int) -> str:
    """Highlight bonus (>0) and minus (<0) point balances in roster tables."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return ""
    if num > 0:
        return "color: #065f46; font-weight: 700;"
    if num < 0:
        return "color: #991b1b; font-weight: 700;"
    return "color: #4b5563;"


def _safe_filename_token(text: str) -> str:
    cleaned = "_".join(text.strip().split())
    return "".join(ch for ch in cleaned if ch.isalnum() or ch in {"_", "-"})


def _rebuild_session_embeddings(
    cfg: dict[str, Any],
    auto_register_missing: bool = False,
):
    """Run FaceEncoder across in-memory photos and update session embeddings."""
    encoder = FaceEncoder(
        clip_limit=cfg["clahe_clip"],
        detection_model=cfg["detection_model"],
    )
    report, updated_roster = encoder.encode_memory_photos(
        photos=st.session_state.enrollment_photos,
        roster=st.session_state.roster,
        auto_register_missing=auto_register_missing,
    )
    st.session_state.roster = updated_roster
    st.session_state.encoding_records = report.records
    return report


def _delete_student_from_session(student_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Delete a student from session roster, photos, attendance tables, and embeddings."""
    sid = str(student_id).strip()
    removed_from_roster = sid in st.session_state.roster
    if removed_from_roster:
        del st.session_state.roster[sid]

    remaining_photos = []
    deleted_count = 0
    for photo in st.session_state.enrollment_photos:
        assigned = str(photo.get("student_id") or "").strip()
        parsed_sid = ""
        if not assigned:
            try:
                parsed_sid, _ = parse_student_filename(str(photo.get("filename", "")))
            except ValueError:
                parsed_sid = ""
        if assigned == sid or parsed_sid == sid:
            deleted_count += 1
        else:
            remaining_photos.append(photo)
    st.session_state.enrollment_photos = remaining_photos

    updated_logs = 0
    for dkey, df_log in list(st.session_state.attendance_logs.items()):
        if (df_log["student_id"] == sid).any():
            st.session_state.attendance_logs[dkey] = df_log[df_log["student_id"] != sid].reset_index(
                drop=True
            )
            updated_logs += 1

    report = _rebuild_session_embeddings(cfg, auto_register_missing=False)
    st.session_state.recent_events = []
    st.session_state.ear_series = []
    st.session_state.last_eval_report = None
    return {
        "student_id": sid,
        "removed_from_roster": removed_from_roster,
        "deleted_photos": deleted_count,
        "updated_logs": updated_logs,
        "remaining_embeddings": report.encoded_count,
    }


def _record_detection_events(detections, timestamp_str: str) -> None:
    events: list[dict[str, str]] = st.session_state.recent_events
    for det in detections:
        if det.status == AttendanceStatus.PRESENT:
            status_label = "PRESENT"
        elif det.pending_liveness:
            status_label = "PENDING BLINK"
        else:
            status_label = "NOT REGISTERED"

        entry = {
            "time": timestamp_str,
            "status": status_label,
            "student_id": det.student_id or "-",
            "name": det.name,
            "distance": f"{det.distance:.3f}" if det.distance is not None else "N/A",
            "ear": f"{det.liveness.ear_avg:.2f}" if det.liveness is not None else "-",
        }
        if not events or (
            events[0]["status"] != entry["status"]
            or events[0]["student_id"] != entry["student_id"]
        ):
            events.insert(0, entry)
    st.session_state.recent_events = events[:15]


def _render_roster_grading_controls(
    target_date: date | str,
    df_att: pd.DataFrame,
    key_prefix: str,
) -> None:
    """Render manual attendance override and bonus/minus grading controls in session memory."""
    st.subheader("Quick Attendance Override & Bonus/Minus")
    if df_att.empty:
        st.info("No students in session roster. Add students in Enrollment & Dataset first.")
        return

    row_by_id = {str(row["student_id"]): row for _, row in df_att.iterrows()}
    student_ids = list(row_by_id.keys())
    selected_sid = st.selectbox(
        "Select Student",
        options=student_ids,
        format_func=lambda sid: f"{sid} - {row_by_id[sid]['name']}",
        key=f"{key_prefix}_manage_sid",
    )
    selected_row = row_by_id[selected_sid]
    current_status = str(selected_row["status"])
    current_points = selected_row.get("points", 0)
    current_notes = "" if pd.isna(selected_row.get("notes")) else str(selected_row.get("notes", ""))
    date_str = AttendanceRecognizer.resolve_date_str(target_date)

    stat_c1, stat_c2 = st.columns(2)
    stat_c1.metric("Current Status", current_status)
    stat_c2.metric("Current Points (Bonus / Minus)", current_points)

    tog_c1, tog_c2 = st.columns(2)
    if tog_c1.button(
        "Mark PRESENT (Manual)",
        key=f"{key_prefix}_mark_present_btn",
        width="stretch",
    ):
        updated_df, _ = AttendanceRecognizer.set_student_status_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            selected_sid,
            AttendanceStatus.PRESENT,
            log_date=date_str,
        )
        st.session_state.attendance_logs[date_str] = updated_df
        st.toast(f"Marked {selected_sid} PRESENT (manual override).")
        st.rerun()

    if tog_c2.button(
        "Reset to ABSENT (Cancel Attendance)",
        key=f"{key_prefix}_reset_absent_btn",
        width="stretch",
    ):
        updated_df, _ = AttendanceRecognizer.set_student_status_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            selected_sid,
            AttendanceStatus.ABSENT,
            log_date=date_str,
        )
        st.session_state.attendance_logs[date_str] = updated_df
        st.toast(f"Reset {selected_sid} to ABSENT.")
        st.rerun()

    pts_c1, pts_c2 = st.columns(2)
    if pts_c1.button(
        "+1 Bonus",
        key=f"{key_prefix}_plus_one_btn",
        width="stretch",
    ):
        updated_df, new_pts = AttendanceRecognizer.update_student_points_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            selected_sid,
            1,
            log_date=date_str,
        )
        st.session_state.attendance_logs[date_str] = updated_df
        st.toast(f"Updated {selected_sid} points to {new_pts}.")
        st.rerun()

    if pts_c2.button(
        "-1 Minus",
        key=f"{key_prefix}_minus_one_btn",
        width="stretch",
    ):
        updated_df, new_pts = AttendanceRecognizer.update_student_points_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            selected_sid,
            -1,
            log_date=date_str,
        )
        st.session_state.attendance_logs[date_str] = updated_df
        st.toast(f"Updated {selected_sid} points to {new_pts}.")
        st.rerun()

    custom_c1, custom_c2 = st.columns([1.0, 1.4])
    custom_delta = custom_c1.number_input(
        "Custom Points (+/-)",
        value=0,
        step=1,
        key=f"{key_prefix}_custom_delta",
    )
    note_input = custom_c2.text_input(
        "Instructor Note",
        value=current_notes,
        placeholder="Optional attendance or grading note",
        key=f"{key_prefix}_note_{selected_sid}",
    )
    if st.button(
        "Apply Points",
        key=f"{key_prefix}_apply_points_btn",
        width="stretch",
    ):
        updated_df, new_pts = AttendanceRecognizer.update_student_points_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            selected_sid,
            custom_delta,
            log_date=date_str,
            notes=note_input.strip(),
        )
        st.session_state.attendance_logs[date_str] = updated_df
        st.toast(f"Applied {custom_delta:+g} to {selected_sid} (total: {new_pts}).")
        st.rerun()


def _render_permanent_deletion_panel(cfg: dict[str, Any], key_prefix: str) -> None:
    """Render in-session student deletion controls with explicit confirmation."""
    st.subheader("Remove Student from Session")
    roster = st.session_state.roster
    if not roster:
        st.info("No students in session roster.")
        return

    del_sid = st.selectbox(
        "Select Student to Remove",
        options=sorted(roster.keys()),
        format_func=lambda sid: f"{sid} - {roster[sid].get('name', '')}",
        key=f"{key_prefix}_delete_sid",
    )
    confirm_key = f"{key_prefix}_confirm_perm_delete"
    reset_flag_key = f"{key_prefix}_reset_perm_delete"
    if st.session_state.pop(reset_flag_key, False):
        st.session_state[confirm_key] = False

    confirm_delete = st.checkbox(
        "Confirm removal of student photos, embeddings, and attendance rows from this session",
        key=confirm_key,
    )
    if st.button(
        "🔴 Remove Student from Session",
        type="primary",
        disabled=not confirm_delete,
        key=f"{key_prefix}_delete_forever_btn",
        width="stretch",
    ):
        summary = _delete_student_from_session(del_sid, cfg)
        st.session_state[reset_flag_key] = True
        st.success(
            f"Removed student {del_sid} from session RAM "
            f"({summary['deleted_photos']} photo(s), {summary['updated_logs']} log(s) updated)."
        )
        st.rerun()


def render_sidebar(ice_status: IceConfigStatus) -> dict[str, Any]:
    with st.sidebar:
        st.title("🎓 Pattern Recognition")
        st.caption("Cloud Demo • Browser Camera + Session-RAM Only")
        st.info(
            "Camera frames & images are processed on the remote server and kept in your visitor RAM only. Nothing is saved to disk.",
            icon="☁️",
        )
        st.divider()

        st.subheader("WebRTC Connection (ICE)")
        if ice_status.has_turn:
            st.success(ice_status.mode)
        else:
            st.warning(ice_status.mode)
        st.caption(ice_status.detail)

        st.subheader("Recognition Parameters")
        distance_threshold = st.slider(
            "Euclidean Distance Threshold",
            min_value=0.30,
            max_value=0.75,
            value=0.50,
            step=0.01,
            help="Lower threshold reduces False Accept Rate (FAR); higher reduces False Reject Rate (FRR).",
        )
        detection_model = st.selectbox(
            "Face Detector Backend",
            options=["hog", "cnn"],
            index=0,
            help="HOG is recommended on CPU cloud instances; CNN is much slower without GPU.",
        )
        apply_clahe = st.checkbox("Enable CIE-LAB CLAHE", value=True)
        clahe_clip = st.slider(
            "CLAHE Clip Limit",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.25,
            disabled=not apply_clahe,
        )

        st.subheader("Anti-Spoofing (EAR Blink FSM)")
        require_liveness = st.checkbox("Require Blink Liveness", value=True)
        ear_threshold = st.slider(
            "EAR Close Threshold",
            min_value=0.14,
            max_value=0.26,
            value=0.21,
            step=0.01,
            disabled=not require_liveness,
        )
        required_blinks = st.slider(
            "Required Blinks",
            min_value=1,
            max_value=3,
            value=1,
            step=1,
            disabled=not require_liveness,
        )
        min_closed_frames = st.slider(
            "Min Closed Frames / Blink",
            min_value=1,
            max_value=4,
            value=1,
            step=1,
            disabled=not require_liveness,
            help="Use 1 for remote WebRTC streams or 2 for high-FPS feeds.",
        )

        today = date.today()
        if st.session_state.pop("pending_reset_to_today", False):
            st.session_state.auto_follow_today = True
            st.session_state.last_system_date = today
            st.session_state.sidebar_attendance_date = today
        elif st.session_state.last_system_date != today:
            st.session_state.last_system_date = today
            if st.session_state.auto_follow_today:
                st.session_state.sidebar_attendance_date = today

        selected_date = st.date_input(
            "Attendance Date",
            key="sidebar_attendance_date",
            on_change=_on_attendance_date_change,
        )
        if not isinstance(selected_date, date):
            selected_date = today
        if st.session_state.auto_follow_today:
            st.caption(f"Auto-syncing with today ({today.isoformat()})")
        else:
            st.caption("Custom date override active")
            if st.button("Follow Today's Date", key="reset_to_today_btn", width="stretch"):
                st.session_state.pending_reset_to_today = True
                st.rerun()

        st.divider()
        st.metric("Session Roster Students", len(st.session_state.roster))
        st.metric("Session Photos (RAM)", len(st.session_state.enrollment_photos))
        st.metric("Session 128-d Embeddings (RAM)", len(st.session_state.encoding_records))
        if st.button("🗑️ Clear My Session Memory", width="stretch"):
            _clear_all_session_data()
            st.rerun()

    return {
        "distance_threshold": distance_threshold,
        "detection_model": detection_model,
        "apply_clahe": apply_clahe,
        "clahe_clip": clahe_clip,
        "require_liveness": require_liveness,
        "ear_threshold": ear_threshold,
        "required_blinks": required_blinks,
        "min_closed_frames": min_closed_frames,
        "selected_date": selected_date,
    }


def _drain_and_apply_webrtc_telemetry(ctx: Any, target_date: date) -> bool:
    """Drain telemetry from the visitor's WebRTC processor into session memory.

    Returns True when session roster, events, or EAR series changed.
    """
    processor = getattr(ctx, "video_processor", None)
    if processor is None:
        return False

    telemetry = processor.drain_telemetry()
    changed = False
    date_str = AttendanceRecognizer.resolve_date_str(target_date)

    for mark in telemetry.get("present_marks", []):
        updated_df, newly_marked = AttendanceRecognizer.mark_present_in_df(
            st.session_state.attendance_logs.get(date_str),
            st.session_state.roster,
            student_id=mark["student_id"],
            distance=mark["distance"],
            liveness_verified=mark["liveness_verified"],
            log_date=date_str,
            timestamp_str=mark.get("timestamp"),
        )
        st.session_state.attendance_logs[date_str] = updated_df
        if newly_marked:
            changed = True

    new_events = telemetry.get("events", [])
    if new_events:
        events: list[dict[str, str]] = st.session_state.recent_events
        for entry in new_events:
            if not events or (
                events[0]["status"] != entry["status"]
                or events[0]["student_id"] != entry["student_id"]
            ):
                events.insert(0, entry)
                changed = True
        st.session_state.recent_events = events[:15]

    new_ears = telemetry.get("ear_samples", [])
    if new_ears:
        st.session_state.ear_series = (st.session_state.ear_series + new_ears)[-50:]
        changed = True

    new_status = telemetry.get("status")
    if new_status and new_status != st.session_state.webrtc_status:
        st.session_state.webrtc_status = new_status
        changed = True

    return changed


def _render_status_banner(placeholder: Any, status_tuple: tuple[str, str]) -> None:
    level, message = status_tuple
    if level == "success":
        placeholder.success(message)
    elif level == "info":
        placeholder.info(message)
    elif level == "error":
        placeholder.error(message)
    else:
        placeholder.caption(message)


def render_live_attendance_tab(
    recognizer: AttendanceRecognizer,
    cfg: dict[str, Any],
    rtc_cfg: dict[str, Any],
    ice_status: IceConfigStatus,
) -> dict[str, Any] | None:
    st.header("Live Attendance Capture & Verification")
    if recognizer.known_encodings.shape[0] == 0:
        st.warning(
            "No 128-d embeddings exist in your current session memory yet. "
            "Enroll a student and build embeddings in **Enrollment & Dataset** first; "
            "otherwise all detected faces are classified as `NOT REGISTERED`."
        )

    col_cam, col_roster = st.columns([1.35, 1.0], gap="large")
    active_date: date = cfg["selected_date"]

    with col_cam:
        st.caption(
            "Remote Processing Notice: Browser camera frames are sent to the Streamlit Cloud server "
            "for face detection, blink liveness, and 128-d matching, then discarded immediately."
        )
        capture_mode = st.radio(
            "Input Mode",
            options=[
                "Browser Live Webcam (WebRTC)",
                "Browser Snapshot / Upload Image (Fallback)",
            ],
            horizontal=True,
        )

        webrtc_ctx = None
        status_banner = None
        ear_chart_placeholder = None

        if capture_mode == "Browser Live Webcam (WebRTC)":
            if not ice_status.has_turn:
                st.info(
                    "Running with public STUN fallback (no TURN server configured in `st.secrets`). "
                    "If video stalls behind a strict firewall/NAT, switch to **Browser Snapshot / Upload Image (Fallback)**."
                )

            webrtc_ctx = webrtc_streamer(
                key="smart-attendance-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_cfg,
                video_processor_factory=AttendanceVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

            if webrtc_ctx.video_processor is not None:
                webrtc_ctx.video_processor.update_runtime_config(
                    distance_threshold=cfg["distance_threshold"],
                    detection_model=cfg["detection_model"],
                    apply_clahe=cfg["apply_clahe"],
                    clahe_clip=cfg["clahe_clip"],
                    require_liveness=cfg["require_liveness"],
                    ear_threshold=cfg["ear_threshold"],
                    required_blinks=cfg["required_blinks"],
                    min_closed_frames=cfg["min_closed_frames"],
                    roster=st.session_state.roster,
                    records=st.session_state.encoding_records,
                    detection_scale=0.5,
                )
                _drain_and_apply_webrtc_telemetry(webrtc_ctx, active_date)

            ctrl_c1, ctrl_c2 = st.columns(2)
            if ctrl_c1.button("🔄 Sync Live Roster", width="stretch"):
                _drain_and_apply_webrtc_telemetry(webrtc_ctx, active_date)
                st.rerun()
            if ctrl_c2.button("🔁 Reset Blink FSM", width="stretch"):
                if webrtc_ctx.video_processor is not None:
                    webrtc_ctx.video_processor.request_liveness_reset()
                st.session_state.ear_series = []
                st.toast("EAR blink state machine reset.")

            status_banner = st.empty()
            ear_chart_placeholder = st.empty()
            _render_status_banner(status_banner, st.session_state.webrtc_status)
            if st.session_state.ear_series:
                ear_chart_placeholder.line_chart(
                    pd.DataFrame({"EAR": st.session_state.ear_series}),
                    height=150,
                )
        else:
            snap_source = st.radio(
                "Fallback Image Source",
                options=["Browser Camera Snapshot", "Upload Photo"],
                horizontal=True,
            )
            uploaded_img = (
                st.camera_input("Capture browser snapshot")
                if snap_source == "Browser Camera Snapshot"
                else st.file_uploader(
                    "Choose a probe image",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    key="static_probe_upload",
                )
            )
            bypass_liveness_static = st.checkbox(
                "Allow single-frame check-in without blink (for static snapshot fallback)",
                value=True,
            )
            if uploaded_img is not None:
                frame_bgr = decode_image_bytes(uploaded_img.getvalue())
                if frame_bgr is None:
                    st.error("Could not decode image.")
                else:
                    result = recognizer.process_frame(
                        frame_bgr,
                        apply_clahe=cfg["apply_clahe"],
                        liveness_detector=None,
                        require_liveness=not bypass_liveness_static and cfg["require_liveness"],
                        detection_scale=1.0,
                    )
                    date_str = AttendanceRecognizer.resolve_date_str(active_date)
                    for det in result.verified_present_detections:
                        if det.student_id and det.distance is not None:
                            updated_df, _ = AttendanceRecognizer.mark_present_in_df(
                                st.session_state.attendance_logs.get(date_str),
                                st.session_state.roster,
                                student_id=det.student_id,
                                distance=det.distance,
                                liveness_verified=bool(det.liveness and det.liveness.is_live),
                                log_date=date_str,
                                timestamp_str=result.timestamp,
                            )
                            st.session_state.attendance_logs[date_str] = updated_df

                    _record_detection_events(result.detections, result.timestamp)
                    st.image(
                        cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB),
                        caption="Processed Classification Result (In Memory)",
                        width="stretch",
                    )
                    if not result.detections:
                        st.warning("No face detected in the provided image.")
                    for det in result.detections:
                        dist_str = f"{det.distance:.4f}" if det.distance is not None else "N/A"
                        st.write(
                            f"**{det.status.value}** | ID: `{det.student_id or '-'}` | "
                            f"Name: **{det.name}** | Euclidean Distance: `{dist_str}` | "
                            f"Confidence: `{det.confidence:.1f}%`"
                        )

    with col_roster:
        roster_header_placeholder = st.empty()
        roster_placeholder = st.empty()
        events_placeholder = st.empty()

        def _refresh_roster_views(target_date: date | None = None) -> pd.DataFrame:
            use_date = target_date or active_date
            roster_header_placeholder.subheader(f"Session Roster ({use_date.isoformat()})")
            df_att = _get_session_daily_df(use_date)
            present_cnt = int((df_att["status"] == AttendanceStatus.PRESENT.value).sum()) if not df_att.empty else 0
            absent_cnt = int((df_att["status"] == AttendanceStatus.ABSENT.value).sum()) if not df_att.empty else 0
            with roster_placeholder.container():
                m1, m2 = st.columns(2)
                m1.metric("PRESENT", present_cnt)
                m2.metric("ABSENT", absent_cnt)
                if df_att.empty:
                    st.info("No students registered in this session yet.")
                else:
                    styled = (
                        df_att[["student_id", "name", "status", "points", "timestamp", "distance", "notes"]]
                        .style.map(_status_badge_style, subset=["status"])
                        .map(_points_badge_style, subset=["points"])
                        .format({"distance": lambda x: f"{x:.3f}" if pd.notna(x) else "-"})
                    )
                    st.dataframe(styled, width="stretch", hide_index=True)

            with events_placeholder.container():
                st.subheader("Recent Recognition Events")
                if st.session_state.recent_events:
                    st.dataframe(
                        pd.DataFrame(st.session_state.recent_events),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No faces processed yet in this session.")
            return df_att

        df_current = _refresh_roster_views()
        if st.button("🧹 Clear Events Log", key="clear_recent_events_btn"):
            st.session_state.recent_events = []
            st.rerun()
        if not df_current.empty:
            st.download_button(
                "Download Session Attendance CSV",
                data=df_current.to_csv(index=False).encode("utf-8"),
                file_name=f"attendance_{cfg['selected_date'].isoformat()}.csv",
                mime="text/csv",
            )

        st.divider()
        _render_roster_grading_controls(
            target_date=cfg["selected_date"],
            df_att=df_current,
            key_prefix="live_roster",
        )
        with st.expander("Remove Student from Session", expanded=False):
            _render_permanent_deletion_panel(cfg, key_prefix="live_roster")

    if webrtc_ctx is not None and webrtc_ctx.state.playing:
        return {
            "webrtc_ctx": webrtc_ctx,
            "active_date": active_date,
            "status_banner": status_banner,
            "ear_chart_placeholder": ear_chart_placeholder,
            "refresh_roster_views": _refresh_roster_views,
        }
    return None


def _add_session_enrollment_photo(
    filename: str,
    image_bytes: bytes,
    student_id: str | None,
) -> str:
    st.session_state.photo_seq += 1
    seq = st.session_state.photo_seq
    photo_id = f"photo_{seq}_{datetime.now().strftime('%H%M%S')}"
    st.session_state.enrollment_photos.append(
        {
            "photo_id": photo_id,
            "filename": filename,
            "student_id": student_id,
            "image_bytes": image_bytes,
        }
    )
    return filename


def render_enrollment_tab(cfg: dict[str, Any]) -> None:
    st.header("Student Roster & 128-d Face Enrollment (Session RAM)")
    roster = st.session_state.roster

    col_roster, col_upload = st.columns([1.0, 1.2], gap="large")

    with col_roster:
        st.subheader("1. Session Course Roster")
        with st.form("add_student_form", clear_on_submit=True):
            sid = st.text_input("Student ID", placeholder="e.g., 102")
            sname = st.text_input("Student Name", placeholder="e.g., Sara Hassan")
            scourse = st.text_input("Course", value="Pattern Recognition")
            submitted = st.form_submit_button("Add / Update Student", type="primary")
            if submitted:
                sid_clean = sid.strip()
                sname_clean = sname.strip()
                scourse_clean = scourse.strip() or "Pattern Recognition"
                if not sid_clean or not sname_clean:
                    st.error("Both Student ID and Student Name are required.")
                else:
                    st.session_state.roster[sid_clean] = {
                        "name": sname_clean,
                        "course": scourse_clean,
                    }
                    st.success(f"Saved student {sid_clean}: {sname_clean} (in session memory)")
                    st.rerun()

        if roster:
            roster_rows = [
                {"student_id": k, "name": v.get("name", ""), "course": v.get("course", "")}
                for k, v in sorted(roster.items())
            ]
            st.dataframe(pd.DataFrame(roster_rows), width="stretch", hide_index=True)
        else:
            st.info("Session roster is currently empty.")

        st.divider()
        _render_permanent_deletion_panel(cfg, key_prefix="enrollment_tab")

    with col_upload:
        st.subheader("2. Add Student Photos (Session Memory Only)")
        upload_target_mode = st.radio(
            "Photo Assignment Mode",
            options=["Assign to Roster Student", "Use Filename (<student_id>_<student_name>.jpg)"],
            horizontal=True,
        )
        selected_sid = None
        if upload_target_mode == "Assign to Roster Student":
            if not roster:
                st.info("Add a student to the roster first, or switch to filename mode.")
            else:
                selected_sid = st.selectbox(
                    "Target Student",
                    options=sorted(roster.keys()),
                    format_func=lambda k: f"{k} — {roster[k]['name']}",
                )

        uploaded_photos = st.file_uploader(
            "Upload Student Face Photos",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="enrollment_photo_uploader",
        )
        if uploaded_photos and st.button("Add Uploaded Photos to Session"):
            saved_names: list[str] = []
            for uf in uploaded_photos:
                ext = Path(uf.name).suffix.lower() or ".jpg"
                if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                    ext = ".jpg"
                if upload_target_mode == "Assign to Roster Student" and selected_sid:
                    safe_name = _safe_filename_token(roster[selected_sid]["name"])
                    existing_cnt = sum(
                        1 for p in st.session_state.enrollment_photos if p.get("student_id") == selected_sid
                    )
                    suffix = f"__{existing_cnt + 1}" if existing_cnt else ""
                    target_name = f"{selected_sid}_{safe_name}{suffix}{ext}"
                    assign_sid = selected_sid
                else:
                    target_name = Path(uf.name).name
                    assign_sid = None
                saved_names.append(
                    _add_session_enrollment_photo(target_name, uf.getvalue(), assign_sid)
                )
            st.success(f"Added {len(saved_names)} photo(s) to session RAM: {', '.join(saved_names)}")

        if selected_sid:
            with st.expander("📸 Capture Enrollment Photo via Browser Camera", expanded=False):
                snap_photo = st.camera_input(
                    "Capture enrollment photo",
                    key=f"enroll_cam_{selected_sid}",
                )
                if snap_photo is not None and st.button(
                    "Save Snapshot to Session Enrollment",
                    key="save_enroll_snap_btn",
                ):
                    safe_name = _safe_filename_token(roster[selected_sid]["name"])
                    existing_cnt = sum(
                        1 for p in st.session_state.enrollment_photos if p.get("student_id") == selected_sid
                    )
                    suffix = f"__{existing_cnt + 1}" if existing_cnt else ""
                    target_name = f"{selected_sid}_{safe_name}{suffix}.jpg"
                    _add_session_enrollment_photo(target_name, snap_photo.getvalue(), selected_sid)
                    st.success(f"Saved {target_name} in session memory.")

        photos = st.session_state.enrollment_photos
        st.caption(f"Currently stored in session RAM: **{len(photos)}** image(s)")

        delete_notice = st.session_state.pop("delete_image_notice", None)
        if delete_notice:
            st.success(delete_notice)

        if photos:
            preview_idx = st.selectbox(
                "Preview CLAHE Preprocessing on Enrolled Image",
                options=list(range(len(photos))),
                format_func=lambda idx: f"{photos[idx]['filename']} ({photos[idx]['photo_id']})",
                key="enrollment_preview_idx",
            )
            chosen_photo = photos[preview_idx]
            orig_bgr = decode_image_bytes(chosen_photo["image_bytes"])
            if orig_bgr is not None:
                enc = FaceEncoder(
                    clip_limit=cfg["clahe_clip"],
                    detection_model=cfg["detection_model"],
                )
                clahe_bgr, _ = enc.preprocess_image(orig_bgr, apply_clahe=True)
                p1, p2 = st.columns(2)
                p1.image(
                    cv2.cvtColor(enc.resize_if_needed(orig_bgr), cv2.COLOR_BGR2RGB),
                    caption="Original Image",
                    width="stretch",
                )
                p2.image(
                    cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"CIE-LAB CLAHE (clip={cfg['clahe_clip']})",
                    width="stretch",
                )

            if st.button(
                "🗑️ Delete Selected Image",
                type="primary",
                key="delete_selected_raw_image_btn",
                width="stretch",
            ):
                deleted_name = chosen_photo["filename"]
                st.session_state.enrollment_photos = [
                    p for p in photos if p["photo_id"] != chosen_photo["photo_id"]
                ]
                with st.spinner(f"Rebuilding embeddings after deleting {deleted_name}..."):
                    _rebuild_session_embeddings(cfg, auto_register_missing=False)
                st.session_state.pop("enrollment_preview_idx", None)
                st.session_state["delete_image_notice"] = (
                    f"Removed {deleted_name} from session RAM and rebuilt embeddings."
                )
                st.rerun()

        st.divider()
        auto_reg = st.checkbox(
            "Auto-register student IDs parsed from filenames if missing in session roster",
            value=False,
        )
        if st.button("⚙ Build / Rebuild 128-d Embeddings (Session RAM)", type="primary"):
            with st.spinner("Applying CLAHE and extracting 128-d ResNet embeddings..."):
                report = _rebuild_session_embeddings(cfg, auto_register_missing=auto_reg)
            st.success(
                f"Encoded {report.encoded_count}/{report.total_images} image(s) "
                f"across {len(report.encoded_student_ids)} student(s) in session RAM."
            )
            if report.failed_files:
                st.warning("Some files could not be encoded:")
                st.dataframe(pd.DataFrame(report.failed_files), width="stretch", hide_index=True)


def render_evaluation_tab(cfg: dict[str, Any]) -> None:
    st.header("Biometric Evaluation (Confusion Matrix, Accuracy, FAR, FRR & EER)")
    roster = st.session_state.roster

    with st.expander("Add Test Dataset Images (Session RAM)", expanded=False):
        eval_label_type = st.radio(
            "Ground Truth Class",
            options=["Genuine Student", "Impostor / Not Registered"],
            horizontal=True,
        )
        eval_sid = None
        if eval_label_type == "Genuine Student":
            if roster:
                eval_sid = st.selectbox(
                    "Genuine Student ID",
                    options=sorted(roster.keys()),
                    format_func=lambda k: f"{k} — {roster[k]['name']}",
                    key="eval_sid_select",
                )
            else:
                st.info("Register students in Enrollment tab first.")

        test_uploads = st.file_uploader(
            "Upload Evaluation Images",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="eval_uploader",
        )
        if test_uploads and st.button("Add to Session Test Dataset"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            added = []
            for idx, uf in enumerate(test_uploads, start=1):
                ext = Path(uf.name).suffix.lower() or ".jpg"
                is_genuine = eval_label_type == "Genuine Student" and bool(eval_sid)
                if eval_label_type == "Genuine Student" and not eval_sid:
                    st.error("Select a genuine student ID first.")
                    added = []
                    break
                fname = (
                    f"{eval_sid}_test_{ts}_{idx}{ext}"
                    if is_genuine
                    else f"impostor_test_{ts}_{idx}{ext}"
                )
                st.session_state.probe_seq += 1
                st.session_state.test_probes.append(
                    {
                        "probe_id": f"probe_{st.session_state.probe_seq}",
                        "filename": fname,
                        "is_genuine": is_genuine,
                        "true_label": str(eval_sid) if is_genuine else "NOT REGISTERED",
                        "image_bytes": uf.getvalue(),
                    }
                )
                added.append(fname)
            if added:
                st.success(f"Added {len(added)} test image(s) to session memory.")

    probes = st.session_state.test_probes
    g_cnt = sum(1 for p in probes if p["is_genuine"])
    i_cnt = sum(1 for p in probes if not p["is_genuine"])
    c_info, c_clear = st.columns([3, 1])
    c_info.caption(
        f"Loaded in session RAM: **{len(probes)}** test image(s) "
        f"(Genuine: **{g_cnt}**, Impostor: **{i_cnt}**)"
    )
    if probes and c_clear.button("Clear Test Probes", width="stretch"):
        st.session_state.test_probes = []
        st.session_state.last_eval_report = None
        st.rerun()

    if st.button("📊 Run Biometric Evaluation (In Memory)", type="primary"):
        evaluator = BiometricEvaluator(
            encoding_records=st.session_state.encoding_records,
            detection_model=cfg["detection_model"],
            clahe_clip_limit=cfg["clahe_clip"],
        )
        try:
            with st.spinner("Evaluating probe embeddings and computing FAR/FRR/EER..."):
                report = evaluator.evaluate_memory_probes(
                    probes=probes,
                    threshold=cfg["distance_threshold"],
                )
            st.session_state.last_eval_report = report
        except ValueError as exc:
            st.error(str(exc))

    report = st.session_state.last_eval_report
    if report is not None:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Verification Accuracy", f"{report.accuracy * 100.0:.2f}%")
        m2.metric("Identification Accuracy", f"{report.identification_accuracy * 100.0:.2f}%")
        m3.metric("FAR", f"{report.far * 100.0:.2f}%")
        m4.metric("FRR", f"{report.frr * 100.0:.2f}%")
        eer_txt = f"{report.eer * 100.0:.2f}% (@ {report.eer_threshold:.3f})" if report.eer is not None else "N/A"
        m5.metric("EER", eer_txt)

        plot_c1, plot_c2 = st.columns(2)
        if report.far_frr_curve_png:
            plot_c1.image(report.far_frr_curve_png, caption="FAR / FRR Curve & EER", width="stretch")
        if report.confusion_matrix_png:
            plot_c2.image(report.confusion_matrix_png, caption="Confusion Matrices", width="stretch")

        dl_c1, dl_c2 = st.columns(2)
        if report.details_csv:
            dl_c1.download_button(
                "Download Evaluation Details CSV",
                data=report.details_csv.encode("utf-8"),
                file_name="evaluation_details.csv",
                mime="text/csv",
                width="stretch",
            )
        if report.summary_json:
            dl_c2.download_button(
                "Download Metrics Summary JSON",
                data=report.summary_json.encode("utf-8"),
                file_name="metrics_summary.json",
                mime="application/json",
                width="stretch",
            )

        if report.sample_results:
            st.subheader("Per-Sample Evaluation Results")
            st.dataframe(pd.DataFrame(report.sample_results), width="stretch", hide_index=True)

        if report.failed_face_detections:
            st.warning("Probe images with no detected face:")
            st.dataframe(pd.DataFrame(report.failed_face_detections), width="stretch", hide_index=True)


def render_logs_tab(cfg: dict[str, Any]) -> None:
    st.header("Session Attendance Logs (In Memory Only)")
    active_date_str = AttendanceRecognizer.resolve_date_str(cfg["selected_date"])
    if st.session_state.roster or active_date_str in st.session_state.attendance_logs:
        _get_session_daily_df(active_date_str)

    log_dates = sorted(st.session_state.attendance_logs.keys(), reverse=True)
    if not log_dates:
        st.info("No session attendance records yet. Enroll students or check in to create a session log.")
        return

    selected_date_str = st.selectbox(
        "Select Session Date",
        options=log_dates,
        format_func=lambda d: f"attendance_{d}.csv (in memory)",
    )
    if selected_date_str:
        df_log = _get_session_daily_df(selected_date_str)
        status_filter = st.radio(
            "Filter by Status",
            options=["ALL", AttendanceStatus.PRESENT.value, AttendanceStatus.ABSENT.value],
            horizontal=True,
        )
        df_view = df_log if status_filter == "ALL" else df_log[df_log["status"] == status_filter]
        st.dataframe(
            df_view.style.map(_status_badge_style, subset=["status"])
            .map(_points_badge_style, subset=["points"])
            .format({"distance": lambda x: f"{x:.3f}" if pd.notna(x) else "-"}),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            f"Download attendance_{selected_date_str}.csv",
            data=df_log.to_csv(index=False).encode("utf-8"),
            file_name=f"attendance_{selected_date_str}.csv",
            mime="text/csv",
        )

        st.divider()
        _render_roster_grading_controls(
            target_date=selected_date_str,
            df_att=df_log,
            key_prefix="logs_tab",
        )


def main() -> None:
    _init_session_state()
    rtc_cfg, ice_status = build_rtc_configuration()
    cfg = render_sidebar(ice_status)

    st.title("Pattern Recognition Student Attendance — Cloud Demo")
    st.warning(
        "**Remote Processing & Ephemeral Memory Notice:** Video frames from your browser camera and uploaded photos "
        "are sent to a **remote server** (Streamlit Community Cloud) for face detection, blink liveness, and 128-d "
        "embedding computation. All roster, photo, embedding, and attendance data live **strictly in your current "
        "visitor session's RAM**—nothing is saved to disk, and reloading or closing the tab clears your data.",
        icon="⚠️",
    )

    recognizer = AttendanceRecognizer(
        distance_threshold=cfg["distance_threshold"],
        detection_model=cfg["detection_model"],
        clahe_clip_limit=cfg["clahe_clip"],
        roster=st.session_state.roster,
        records=st.session_state.encoding_records,
    )

    tab_live, tab_enroll, tab_eval, tab_logs = st.tabs(
        [
            "📷 Live Attendance",
            "🧑‍🎓 Enrollment & Dataset",
            "📈 Biometric Evaluation",
            "🗂 Attendance Logs",
        ]
    )

    with tab_live:
        live_poll_ctx = render_live_attendance_tab(recognizer, cfg, rtc_cfg, ice_status)
    with tab_enroll:
        render_enrollment_tab(cfg)
    with tab_eval:
        render_evaluation_tab(cfg)
    with tab_logs:
        render_logs_tab(cfg)

    # Poll WebRTC processor telemetry at the end of main() so all tabs finish rendering first.
    if live_poll_ctx is not None:
        webrtc_ctx = live_poll_ctx["webrtc_ctx"]
        active_date = live_poll_ctx["active_date"]
        status_banner = live_poll_ctx["status_banner"]
        ear_chart_placeholder = live_poll_ctx["ear_chart_placeholder"]
        refresh_roster_views = live_poll_ctx["refresh_roster_views"]

        while webrtc_ctx.state.playing:
            if st.session_state.auto_follow_today and date.today() != active_date:
                st.rerun()

            if _drain_and_apply_webrtc_telemetry(webrtc_ctx, active_date):
                if status_banner is not None:
                    _render_status_banner(status_banner, st.session_state.webrtc_status)
                if ear_chart_placeholder is not None and st.session_state.ear_series:
                    ear_chart_placeholder.line_chart(
                        pd.DataFrame({"EAR": st.session_state.ear_series}),
                        height=150,
                    )
                refresh_roster_views(active_date)

            time.sleep(0.4)


if __name__ == "__main__":
    main()
