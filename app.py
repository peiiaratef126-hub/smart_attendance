"""Main Streamlit GUI Application for the Pattern Recognition Student Attendance System."""

from __future__ import annotations

import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    ATTENDANCE_LOGS_DIR,
    ENCODINGS_PKL_PATH,
    EVALUATION_DIR,
    RAW_STUDENTS_DIR,
    STUDENTS_JSON_PATH,
    TEST_DATASET_DIR,
)
from src.encoder import (  # noqa: E402
    SUPPORTED_IMAGE_EXTENSIONS,
    FaceEncoder,
    load_encodings_database,
    load_students_roster,
    save_students_roster,
)
from src.evaluator import BiometricEvaluator, discover_test_samples  # noqa: E402
from src.liveness import BlinkLivenessDetector  # noqa: E402
from src.recognizer import (  # noqa: E402
    AttendanceRecognizer,
    AttendanceStatus,
    list_v4l2_devices,
    open_v4l2_camera,
)

st.set_page_config(
    page_title="Pattern Recognition Attendance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    today = date.today()
    defaults = {
        "camera_running": False,
        "recent_events": [],
        "ear_series": [],
        "last_eval_report": None,
        "liveness_detector": None,
        "liveness_cfg": None,
        "auto_follow_today": True,
        "last_system_date": today,
        "sidebar_attendance_date": today,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _on_attendance_date_change() -> None:
    """Keep auto-follow active only when the selected date matches system today."""
    picked = st.session_state.get("sidebar_attendance_date")
    today = date.today()
    st.session_state.auto_follow_today = (picked == today)
    st.session_state.last_system_date = today


def _get_liveness_detector(
    ear_threshold: float,
    required_blinks: int,
    min_closed_frames: int,
) -> BlinkLivenessDetector:
    cfg = (round(ear_threshold, 3), int(required_blinks), int(min_closed_frames))
    if st.session_state.liveness_detector is None or st.session_state.liveness_cfg != cfg:
        st.session_state.liveness_detector = BlinkLivenessDetector(
            ear_close_threshold=ear_threshold,
            ear_open_threshold=max(ear_threshold + 0.03, 0.24),
            min_open_frames=2,
            min_closed_frames=min_closed_frames,
            required_blinks=required_blinks,
        )
        st.session_state.liveness_cfg = cfg
    return st.session_state.liveness_detector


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


def _clear_cached_session_state() -> None:
    """Reset cached session values after destructive student/database changes."""
    st.session_state.camera_running = False
    st.session_state.recent_events = []
    st.session_state.ear_series = []
    st.session_state.last_eval_report = None
    st.session_state.liveness_detector = None
    st.session_state.liveness_cfg = None


def _render_roster_grading_controls(
    recognizer: AttendanceRecognizer,
    target_date: date | str,
    df_att: pd.DataFrame,
    key_prefix: str,
) -> None:
    """Render manual attendance override and bonus/minus grading controls."""
    st.subheader("Quick Attendance Override & Bonus/Minus")
    if df_att.empty:
        st.info("No students in roster. Add students in Enrollment & Dataset first.")
        return

    # Map student_id -> display metadata from the current daily attendance table.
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

    stat_c1, stat_c2 = st.columns(2)
    stat_c1.metric("Current Status", current_status)
    stat_c2.metric("Current Points (Bonus / Minus)", current_points)

    # Manual attendance toggle buttons: mark present or reset back to absent.
    tog_c1, tog_c2 = st.columns(2)
    if tog_c1.button(
        "Mark PRESENT (Manual)",
        key=f"{key_prefix}_mark_present_btn",
        use_container_width=True,
    ):
        recognizer.set_student_status(
            selected_sid,
            AttendanceStatus.PRESENT,
            date_str=target_date,
        )
        st.toast(f"Marked {selected_sid} PRESENT (manual override).")
        st.rerun()

    if tog_c2.button(
        "Reset to ABSENT (Cancel Attendance)",
        key=f"{key_prefix}_reset_absent_btn",
        use_container_width=True,
    ):
        recognizer.set_student_status(
            selected_sid,
            AttendanceStatus.ABSENT,
            date_str=target_date,
        )
        st.toast(f"Reset {selected_sid} to ABSENT.")
        st.rerun()

    # Quick +1/-1 buttons and custom numeric delta grading input.
    pts_c1, pts_c2 = st.columns(2)
    if pts_c1.button(
        "+1 Bonus",
        key=f"{key_prefix}_plus_one_btn",
        use_container_width=True,
    ):
        new_pts = recognizer.update_student_points(selected_sid, 1, date_str=target_date)
        st.toast(f"Updated {selected_sid} points to {new_pts}.")
        st.rerun()

    if pts_c2.button(
        "-1 Minus",
        key=f"{key_prefix}_minus_one_btn",
        use_container_width=True,
    ):
        new_pts = recognizer.update_student_points(selected_sid, -1, date_str=target_date)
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
        use_container_width=True,
    ):
        new_pts = recognizer.update_student_points(
            selected_sid,
            custom_delta,
            date_str=target_date,
            notes=note_input.strip(),
        )
        st.toast(f"Applied {custom_delta:+g} to {selected_sid} (total: {new_pts}).")
        st.rerun()


def _rebuild_embeddings(
    recognizer: AttendanceRecognizer,
    cfg: dict,
    auto_register_missing: bool = False,
):
    """Run FaceEncoder across raw_students and refresh in-memory recognizer vectors."""
    encoder = FaceEncoder(
        clip_limit=cfg["clahe_clip"],
        detection_model=cfg["detection_model"],
    )
    report = encoder.encode_directory(
        raw_dir=RAW_STUDENTS_DIR,
        students_json_path=STUDENTS_JSON_PATH,
        encodings_pkl_path=ENCODINGS_PKL_PATH,
        auto_register_missing=auto_register_missing,
    )
    recognizer.reload_database()
    return report


def _render_permanent_deletion_panel(
    recognizer: AttendanceRecognizer,
    key_prefix: str,
) -> None:
    """Render permanent student deletion controls with explicit confirmation."""
    st.subheader("Delete Student Permanently")
    roster = load_students_roster(STUDENTS_JSON_PATH)
    if not roster:
        st.info("No students registered to delete.")
        return

    del_sid = st.selectbox(
        "Select Student to Delete",
        options=sorted(roster.keys()),
        format_func=lambda sid: f"{sid} - {roster[sid].get('name', '')}",
        key=f"{key_prefix}_delete_sid",
    )
    confirm_key = f"{key_prefix}_confirm_perm_delete"
    reset_flag_key = f"{key_prefix}_reset_perm_delete"
    if st.session_state.pop(reset_flag_key, False):
        st.session_state[confirm_key] = False

    confirm_delete = st.checkbox(
        "Confirm permanent deletion of photo, embedding, and roster data",
        key=confirm_key,
    )
    st.caption(
        "This removes the student from `students.json`, deletes raw photos in `data/raw_students/`, "
        "clears their rows from attendance logs, and rebuilds `data/encodings.pkl`."
    )
    if st.button(
        "🔴 Delete Student Forever",
        type="primary",
        disabled=not confirm_delete,
        key=f"{key_prefix}_delete_forever_btn",
        use_container_width=True,
    ):
        summary = recognizer.delete_student_permanently(del_sid)
        _clear_cached_session_state()
        st.session_state[reset_flag_key] = True
        st.success(
            f"Deleted student {del_sid} permanently "
            f"({len(summary['deleted_photos'])} photo(s), {len(summary['updated_logs'])} log(s) updated)."
        )
        st.rerun()


def _record_detection_events(detections, timestamp_str: str) -> bool:
    events: list[dict[str, str]] = st.session_state.recent_events
    changed = False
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
            changed = True
    st.session_state.recent_events = events[:15]
    return changed


def _safe_filename_token(text: str) -> str:
    cleaned = "_".join(text.strip().split())
    return "".join(ch for ch in cleaned if ch.isalnum() or ch in {"_", "-"})


def render_sidebar() -> dict:
    with st.sidebar:
        st.title("🎓 Pattern Recognition")
        st.caption("100% Localhost • Offline Biometric Attendance (Fedora V4L2)")
        st.divider()

        v4l2_devices = list_v4l2_devices()
        camera_index = st.selectbox(
            "V4L2 Camera Device",
            options=v4l2_devices,
            format_func=lambda idx: f"/dev/video{idx}",
        )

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
            help="HOG is fast on CPU; CNN is heavier (requires GPU/dlib CUDA for real-time).",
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
            help="Use 1 for Streamlit live UI (~12 FPS) or 2 for high-FPS V4L2 capture.",
        )

        today = date.today()
        # Handle Follow Today's Date click or midnight rollover BEFORE date_input is instantiated.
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
            if st.button("Follow Today's Date", key="reset_to_today_btn", use_container_width=True):
                st.session_state.pending_reset_to_today = True
                st.rerun()

        st.divider()
        roster = load_students_roster(STUDENTS_JSON_PATH)
        db = load_encodings_database(ENCODINGS_PKL_PATH)
        st.metric("Roster Students", len(roster))
        st.metric("Enrolled 128-d Embeddings", len(db.get("records", [])))

    return {
        "camera_index": camera_index,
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


def render_live_attendance_tab(recognizer: AttendanceRecognizer, cfg: dict) -> None:
    st.header("Live Attendance Capture & Verification")
    if recognizer.known_encodings.shape[0] == 0:
        st.warning(
            "No 128-d student embeddings found in `data/encodings.pkl`. "
            "Upload student photos and rebuild embeddings in the **Enrollment & Dataset** tab first; "
            "otherwise all detected faces are classified as `NOT REGISTERED`."
        )

    col_cam, col_roster = st.columns([1.35, 1.0], gap="large")

    with col_roster:
        active_date: date = cfg["selected_date"]
        roster_header_placeholder = st.empty()
        roster_placeholder = st.empty()
        events_placeholder = st.empty()

        def _refresh_roster_views(target_date: date | None = None) -> pd.DataFrame:
            use_date = target_date or active_date
            roster_header_placeholder.subheader(f"Live Roster ({use_date.isoformat()})")
            df_att = recognizer.load_daily_attendance(use_date)
            present_cnt = int((df_att["status"] == AttendanceStatus.PRESENT.value).sum()) if not df_att.empty else 0
            absent_cnt = int((df_att["status"] == AttendanceStatus.ABSENT.value).sum()) if not df_att.empty else 0
            with roster_placeholder.container():
                m1, m2 = st.columns(2)
                m1.metric("PRESENT", present_cnt)
                m2.metric("ABSENT", absent_cnt)
                if df_att.empty:
                    st.info("No students registered in data/students.json.")
                else:
                    styled = (
                        df_att[["student_id", "name", "status", "points", "timestamp", "distance", "notes"]]
                        .style.map(_status_badge_style, subset=["status"])
                        .map(_points_badge_style, subset=["points"])
                        .format({"distance": lambda x: f"{x:.3f}" if pd.notna(x) else "-"})
                    )
                    st.dataframe(styled, use_container_width=True, hide_index=True)

            with events_placeholder.container():
                st.subheader("Recent Recognition Events")
                if st.session_state.recent_events:
                    st.dataframe(
                        pd.DataFrame(st.session_state.recent_events),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No faces processed yet in this session.")
            return df_att

        df_current = _refresh_roster_views()
        # Clear in-memory recognition event log directly below Recent Recognition Events.
        if st.button("🧹 Clear Events Log", key="clear_recent_events_btn"):
            st.session_state.recent_events = []
            st.rerun()
        if not df_current.empty:
            st.download_button(
                "Download Daily Attendance CSV",
                data=df_current.to_csv(index=False).encode("utf-8"),
                file_name=f"attendance_{cfg['selected_date'].isoformat()}.csv",
                mime="text/csv",
            )

        st.divider()
        _render_roster_grading_controls(
            recognizer=recognizer,
            target_date=cfg["selected_date"],
            df_att=df_current,
            key_prefix="live_roster",
        )
        with st.expander("Permanent Student Deletion", expanded=False):
            _render_permanent_deletion_panel(recognizer, key_prefix="live_roster")

    with col_cam:
        capture_mode = st.radio(
            "Input Mode",
            options=["Live V4L2 Webcam Stream", "Upload / Snapshot Image Check-In"],
            horizontal=True,
        )

        if capture_mode == "Live V4L2 Webcam Stream":
            btn_c1, btn_c2, btn_c3 = st.columns(3)
            if btn_c1.button("▶ Start V4L2 Camera", type="primary", use_container_width=True):
                st.session_state.camera_running = True
            if btn_c2.button("⏹ Stop Camera", use_container_width=True):
                st.session_state.camera_running = False
            if btn_c3.button("🔄 Reset Blink FSM", use_container_width=True):
                if st.session_state.liveness_detector is not None:
                    st.session_state.liveness_detector.reset()
                st.session_state.ear_series = []
                st.toast("EAR blink state machine reset.")

            video_placeholder = st.empty()
            status_banner = st.empty()
            ear_chart_placeholder = st.empty()

            if st.session_state.camera_running:
                detector = (
                    _get_liveness_detector(
                        cfg["ear_threshold"],
                        cfg["required_blinks"],
                        cfg["min_closed_frames"],
                    )
                    if cfg["require_liveness"]
                    else None
                )
                try:
                    cap = open_v4l2_camera(camera_index=cfg["camera_index"])
                except RuntimeError as exc:
                    st.session_state.camera_running = False
                    st.error(str(exc))
                else:
                    try:
                        while st.session_state.camera_running:
                            # If midnight passes while streaming in auto-follow mode, rerun to switch date/CSV.
                            if st.session_state.auto_follow_today and date.today() != active_date:
                                st.rerun()

                            ok, frame = cap.read()
                            if not ok or frame is None:
                                status_banner.error("Failed to read frame from V4L2 camera.")
                                break

                            result = recognizer.process_frame(
                                frame,
                                apply_clahe=cfg["apply_clahe"],
                                liveness_detector=detector,
                                require_liveness=cfg["require_liveness"],
                                detection_scale=0.5,
                                mark_attendance=True,
                                log_date=cfg["selected_date"],
                            )

                            rgb_annotated = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
                            video_placeholder.image(
                                rgb_annotated,
                                caption=f"V4L2 /dev/video{cfg['camera_index']} • {result.timestamp}",
                                use_container_width=True,
                            )

                            if result.detections:
                                events_changed = _record_detection_events(
                                    result.detections, result.timestamp
                                )
                                primary = result.detections[0]
                                if primary.liveness is not None:
                                    st.session_state.ear_series.append(primary.liveness.ear_avg)
                                    st.session_state.ear_series = st.session_state.ear_series[-50:]

                                if result.newly_marked_ids:
                                    status_banner.success(
                                        f"Marked PRESENT: {', '.join(result.newly_marked_ids)}"
                                    )
                                    _refresh_roster_views()
                                else:
                                    if events_changed:
                                        _refresh_roster_views()
                                    if primary.pending_liveness:
                                        status_banner.info(
                                            f"Matched {primary.name} ({primary.student_id}) — blink naturally to verify liveness."
                                        )
                                    elif primary.status == AttendanceStatus.NOT_REGISTERED:
                                        status_banner.error("Detected face classified as NOT REGISTERED.")
                                    else:
                                        status_banner.success(
                                            f"Verified PRESENT: {primary.student_id} — {primary.name}"
                                        )
                            else:
                                status_banner.caption("Scanning V4L2 feed for faces...")

                            if st.session_state.ear_series:
                                ear_chart_placeholder.line_chart(
                                    pd.DataFrame({"EAR": st.session_state.ear_series}),
                                    height=150,
                                )
                            time.sleep(0.02)
                    finally:
                        cap.release()
            else:
                video_placeholder.info(
                    "Click **Start V4L2 Camera** above to begin local webcam attendance."
                )
        else:
            st.session_state.camera_running = False
            snap_source = st.radio(
                "Image Source",
                options=["Upload Photo", "Browser Camera Snapshot"],
                horizontal=True,
            )
            uploaded_img = None
            if snap_source == "Upload Photo":
                uploaded_img = st.file_uploader(
                    "Choose a probe image",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    key="static_probe_upload",
                )
            else:
                uploaded_img = st.camera_input("Capture snapshot")

            bypass_liveness_static = st.checkbox(
                "Allow single-frame check-in without blink (for static photo testing)",
                value=True,
            )
            if uploaded_img is not None:
                raw_bytes = np.frombuffer(uploaded_img.getvalue(), dtype=np.uint8)
                frame_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    st.error("Could not decode uploaded image.")
                else:
                    result = recognizer.process_frame(
                        frame_bgr,
                        apply_clahe=cfg["apply_clahe"],
                        liveness_detector=None,
                        require_liveness=not bypass_liveness_static and cfg["require_liveness"],
                        detection_scale=1.0,
                        mark_attendance=True,
                        log_date=cfg["selected_date"],
                    )
                    st.image(
                        cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB),
                        caption="Processed Classification Result",
                        use_container_width=True,
                    )
                    _record_detection_events(result.detections, result.timestamp)
                    _refresh_roster_views()
                    if not result.detections:
                        st.warning("No face detected in the provided image.")
                    for det in result.detections:
                        dist_str = f"{det.distance:.4f}" if det.distance is not None else "N/A"
                        st.write(
                            f"**{det.status.value}** | ID: `{det.student_id or '-'}` | "
                            f"Name: **{det.name}** | Euclidean Distance: `{dist_str}` | "
                            f"Confidence: `{det.confidence:.1f}%`"
                        )


def render_enrollment_tab(recognizer: AttendanceRecognizer, cfg: dict) -> None:
    st.header("Student Roster & 128-d Face Dataset Enrollment")
    roster = load_students_roster(STUDENTS_JSON_PATH)

    col_roster, col_upload = st.columns([1.0, 1.2], gap="large")

    with col_roster:
        st.subheader("1. Course Roster (`data/students.json`)")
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
                    roster[sid_clean] = {"name": sname_clean, "course": scourse_clean}
                    save_students_roster(roster, STUDENTS_JSON_PATH)
                    recognizer.reload_database()
                    st.success(f"Saved student {sid_clean}: {sname_clean}")
                    st.rerun()

        if roster:
            roster_rows = [
                {"student_id": k, "name": v.get("name", ""), "course": v.get("course", "")}
                for k, v in sorted(roster.items())
            ]
            st.dataframe(pd.DataFrame(roster_rows), use_container_width=True, hide_index=True)

        else:
            st.info("Roster is currently empty.")

        st.divider()
        _render_permanent_deletion_panel(recognizer, key_prefix="enrollment_tab")

    with col_upload:
        st.subheader("2. Upload Student Photos (`data/raw_students/`)")
        upload_target_mode = st.radio(
            "Photo Naming Mode",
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
        if uploaded_photos and st.button("Save Uploaded Photos"):
            RAW_STUDENTS_DIR.mkdir(parents=True, exist_ok=True)
            saved_names: list[str] = []
            for idx, uf in enumerate(uploaded_photos, start=1):
                ext = Path(uf.name).suffix.lower() or ".jpg"
                if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                    ext = ".jpg"
                if upload_target_mode == "Assign to Roster Student" and selected_sid:
                    safe_name = _safe_filename_token(roster[selected_sid]["name"])
                    existing = list(RAW_STUDENTS_DIR.glob(f"{selected_sid}_*"))
                    suffix = f"__{len(existing) + 1}" if existing else ""
                    target_name = f"{selected_sid}_{safe_name}{suffix}{ext}"
                else:
                    target_name = Path(uf.name).name
                target_path = RAW_STUDENTS_DIR / target_name
                with open(target_path, "wb") as fh:
                    fh.write(uf.getvalue())
                saved_names.append(target_name)
            st.success(f"Saved {len(saved_names)} photo(s): {', '.join(saved_names)}")

        if selected_sid and st.button("📸 Capture Enrollment Photo via V4L2 Camera"):
            try:
                cap = open_v4l2_camera(camera_index=cfg["camera_index"])
                try:
                    frame = None
                    for _ in range(6):
                        ok, f = cap.read()
                        if ok and f is not None:
                            frame = f
                finally:
                    cap.release()
                if frame is None:
                    st.error("Failed to capture frame from V4L2 camera.")
                else:
                    RAW_STUDENTS_DIR.mkdir(parents=True, exist_ok=True)
                    safe_name = _safe_filename_token(roster[selected_sid]["name"])
                    existing = list(RAW_STUDENTS_DIR.glob(f"{selected_sid}_*"))
                    suffix = f"__{len(existing) + 1}" if existing else ""
                    target_name = f"{selected_sid}_{safe_name}{suffix}.jpg"
                    cv2.imwrite(str(RAW_STUDENTS_DIR / target_name), frame)
                    st.success(f"Captured and saved {target_name}")
            except RuntimeError as exc:
                st.error(str(exc))

        raw_files = sorted(
            p for p in RAW_STUDENTS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ) if RAW_STUDENTS_DIR.exists() else []
        st.caption(f"Currently stored in `data/raw_students/`: **{len(raw_files)}** image(s)")

        delete_notice = st.session_state.pop("delete_image_notice", None)
        if delete_notice:
            st.success(delete_notice)

        if raw_files:
            preview_file = st.selectbox(
                "Preview CLAHE Preprocessing on Enrolled Image",
                options=raw_files,
                format_func=lambda p: p.name,
                key="enrollment_preview_file",
            )
            if preview_file:
                orig_bgr = cv2.imread(str(preview_file), cv2.IMREAD_COLOR)
                if orig_bgr is not None:
                    enc = FaceEncoder(clip_limit=cfg["clahe_clip"], detection_model=cfg["detection_model"])
                    clahe_bgr, _ = enc.preprocess_image(orig_bgr, apply_clahe=True)
                    p1, p2 = st.columns(2)
                    p1.image(
                        cv2.cvtColor(enc.resize_if_needed(orig_bgr), cv2.COLOR_BGR2RGB),
                        caption="Original Image",
                        use_container_width=True,
                    )
                    p2.image(
                        cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB),
                        caption=f"CIE-LAB CLAHE (clip={cfg['clahe_clip']})",
                        use_container_width=True,
                    )

                # Delete only the currently selected image and immediately sync encodings.pkl.
                if st.button(
                    "🗑️ Delete Selected Image",
                    type="primary",
                    key="delete_selected_raw_image_btn",
                    use_container_width=True,
                ):
                    deleted_name = preview_file.name
                    if preview_file.exists():
                        preview_file.unlink()
                    with st.spinner(f"Rebuilding embeddings after deleting {deleted_name}..."):
                        _rebuild_embeddings(recognizer, cfg, auto_register_missing=False)
                    st.session_state.pop("enrollment_preview_file", None)
                    st.session_state["delete_image_notice"] = (
                        f"Deleted {deleted_name} and rebuilt embeddings"
                    )
                    st.rerun()

        st.divider()
        auto_reg = st.checkbox(
            "Auto-register student IDs parsed from filenames if missing in students.json",
            value=False,
        )
        if st.button("⚙ Build / Rebuild 128-d Embeddings (`encodings.pkl`)", type="primary"):
            with st.spinner("Applying CLAHE and extracting 128-d ResNet embeddings..."):
                report = _rebuild_embeddings(recognizer, cfg, auto_register_missing=auto_reg)
            st.success(
                f"Encoded {report.encoded_count}/{report.total_images} image(s) "
                f"across {len(report.encoded_student_ids)} student(s) into `data/encodings.pkl`."
            )
            if report.failed_files:
                st.warning("Some files could not be encoded:")
                st.dataframe(pd.DataFrame(report.failed_files), use_container_width=True, hide_index=True)


def render_evaluation_tab(cfg: dict) -> None:
    st.header("Biometric Evaluation (Confusion Matrix, Accuracy, FAR, FRR & EER)")
    roster = load_students_roster(STUDENTS_JSON_PATH)
    db = load_encodings_database(ENCODINGS_PKL_PATH)
    enrolled_ids = {str(r["student_id"]) for r in db.get("records", [])}

    with st.expander("Upload Test Dataset Images (`data/test_dataset/`)", expanded=False):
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
        if test_uploads and st.button("Save to Test Dataset"):
            TEST_DATASET_DIR.mkdir(parents=True, exist_ok=True)
            saved = []
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            for idx, uf in enumerate(test_uploads, start=1):
                ext = Path(uf.name).suffix.lower() or ".jpg"
                if eval_label_type == "Genuine Student" and eval_sid:
                    fname = f"{eval_sid}_test_{ts}_{idx}{ext}"
                else:
                    fname = f"impostor_test_{ts}_{idx}{ext}"
                with open(TEST_DATASET_DIR / fname, "wb") as fh:
                    fh.write(uf.getvalue())
                saved.append(fname)
            st.success(f"Saved {len(saved)} test image(s) to `data/test_dataset/`.")

    discovered = discover_test_samples(TEST_DATASET_DIR, enrolled_ids)
    g_cnt = sum(1 for s in discovered if s.is_genuine)
    i_cnt = sum(1 for s in discovered if not s.is_genuine)
    st.caption(
        f"Discovered in `data/test_dataset/`: **{len(discovered)}** image(s) "
        f"(Genuine: **{g_cnt}**, Impostor: **{i_cnt}**)"
    )

    if st.button("📊 Run Biometric Evaluation", type="primary"):
        evaluator = BiometricEvaluator(
            encodings_pkl_path=ENCODINGS_PKL_PATH,
            test_dataset_dir=TEST_DATASET_DIR,
            evaluation_dir=EVALUATION_DIR,
            detection_model=cfg["detection_model"],
            clahe_clip_limit=cfg["clahe_clip"],
        )
        try:
            with st.spinner("Evaluating probe embeddings and computing FAR/FRR/EER..."):
                report = evaluator.evaluate(threshold=cfg["distance_threshold"])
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
        if Path(report.far_frr_curve_path).exists():
            plot_c1.image(report.far_frr_curve_path, caption="FAR / FRR Curve & EER", use_container_width=True)
        if Path(report.confusion_matrix_path).exists():
            plot_c2.image(report.confusion_matrix_path, caption="Confusion Matrices", use_container_width=True)

        if report.sample_results:
            st.subheader("Per-Sample Evaluation Results")
            st.dataframe(pd.DataFrame(report.sample_results), use_container_width=True, hide_index=True)

        if report.failed_face_detections:
            st.warning("Probe images with no detected face:")
            st.dataframe(pd.DataFrame(report.failed_face_detections), use_container_width=True, hide_index=True)


def render_logs_tab(recognizer: AttendanceRecognizer) -> None:
    st.header("Daily Attendance CSV Logs (`outputs/attendance_logs/`)")
    ATTENDANCE_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_files = sorted(ATTENDANCE_LOGS_DIR.glob("attendance_*.csv"), reverse=True)
    if not log_files:
        st.info("No daily attendance logs have been generated yet.")
        return

    selected_log = st.selectbox(
        "Select Daily Log File",
        options=log_files,
        format_func=lambda p: p.name,
    )
    if selected_log:
        df_log = AttendanceRecognizer.normalize_attendance_dataframe(
            pd.read_csv(selected_log, dtype={"student_id": str})
        )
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
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            f"Download {selected_log.name}",
            data=df_log.to_csv(index=False).encode("utf-8"),
            file_name=selected_log.name,
            mime="text/csv",
        )

        # Extract YYYY-MM-DD from filename to allow instructor overrides/grading on historical logs too.
        log_date_str = selected_log.stem.replace("attendance_", "")
        st.divider()
        _render_roster_grading_controls(
            recognizer=recognizer,
            target_date=log_date_str,
            df_att=df_log,
            key_prefix="logs_tab",
        )


def main() -> None:
    _init_session_state()
    cfg = render_sidebar()

    recognizer = AttendanceRecognizer(
        distance_threshold=cfg["distance_threshold"],
        detection_model=cfg["detection_model"],
        clahe_clip_limit=cfg["clahe_clip"],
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
        render_live_attendance_tab(recognizer, cfg)
    with tab_enroll:
        render_enrollment_tab(recognizer, cfg)
    with tab_eval:
        render_evaluation_tab(cfg)
    with tab_logs:
        render_logs_tab(recognizer)


if __name__ == "__main__":
    main()
