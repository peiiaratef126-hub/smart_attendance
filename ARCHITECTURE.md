# Cloud Demo Architecture (`cloud-demo` Branch)

This document describes the architecture of the Streamlit Community Cloud demo branch, built strictly from the code in `cloud-demo`.

## 1. Component Overview

- **[app.py](app.py)** — Streamlit entrypoint managing per-visitor `st.session_state` RAM storage (`roster`, `enrollment_photos`, `encoding_records`, `attendance_logs`, `test_probes`, `last_eval_report`), remote-processing privacy banner, WebRTC streaming UI, `st.camera_input` snapshot fallback, enrollment, evaluation, and CSV/JSON downloads.
- **[src/webrtc_processor.py](src/webrtc_processor.py)** — Implements `build_rtc_configuration` (reads optional TURN credentials from `st.secrets` with public Google STUN fallback) and `AttendanceVideoProcessor(VideoProcessorBase)` (runs CLAHE, 128-d matching, and `BlinkLivenessDetector` per visitor on the `aiortc` worker thread with thread-safe telemetry draining).
- **[src/face_backend.py](src/face_backend.py)** — Prebuilt-wheel `dlib` (`dlib-bin`) + `face_recognition_models` wrapper implementing `face_locations`, `face_landmarks`, `face_encodings`, and `face_distance` behind a module-level `_DLIB_LOCK` so concurrent visitor threads share singleton dlib models safely.
- **[src/encoder.py](src/encoder.py)** — Implements `FaceEncoder` (image resizing, CIE-LAB CLAHE equalization, primary face selection, 128-d ResNet embedding extraction) and `encode_memory_photos` using `cv2.imdecode` over raw bytes in memory.
- **[src/liveness.py](src/liveness.py)** — Multi-face Eye Aspect Ratio (EAR) state machine (`BlinkLivenessDetector`, `LivenessState`) enforcing `WAITING_FOR_OPEN -> EYES_OPEN -> BLINK_CLOSING -> VERIFIED`.
- **[src/recognizer.py](src/recognizer.py)** — Implements `AttendanceRecognizer` for in-memory embedding classification and pure DataFrame attendance updates (`sync_daily_attendance_df`, `mark_present_in_df`, `set_student_status_in_df`, `update_student_points_in_df`) with zero disk I/O.
- **[src/evaluator.py](src/evaluator.py)** — Implements `BiometricEvaluator.evaluate_memory_probes` to evaluate in-memory test probes, render FAR/FRR/EER and Confusion Matrix PNG bytes via `io.BytesIO`, and produce downloadable CSV/JSON strings.

```mermaid
flowchart TB
    subgraph Browser["Visitor Browser"]
        CAM["WebRTC Webcam or st.camera_input"]
        UP["Uploaded Enrollment and Probe Images"]
    end

    subgraph CloudServer["Streamlit Cloud Container (Per-Visitor Isolation)"]
        UI["app.py (st.session_state RAM Store)"]
        SECRETS["st.secrets (Optional TURN Config)"]
        WEBRTC["AttendanceVideoProcessor (src/webrtc_processor.py)"]
        ENC["FaceEncoder (src/encoder.py)"]
        REC["AttendanceRecognizer (src/recognizer.py)"]
        LIV["BlinkLivenessDetector (src/liveness.py)"]
        EVAL["BiometricEvaluator (src/evaluator.py)"]
        DLIB["Thread-Safe dlib Backend (src/face_backend.py)"]
    end

    SECRETS --> WEBRTC
    CAM -->|"WebRTC Video Frames"| WEBRTC
    CAM -->|"Snapshot Fallback"| UI
    UP --> UI

    UI -->|"Config and Enrolled Vectors"| WEBRTC
    WEBRTC -->|"Telemetry and Verified Marks"| UI

    UI --> ENC
    UI --> REC
    UI --> EVAL

    WEBRTC --> REC
    WEBRTC --> LIV
    REC --> ENC
    ENC --> DLIB
    LIV --> DLIB
    REC --> DLIB
    EVAL --> DLIB
    EVAL --> ENC
```

## 2. Thread-Safety & Memory Isolation

1. **Per-visitor state isolation:** All user data resides exclusively inside each visitor's `st.session_state` and each WebRTC connection's dedicated `AttendanceVideoProcessor` instance created by `video_processor_factory`. No module-level visitor state or disk files are shared across visitors.
2. **Worker-thread isolation:** `AttendanceVideoProcessor.recv()` executes in `aiortc`'s media thread and never touches `st.session_state` or Streamlit UI widgets. Configuration updates and drained telemetry (`present_marks`, `events`, `ear_samples`, `status`) cross threads via `_config_lock` and `_output_lock`.
3. **Singleton dlib serialization:** `src/face_backend.py` lazily caches `dlib` detector, 68-point shape predictor, and ResNet-34 metric models and guards inference calls with `_DLIB_LOCK` to prevent concurrent thread corruption while keeping RAM footprint bounded.
4. **Zero disk persistence:** All uploads, decoded frames, 128-d embeddings, daily attendance tables, and evaluation PNG/CSV/JSON artifacts remain strictly in RAM and are cleared when the visitor session ends.
