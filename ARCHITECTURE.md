# System Architecture

This document describes the architecture of the **Pattern Recognition Student Attendance System**, derived directly from the codebase in `smart_attendance/`.

## 1. Component Overview

The application is strictly local (`localhost` / local filesystem / Linux V4L2 camera devices) and exposes two entrypoints over a shared `src/` core package:

- **[app.py](app.py)** — Interactive **Streamlit** GUI organized into four tabs (`Live Attendance`, `Enrollment & Dataset`, `Biometric Evaluation`, and `Attendance Logs`) plus a sidebar for camera, CLAHE, threshold, blink FSM, and attendance date configuration.
- **[main.py](main.py)** — Command-line interface (`argparse`) providing `--encode`, `--recognize`, `--verify-image`, `--evaluate`, `--status`, and `--add-student`.
- **[src/__init__.py](src/__init__.py)** — Defines canonical project paths (`DATA_DIR`, `RAW_STUDENTS_DIR`, `TEST_DATASET_DIR`, `STUDENTS_JSON_PATH`, `ENCODINGS_PKL_PATH`, `OUTPUTS_DIR`, `ATTENDANCE_LOGS_DIR`, `EVALUATION_DIR`), filters `pkg_resources` deprecation warnings from `face_recognition_models`, and configures a writable `MPLCONFIGDIR` fallback.
- **[src/encoder.py](src/encoder.py)** — Implements `FaceEncoder` (image downscaling, CIE-LAB CLAHE luminance equalization, HOG/CNN face localization, largest-face selection, and 128-d ResNet embedding extraction) along with atomic roster JSON (`data/students.json`) and pickle database (`data/encodings.pkl`) I/O.
- **[src/liveness.py](src/liveness.py)** — Implements `BlinkLivenessDetector`, a multi-face Eye Aspect Ratio (EAR) finite-state machine that tracks faces by greedy closest-centroid association and enforces an `OPEN -> CLOSING -> OPEN` blink cycle.
- **[src/recognizer.py](src/recognizer.py)** — Implements V4L2 camera discovery/capture (`list_v4l2_devices`, `open_v4l2_camera`) and `AttendanceRecognizer` (frame preprocessing, 128-d Euclidean distance matching, liveness gating, frame annotation, permanent student deletion, and atomic daily CSV attendance logging).
- **[src/evaluator.py](src/evaluator.py)** — Implements `discover_test_samples` and `BiometricEvaluator` to sweep Euclidean distance thresholds `[0.10, 1.00]`, calculate Confusion Matrices, Verification/Identification Accuracy, Precision, Recall, F1, FAR, FRR, and interpolated EER, and export plots and reports.

```mermaid
flowchart TB
    subgraph Entrypoints["Entrypoints"]
        GUI["Streamlit GUI (app.py)"]
        CLI["CLI Runner (main.py)"]
    end

    subgraph Inputs["Local Inputs and Devices"]
        CAM["V4L2 Camera (/dev/video*)"]
        RAW["Enrollment Photos (data/raw_students/)"]
        ROSTER["Course Roster (data/students.json)"]
        TEST["Test Probes (data/test_dataset/)"]
    end

    subgraph Core["Core Package (src/)"]
        CFG["Paths and Config (src/__init__.py)"]
        ENC["FaceEncoder (src/encoder.py)"]
        LIV["BlinkLivenessDetector (src/liveness.py)"]
        REC["AttendanceRecognizer (src/recognizer.py)"]
        EVAL["BiometricEvaluator (src/evaluator.py)"]
    end

    subgraph Outputs["Local Storage and Artifacts"]
        PKL["128-d Embeddings (data/encodings.pkl)"]
        LOGS["Daily CSV Logs (outputs/attendance_logs/)"]
        PLOTS["Plots and Metrics (outputs/evaluation/)"]
    end

    GUI --> ENC
    GUI --> REC
    GUI --> EVAL
    CLI --> ENC
    CLI --> REC
    CLI --> EVAL

    CFG --> ENC
    CFG --> REC
    CFG --> EVAL

    RAW --> ENC
    ROSTER --> ENC
    ENC --> PKL

    CAM --> REC
    PKL --> REC
    ROSTER --> REC
    REC --> ENC
    REC --> LIV
    REC --> LOGS

    PKL --> EVAL
    TEST --> EVAL
    EVAL --> ENC
    EVAL --> PLOTS
```

## 2. Recognition & Anti-Spoofing Pipeline

1. **Preprocessing (`FaceEncoder.preprocess_image`)**
   - Resizes images exceeding `max_image_dim=1600` using `cv2.INTER_AREA`.
   - Converts BGR frames to CIE-LAB, applies CLAHE (`clip_limit=2.0`, `tile_grid_size=(8, 8)`) strictly on the `L` luminance channel, and converts back to BGR and contiguous RGB.
2. **Detection & Embedding (`AttendanceRecognizer.process_frame`)**
   - Optionally downscales frames (`detection_scale=0.5` in live streaming, `1.0` for static image verification) before calling `face_recognition.face_locations` (`hog` or `cnn`).
   - Extracts 128-d feature vectors via `face_recognition.face_encodings(..., model="large")`.
   - Computes Euclidean distance against `known_encodings` via `face_recognition.face_distance` and compares the minimum distance against `distance_threshold` (default `0.50`).
3. **Anti-Spoofing Blink FSM (`BlinkLivenessDetector`)**
   - Extracts 68-point facial landmarks (`face_recognition.face_landmarks(..., model="large")`) and computes the average Eye Aspect Ratio across `left_eye` and `right_eye`.
   - Maintains independent per-face tracks (`_FaceTrack`) using centroid matching (`max_centroid_distance_px=110.0`, `stale_track_timeout_sec=3.0`).
   - Requires `required_blinks` complete blink cycles before marking a track `VERIFIED` (with optional `verification_ttl_sec=15.0` expiry).

```mermaid
stateDiagram-v2
    [*] --> WAITING_FOR_OPEN
    WAITING_FOR_OPEN --> EYES_OPEN: "ear_avg >= ear_open_threshold for min_open_frames"
    EYES_OPEN --> BLINK_CLOSING: "ear_avg < ear_close_threshold"
    BLINK_CLOSING --> EYES_OPEN: "Reopens before min_closed_frames (jitter ignored) or blink_count < required_blinks"
    BLINK_CLOSING --> WAITING_FOR_OPEN: "closed_frames > max_closed_frames (static closed-eye spoof)"
    BLINK_CLOSING --> VERIFIED: "Reopens after min_closed_frames and blink_count >= required_blinks"
    VERIFIED --> EYES_OPEN: "TTL expired and ear_avg >= ear_open_threshold"
    VERIFIED --> WAITING_FOR_OPEN: "TTL expired and ear_avg < ear_open_threshold"
```

## 3. Persistence & Atomic Writes

All mutable local files are written to temporary sibling files and swapped via `os.replace` to prevent partial writes during live operation:

- **Roster (`data/students.json`)**: JSON dictionary mapping `student_id -> {"name", "course"}`.
- **Embeddings (`data/encodings.pkl`)**: Pickle dictionary storing encoding parameters and `records` containing `student_id`, `name`, `course`, `image_path`, `face_location`, and 128-d `np.float64` `encoding`.
- **Attendance Logs (`outputs/attendance_logs/attendance_YYYY-MM-DD.csv`)**: Daily roster CSV with columns `student_id, name, course, status, date, timestamp, distance, liveness_verified, points, notes`. Supports automated recognition check-ins, manual `PRESENT`/`ABSENT` overrides, bonus/minus point updates, and permanent student deletion (`delete_student_permanently`).
- **Evaluation Reports (`outputs/evaluation/`)**: Exports `far_frr_eer_curve.png`, `confusion_matrix.png`, `evaluation_details.csv`, and `metrics_summary.json`.
