# Pattern Recognition Student Attendance System

**🚀 [Live Demo](https://smartattendance-irknrlkwjyr2wgwxfkhlx4.streamlit.app)**

> The demo runs the `cloud-demo` branch and processes camera images on a remote server.

A **100% local, privacy-preserving biometric student attendance system** built with Python, OpenCV (Linux **V4L2** camera backend), `dlib` / `face_recognition`, `scikit-learn`, and **Streamlit**, configured for **Visual Studio Code** on **Fedora Linux**.

> **Privacy & Local-Only Guarantee:** All student photos, 128-d facial embeddings, V4L2 camera frames, daily CSV attendance logs, and evaluation plots remain strictly on `localhost`. Zero network requests, cloud APIs, or remote uploads are performed by the application.

---

## 1. Pattern Recognition Pipeline Architecture

```text
Input Image / Fedora V4L2 Frame (/dev/video0)
   │
   ▼
[1] Illumination Normalization (src/encoder.py)
   │  • Convert BGR → CIE LAB color space
   │  • Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) strictly
   │    on the Luminance (L) channel so shadows/backlighting normalize without
   │    distorting skin-tone chrominance (A, B channels)
   ▼
[2] Face Detection & 68-Point Landmark Alignment
   │  • HOG + Linear SVM sliding-window detector (default CPU real-time mode)
   │    or CNN detector
   │  • 68-point facial landmark localization (eye contours, nose, mouth, jaw)
   ▼
[3] 128-d Deep Metric Feature Extraction (src/encoder.py)
   │  • ResNet-34 metric embedding maps aligned face crop → R^128 vector
   │  • Stored locally in data/encodings.pkl alongside student metadata
   ▼
[4] Anti-Spoofing Liveness State Machine (src/liveness.py)
   │  • Eye Aspect Ratio: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
   │  • Multi-face FSM: WAITING_FOR_OPEN → EYES_OPEN → BLINK_CLOSING → VERIFIED
   │  • Rejects static printed photos and permanently closed-eye spoofs
   ▼
[5] Decision Engine & Attendance Logging (src/recognizer.py)
   │  • Euclidean distance d = ||e_probe - e_ref||_2 compared against threshold τ
   │  • Classifies detections & roster into:
   │      - PRESENT         (d ≤ τ and liveness verified)
   │      - ABSENT          (registered student not yet verified for today)
   │      - NOT REGISTERED  (d > τ or unknown identity)
   │  • Persists daily roster log to outputs/attendance_logs/attendance_YYYY-MM-DD.csv
   ▼
[6] Biometric Evaluation Suite (src/evaluator.py)
      • Sweeps threshold τ ∈ [0.10, 1.00] on genuine + impostor test probes
      • Computes Confusion Matrix, Accuracy, Precision, Recall, F1, FAR, FRR, and EER
      • Exports PNG plots & CSV/JSON reports to outputs/evaluation/
```

---

## 2. Directory Structure

```text
smart_attendance/
├── .vscode/
│   ├── launch.json          # Pre-configured VS Code Run/Debug profiles (GUI & CLI)
│   └── settings.json        # Points Python interpreter to ./venv/bin/python
├── data/
│   ├── raw_students/        # Student enrollment photos (<student_id>_<student_name>.jpg)
│   ├── test_dataset/        # Evaluation images (genuine + impostor faces)
│   ├── students.json        # Course roster: {"101": {"name": "Ahmed Ali", "course": "Pattern Recognition"}}
│   └── encodings.pkl        # Generated 128-d face embeddings database
├── outputs/
│   ├── attendance_logs/     # Daily CSV logs (attendance_YYYY-MM-DD.csv)
│   └── evaluation/          # FAR/FRR/EER plots, confusion matrix PNGs, and metrics JSON/CSV
├── src/
│   ├── __init__.py
│   ├── encoder.py           # CLAHE preprocessing & 128-d embedding extractor
│   ├── liveness.py          # State-machine EAR blink detector (anti-spoofing)
│   ├── recognizer.py        # V4L2 capture, matching engine & CSV attendance logger
│   └── evaluator.py         # Confusion Matrix, Accuracy, FAR, FRR & EER evaluator
├── app.py                   # Streamlit GUI (Live V4L2 Camera, Uploader, Roster, Evaluation)
├── main.py                  # CLI entrypoint (argparse)
├── requirements.txt         # Pinned compatible dependencies (numpy<2.0.0)
└── README.md
```

---

## 3. Environment Setup (Fedora Linux)

This project ships with a pre-configured Python 3.12 virtual environment in `./venv/` and pinned dependencies compatible with `numpy<2.0.0` and `dlib`.

If you ever need to recreate the virtual environment manually on Fedora:

```bash
cd smart_attendance
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install -r requirements.txt
```

Verify Fedora V4L2 camera device visibility:

```bash
ls -l /dev/video*
```

---

## 4. Usage in VS Code

1. Open the `smart_attendance/` folder in **VS Code**.
2. `.vscode/settings.json` automatically selects `./venv/bin/python`.
3. Open **Run and Debug** (`Ctrl+Shift+D`) and pick one of the pre-configured profiles in `.vscode/launch.json`:
   - **Launch GUI (Streamlit Attendance App)** — opens the local Streamlit web UI at `http://localhost:8501`
   - **CLI: Encode Registered Students** — runs `python main.py --encode`
   - **CLI: Live Camera Attendance (V4L2)** — runs `python main.py --recognize --camera-index 0`
   - **CLI: Evaluate Biometric Metrics (FAR/FRR/EER)** — runs `python main.py --evaluate`

---

## 5. Terminal / CLI Usage

Activate the local virtual environment:

```bash
source venv/bin/activate
```

### Launch Streamlit GUI (strictly localhost)
```bash
streamlit run app.py --server.address localhost --browser.gatherUsageStats false
```

### Register a Student & Build 128-d Embeddings
Place student images in `data/raw_students/` named `<student_id>_<student_name>.jpg` (e.g., `101_Ahmed_Ali.jpg`), or upload them via the Streamlit GUI:

```bash
python main.py --add-student 101 "Ahmed Ali" --course "Pattern Recognition"
python main.py --encode
```

### Run Live V4L2 Webcam Attendance
```bash
python main.py --recognize --camera-index 0 --threshold 0.50
```
Press `q` or `Esc` in the OpenCV window to quit cleanly.

### Check Single Image & Roster Status
```bash
python main.py --verify-image path/to/probe.jpg
python main.py --status
```

### Run Biometric Evaluation (FAR / FRR / EER & Confusion Matrix)
Place evaluation images in `data/test_dataset/`:
- **Genuine probes:** `<student_id>_<label>.jpg` (or inside `data/test_dataset/genuine/`)
- **Impostor probes:** `impostor_<label>.jpg` / `unknown_<label>.jpg` (or inside `data/test_dataset/impostor/`)

```bash
python main.py --evaluate --threshold 0.50
```

Generated outputs appear in `outputs/evaluation/`:
- `far_frr_eer_curve.png`
- `confusion_matrix.png`
- `evaluation_details.csv`
- `metrics_summary.json`
