# Pattern Recognition Student Attendance System (Cloud Demo)

This `cloud-demo` branch adapts the attendance system for **Streamlit Community Cloud** using browser webcam capture (`streamlit-webrtc`) and strictly **per-visitor in-memory storage**.

> **Remote Processing & Privacy Notice:** When deployed on Streamlit Community Cloud, browser camera frames and uploaded photos are transmitted to the remote server for face detection, EAR blink liveness, and 128-d feature extraction. All student rosters, photos, embeddings, test probes, and attendance tables are stored **only in each visitor's `st.session_state` RAM**—nothing is written to disk, and all data clears when the session ends or reloads. For 100% offline localhost processing (`V4L2` + local CSV/pickle storage), use the `main` branch.

---

## 1. Key Differences from `main`

| Feature | `main` (Local Fedora) | `cloud-demo` (Streamlit Cloud) |
|---|---|---|
| Live Camera | OpenCV `CAP_V4L2` (`/dev/video*`) | Browser webcam via `streamlit-webrtc` + `st.camera_input` fallback |
| Anti-Spoofing | `BlinkLivenessDetector` EAR FSM | Same `BlinkLivenessDetector` EAR FSM inside thread-safe WebRTC processor |
| Storage | Local files (`data/`, `outputs/`) | Strictly per-visitor `st.session_state` RAM (zero disk writes, CSV/JSON/PNG downloads) |
| OpenCV | `opencv-python` | `opencv-python-headless` |
| `dlib` Install | `dlib` + `face_recognition` | `dlib-bin` prebuilt wheels + `face-recognition-models` + `src/face_backend.py` (no CMake compile) |
| NAT Traversal | Localhost only | TURN via `st.secrets` with public Google STUN fallback |

---

## 2. Deployment on Streamlit Community Cloud

1. Push/select branch **`cloud-demo`** and set main file path to **`app.py`**.
2. Keep Python version at **3.12** (recommended default on Streamlit Community Cloud).
3. Dependencies are resolved automatically from:
   - `requirements.txt` (`streamlit-webrtc`, `opencv-python-headless`, `dlib-bin`, `face-recognition-models`, `setuptools<81`, `av`)
   - `packages.txt` (`libgl1`, `libglib2.0-0` — `ffmpeg` is omitted because `av` wheels bundle FFmpeg shared libraries)

---

## 3. Optional TURN Server Configuration (`st.secrets`)

Public STUN (`stun:stun.l.google.com:19302`) is used automatically when no TURN secrets are set, and `st.camera_input` snapshot fallback remains available if WebRTC fails behind strict NAT/firewalls.

To enable a TURN relay on Streamlit Community Cloud, add one of the following to **App Settings -> Secrets** (never commit `.streamlit/secrets.toml`):

### Option A: Static TURN server (`[turn]`)
```toml
[turn]
urls = ["turn:your-turn-host.example.com:3478", "turns:your-turn-host.example.com:5349"]
username = "your-turn-username"
credential = "your-turn-password"
```

### Option B: Cloudflare Realtime TURN (dynamic short-lived credentials)
```toml
CLOUDFLARE_TURN_KEY_ID = "your-cloudflare-turn-key-id"
CLOUDFLARE_TURN_KEY_API_TOKEN = "your-cloudflare-turn-api-token"
```

### Option C: Full `ice_servers` list
```toml
ice_servers = [
  { urls = ["stun:stun.l.google.com:19302"] },
  { urls = ["turn:your-turn-host.example.com:3478"], username = "user", credential = "secret" }
]
```

---

## 4. Demo Usage Flow

1. **Enrollment & Dataset:** Add student IDs/names to your session roster, upload face photos or capture via browser camera (`st.camera_input`), and click **Build / Rebuild 128-d Embeddings (Session RAM)**.
2. **Live Attendance:** Start the browser webcam stream (`streamlit-webrtc`), blink naturally to satisfy the EAR liveness FSM (`WAITING_FOR_OPEN -> EYES_OPEN -> BLINK_CLOSING -> VERIFIED`), or use **Browser Snapshot / Upload Image (Fallback)**.
3. **Biometric Evaluation & Logs:** Upload genuine/impostor probe images to generate in-memory FAR/FRR/EER curves and confusion matrices, and export attendance CSVs or evaluation reports via download buttons.
