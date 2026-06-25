Face Recognition & Person Tracking System

A desktop application that detects people in a live webcam feed, assigns each person a persistent track ID, and identifies enrolled users by face. Anyone not in the database is labelled as **Unknown**.

Built with Python and Tkinter. No server, no cloud — everything runs locally on your machine.



What it does

Point a webcam at a room and the app will:

1. Detect every person in frame (YOLO11n)
2. Keep track of them across frames with stable IDs (ByteTrack)
3. Find their face inside the person box (InsightFace)
4. Compare the face against your enrolled users
5. Read their facial expression and show a mood label (HSEmotion ONNX)
6. Draw one bounding box per person with their name, track ID, confidence, similarity, and mood

The GUI shows live stats (FPS, known/unknown counts) and gives you buttons to enroll users, manage the database, and control the camera.


## Tech stack

| Component | Library / Model |

| Language | Python 3.11+ |
| GUI | Tkinter |
| Person detection | Ultralytics YOLO11n (`yolo11n.pt`) |
| Multi-object tracking | ByteTrack (via Ultralytics) |
| Face detection & embeddings | InsightFace `buffalo_l` |
| Mood / emotion detection | HSEmotion ONNX (`enet_b0_8_best_afew`) |
| Image / video I/O | OpenCV |
| User database | NumPy `.npz` file |
| Display | Pillow (for Tkinter image rendering) |



Requirements

- **Python** 3.11 or newer (3.12 / 3.13 also work)
- A **webcam** connected and not in use by another app
- **Windows, macOS, or Linux** — tested primarily on Windows
- Roughly **2 GB free disk space** for model downloads on first run
- **CPU** is enough; GPU is used automatically if InsightFace finds one, otherwise it falls back to CPU



Installation

 1. Clone or download the project

bash
cd smart_person_tracking_system


2. Create a virtual environment (recommended)

bash
python -m venv venv

 Windows
venv\Scripts\activate

 macOS / Linux
source venv/bin/activate


3. Install dependencies

bash
pip install -r requirements.txt


On first launch the app will download:

 **YOLO11n** weights (~5 MB) — person detector
**InsightFace buffalo_l** pack (~300 MB) — stored under `~/.insightface/models/`

This only happens once.

4. Run the application

bash
python app.py




 Quick start

1. Open the app — models load on startup (may take 10–20 seconds the first time).
2. Click **Add User**, enter a name, and let it collect **30 face samples**. Stay still and face the camera directly.
3. Click **Start Camera** once enrollment is done.
4. Walk into frame — you should see your name on the bounding box after a couple of frames.
5. Click **Stop Camera** when finished.

If the database is empty, everyone will show as `Unknown` until you enroll at least one user.



 User guide

 Enrolling a user (Add User)

- Username must start with a letter and be 2–32 characters (letters, digits, spaces, hyphens, underscores).
- The enrollment window opens your webcam and collects **30 embeddings**, then saves the **averaged, normalised** vector to `users_db.npz`.
- Only **one face** is allowed in frame during enrollment.
- If the user already exists, you'll be asked whether to **update** their face data.

Warnings shown during enrollment:

| Warning | Meaning |

| No face detected | Move into frame and face the camera |
| Multiple faces detected | Only one person should be visible |
| Face too small | Move closer to the webcam |

 Deleting a user

Select a name from the list, confirm, and the entry is removed from `users_db.npz` immediately.

 Listing users

Shows every enrolled username and whether their embedding is stored correctly.

 Camera controls

- **Start Camera** — begins detection and tracking. Can't run while enrollment is active.
- **Stop Camera** — releases the webcam and resets track state.
- **Exit** — stops the camera, cancels any active enrollment, and closes the app.

---

On-screen labels

Each detected person gets a single bounding box (no separate face box):

**Known user:**

```
Haseeb | ID 1 | Conf 0.91 | Sim 0.82
Mood: Happy (87%)
```

**Unknown person:**

```
Unknown | ID 2 | Conf 0.87 | Sim 0.41
Mood: Neutral (62%)
```

- **ID** — ByteTrack track ID (persists while the person stays in frame)
- **Conf** — YOLO detection confidence
- **Sim** — cosine similarity against the best database match
- **Mood** — detected facial expression with confidence percentage

Known users get a blue box. Unknown users get a red box. The mood line uses a colour matched to the expression (green for Happy, red for Angry, etc.).

### Supported moods

| Mood | Typical expression |
|------|-------------------|
| Happy | Smiling, raised cheeks |
| Sad | Downturned mouth, subdued expression |
| Angry | Tensed brows, tight lips |
| Neutral | Relaxed, no strong expression |
| Surprised | Wide eyes, open mouth |
| Fearful | Wide eyes, withdrawn expression |
| Disgust | Wrinkled nose, raised upper lip |
| Contempt | One-sided mouth raise, dismissive look |

Mood is analysed from the face crop inside each person box. If no face is visible or confidence is too low, the mood shows as **Unknown**.

---

The pipeline runs on every camera frame:


```
Webcam frame
    → YOLO11n (person class only)
    → ByteTrack (assign track IDs)
    → Crop person region
    → InsightFace (detect face + 512-d embedding)
    → Cosine similarity vs. users_db.npz
    → Confirmation logic per track ID
    → HSEmotion ONNX (mood from face crop)
    → Smoothed mood per track ID
    → Draw annotated frame
```

### Why identities don't flicker

Two problems this app is designed around:

**Showing "Unknown" for several seconds before a name appears**

Fixed with **fast confirmation**: a name is only assigned after it matches `REQUIRED_CONFIRMATIONS` times in a row (default: 2). Until then the person stays as Unknown but the similarity score is still visible.

**One enrolled user being mistaken for another**

Fixed with **stricter matching**:

- Cosine similarity must exceed `COSINE_SIMILARITY_THRESHOLD` (default: 0.60)
- The best match must beat the second-best by at least `SIMILARITY_MARGIN` (default: 0.08)
- Once confirmed, the identity is **locked** to that track ID until the person leaves frame

### Why moods don't flicker

Mood predictions are averaged over the last `EMOTION_SMOOTHING_FRAMES` frames (default: 6) per track ID. The label only updates when the smoothed confidence exceeds `EMOTION_MIN_CONFIDENCE` (default: 0.35). This stops the mood jumping between Happy and Neutral every frame.

---

All tunable values live in `config.py`:

| Setting | Default | Description |

| `COSINE_SIMILARITY_THRESHOLD` | `0.60` | Minimum similarity to accept a match |
| `REQUIRED_CONFIRMATIONS` | `2` | Consecutive matches before confirming identity |
| `SIMILARITY_MARGIN` | `0.08` | Gap required between 1st and 2nd best match |
| `ENROLLMENT_SAMPLES` | `30` | Face samples collected per user |
| `MIN_FACE_SIZE` | `80` | Min face width/height in pixels during enrollment |
| `CAMERA_INDEX` | `0` | Webcam device index (try `1` or `2` if wrong camera opens) |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `1280` / `720` | Capture resolution |
| `FPS_SMOOTHING_ALPHA` | `0.15` | FPS display smoothing factor |
| `EMOTION_MIN_CONFIDENCE` | `0.35` | Minimum confidence to show a mood |
| `EMOTION_SMOOTHING_FRAMES` | `6` | Frames averaged for mood smoothing |
| `EMOTION_MODEL_NAME` | `enet_b0_8_best_afew` | HSEmotion ONNX model file name |

After changing `config.py`, restart the app.



Project structure


smart_person_tracking_system/
│
├── app.py                 # Entry point — wires models, camera thread, GUI
├── gui.py                 # Tkinter dashboard UI
├── config.py              # Paths, thresholds, theme colours
│
├── tracking.py            # YOLO11n + ByteTrack person tracker
├── face_recognition.py    # InsightFace wrapper, embedding matching
├── identity_manager.py    # Per-track confirmation and identity locking
├── emotion_detection.py   # HSEmotion ONNX mood detection + smoothing
├── camera_pipeline.py     # Full frame processing and annotation
│
├── face_database.py       # Load / save / validate users_db.npz
├── face_enrollment.py     # Webcam enrollment workflow
│
├── requirements.txt
├── users_db.npz           # Created after first enrollment (not in repo)
│
└── models/
    ├── yolo11n.pt         # Auto-downloaded on first run
    └── enet_b0_8_best_afew.onnx   # Emotion model, auto-downloaded


Module responsibilities

- **`app.py`** — Creates all components, runs the camera loop in a background thread, pushes frames and stats to the GUI.
- **`gui.py`** — Sidebar controls, stat cards, live monitor, enrollment/delete/list dialogs.
- **`tracking.py`** — Runs `model.track()` with `bytetrack.yaml`, filters to the person class, returns bounding boxes and track IDs.
- **`face_recognition.py`** — Loads InsightFace, extracts embeddings from person crops, runs cosine matching with margin check.
- **`identity_manager.py`** — Tracks pending/confirmed identity per ByteTrack ID.
- **`face_database.py`** — CRUD for the `.npz` store; validates usernames; handles corrupted files gracefully.
- **`camera_pipeline.py`** — Ties tracking, recognition, mood detection, and drawing together; computes smoothed FPS.
- **`emotion_detection.py`** — Loads HSEmotion ONNX, predicts 8 emotions, smooths results per track.



## Database format

Users are stored in `users_db.npz` at the project root:


names       → array of username strings
embeddings  → float32 matrix, one 512-d row per user


The file is created automatically on first enrollment. Deleting `users_db.npz` resets all enrolled users — the app handles a missing file without crashing.



Error handling

The app catches common failures and shows a dialog instead of crashing:

| Situation | Behaviour |

| Missing `users_db.npz` | Starts with empty database, shows a notice |
| Camera unavailable | Error dialog on Start Camera |
| InsightFace load failure | Startup error, app won't open |
| YOLO load failure | Startup error, app won't open |
| Empty database | Warning on startup; all persons labelled Unknown |
| Invalid username | Rejected during Add User |
| Enrollment cancelled | Closes enrollment window cleanly |
| Multiple / no face during enrollment | Warning text on enrollment preview |
| Corrupted database | Warning on startup with error details |



Performance notes

- Expect **10–25 FPS** on CPU depending on your hardware and webcam resolution.
- Lower `CAMERA_WIDTH` / `CAMERA_HEIGHT` in `config.py` if you need more speed.
- YOLO11n is the nano variant — chosen for speed over accuracy. Swap to `yolo11s.pt` in `config.py` if you need better detection at the cost of FPS.
- Only one app can use the webcam at a time. Close Zoom, Teams, or the Windows Camera app before starting.

Troubleshooting

**`python` is not recognised**

Use `py app.py` on Windows, or make sure Python is on your PATH.

**Wrong camera opens**

Change `CAMERA_INDEX` in `config.py` from `0` to `1` or `2`.

**Everyone shows as Unknown**

- Enroll users first via Add User.
- Check that similarity scores appear on the label — if they're always near 0, the face may not be visible inside the person box.
- Try lowering `COSINE_SIMILARITY_THRESHOLD` slightly (e.g. `0.55`).

**Identity swaps between two enrolled users**

Raise `COSINE_SIMILARITY_THRESHOLD` or `SIMILARITY_MARGIN`, or re-enroll users with better lighting.

**Models fail to download**

Check your internet connection. YOLO downloads to the project directory; InsightFace downloads to `~/.insightface/`.

**`onnxruntime` / InsightFace errors**

bash
pip install --upgrade onnxruntime insightface

Author

Haseeb
