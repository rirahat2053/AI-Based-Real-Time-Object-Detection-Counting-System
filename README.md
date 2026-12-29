<div align="center">

# 🎯 AI-Based Real-Time Object Detection & Counting System

**Detect, track and count people, vehicles and everyday objects — live from a webcam or from an uploaded video.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-111F68?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-14%20passing-2ea44f?style=for-the-badge)

</div>

<!-- Add a screenshot or GIF of the dashboard here after your first run:
![Demo](assets/demo.gif)
-->

## ✨ Features

| Feature | Description |
|---|---|
| 📹 **Two input modes** | Live webcam / camera **or** upload a short MP4 video |
| 🧠 **YOLO detection** | Person, car, bus, truck, motorcycle, bicycle, dog, cat, chair, bottle (+ more) |
| 🆔 **Unique-ID tracking** | ByteTrack gives every object a persistent ID, so nothing is counted twice |
| ↕️ **Line-crossing counter** | Counts how many objects go **IN** and **OUT** across a configurable line |
| 📊 **Live dashboard** | Bounding boxes, total count, class-wise table and chart in real time |
| 📄 **CSV export** | Summary report + a timestamped log of every crossing event |
| 🖥️ **CLI mode** | Process videos from the terminal and save the annotated output video |

## 🏗️ How it works

```mermaid
flowchart LR
    A[Webcam / MP4] --> B[OpenCV frame reader]
    B --> C[YOLO detector]
    C --> D[ByteTrack<br/>unique IDs]
    D --> E[Object counter<br/>unique + IN/OUT]
    E --> F[Annotated frame]
    E --> G[Dashboard stats]
    E --> H[CSV reports]
```

1. **Detection** – each frame goes through a YOLO model (default `yolo11n.pt`).
2. **Tracking** – ByteTrack links detections across frames and assigns a stable `track_id`.
3. **Unique counting** – an object is counted the first time its ID appears; its first class label is kept, so a flickering label (car ↔ truck) can't create a second object.
4. **Line crossing** – the tracker remembers which side of the line each object's center is on. When it switches sides, the crossing is recorded as **IN** (moving down / right) or **OUT** (moving up / left). Each object is counted at most once per direction, so jitter on the line doesn't inflate the numbers.

## 🚀 Getting started

```bash
git clone https://github.com/rirahat2053/AI-Based-Real-Time-Object-Detection-Counting-System.git
cd AI-Based-Real-Time-Object-Detection-Counting-System
python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

The YOLO weights download automatically on the first run.

### One-click (Windows)

Double-click **`run_project.bat`** — it creates a virtual environment, installs everything, runs the tests and opens the dashboard.

### Dashboard

```bash
streamlit run app.py
```

Then pick **Live webcam** or **Upload video**, choose the objects and the counting line in the sidebar, and press **▶️ Start**. When it finishes (or you press Stop), download the CSV reports.

### Command line

```bash
# Webcam with a live window (press q to quit)
python count_video.py --source 0 --show

# Video file -> annotated video + CSV reports
python count_video.py --source traffic.mp4 --output output.mp4

# Only vehicles, vertical counting line at 40% of the width
python count_video.py --source road.mp4 --classes car bus truck motorcycle --orientation vertical --line-pos 0.4
```

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Webcam index or video path |
| `--model` | `yolo11n.pt` | Any Ultralytics YOLO weights |
| `--conf` | `0.35` | Confidence threshold |
| `--classes` | 10 default classes | Class names to detect |
| `--line-pos` | `0.5` | Line position (0–1) |
| `--orientation` | `horizontal` | `horizontal` or `vertical` |
| `--swap` | off | Swap the IN / OUT direction |
| `--output` | – | Save annotated video |
| `--report-dir` | `reports` | Folder for CSV reports |

## 📄 Reports

**`summary_*.csv`**

| class | unique_objects | in | out |
|---|---|---|---|
| person | 12 | 7 | 4 |
| car | 5 | 3 | 2 |
| TOTAL | 17 | 10 | 6 |

**`events_*.csv`** — one row per crossing: `frame, time_sec, track_id, class_name, direction`

*(numbers above are an example of the format)*

## 📁 Project structure

```
├── app.py                 # Streamlit dashboard
├── count_video.py         # Command-line interface
├── counter/
│   ├── detector.py        # YOLO + ByteTrack wrapper
│   ├── line_counter.py    # Unique & IN/OUT counting logic (pure Python)
│   ├── drawing.py         # Boxes, labels, counting line, stats panel
│   ├── pipeline.py        # Frame processing glue
│   ├── report.py          # CSV export
│   ├── config.py          # Defaults
│   └── types.py           # Detection data class
├── tests/test_counter.py  # Unit + end-to-end tests
└── requirements.txt
```

## 🧪 Tests

The counting logic is tested without a camera or a model, using a simulated detector:

```bash
pytest -q
```

## 🔭 Possible improvements

- Draw the counting line by clicking on the frame
- Polygon zones (count objects inside an area)
- Speed estimation for vehicles
- Fine-tune YOLO on Bangladeshi traffic (CNG, rickshaw, leguna)

## 📜 License

Released under the [AGPL-3.0](LICENSE) license, the same license as the Ultralytics YOLO models it uses.

## 👤 Author

**Raisul Islam Rahat** — CSE, American International University-Bangladesh (AIUB)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/raisul-islam-691b202a5/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/rirahat2053)
