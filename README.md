# 🏙️ Urban Asset Detection — eGov DIGIT Hackathon

AI-powered system that detects urban assets (buildings, vegetation, water bodies,
roads, drains, vehicles) in aerial/satellite imagery using:

- **YOLOv8-nano** — object detection (vehicles, etc.) — auto-downloads on first run (~6 MB)
- **OpenCV HSV colour segmentation** — vegetation, water, roads, drains, buildings
- **FastAPI** backend + single-page HTML frontend (no React build step needed)

---

## ⚙️ Requirements

- Python 3.10 or newer (tested on 3.13)
- VS Code (optional but recommended)
- Internet connection on first run (downloads YOLOv8-nano weights)

---

## 🚀 Setup & Run

### 1. Install dependencies

Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
```

> **Tip — VS Code**: Open the folder, press `` Ctrl+` `` to open the terminal.

### 2. Start the server

```bash
uvicorn app:app --reload --port 8000
```

You should see:
```
INFO  Application startup complete.
INFO  Uvicorn running on http://127.0.0.1:8000
```

### 3. Open the UI

Visit **http://localhost:8000** in your browser.

---

## 🖼️ How to Use

1. Drag & drop an aerial/satellite image (JPEG or PNG) onto the upload zone.
2. Adjust the **GSD slider** (Ground Sampling Distance):
   - `0.1 – 0.3 m/px` → drone imagery
   - `0.5 m/px` → high-resolution aerial (default)
   - `10 m/px` → Sentinel-2 satellite data
3. Click **Detect Urban Assets**.
4. View annotated image with labelled bounding boxes + confidence scores.
5. See the **Detection Summary** panel for counts and estimated areas.
6. Click **Download Result** to export a CSV with all detections.

---

## 🗂️ Project Structure

```
urban-asset-detection/
├── app.py          ← FastAPI server
├── detector.py     ← Detection engine (YOLO + colour segmentation)
├── requirements.txt
├── static/
│   └── index.html  ← Frontend UI (drag-drop, canvas overlay, summary)
└── README.md
```

---

## 🏗️ Architecture

```
[User Browser]
     │  upload image
     ▼
[FastAPI /detect endpoint]
     │
     ├─► Resize image (max 1024px for CPU speed)
     │
     ├─► HSV Colour Segmentation (OpenCV)
     │     Vegetation (green), Water (blue),
     │     Roads (grey), Buildings (edge+morph)
     │     Drains (dark linear features)
     │
     ├─► YOLOv8-nano inference
     │     Vehicles, parking, boats → mapped to urban labels
     │
     ├─► NMS (per-label deduplication)
     │
     ├─► Area estimation (pixel area × GSD²)
     │
     └─► Return: base64 annotated JPEG + JSON detections
```

---

## 🎯 Detected Asset Categories

| Category | Method | Priority |
|---|---|---|
| Buildings / Properties | Edge detection + morphology | ✅ Must Have |
| Trees & Vegetation | HSV green segmentation | ✅ Must Have |
| Parks & Open Spaces | Large green blob analysis | ✅ Must Have |
| Water Bodies | HSV blue segmentation | ✅ Must Have |
| Roads & Footpaths | HSV grey segmentation | ✅ Must Have |
| Drains & Channels | Dark linear feature detection | ✅ Must Have |
| Vehicles & Parking | YOLOv8 (COCO pretrained) | ✅ Good to Have |

---

## 📡 API Endpoints

| Method | URL | Description |
|---|---|---|
| `GET` | `/` | Serve the UI |
| `POST` | `/detect?gsd_m=0.5` | Upload image, get detections |
| `GET` | `/health` | Health check |

### POST /detect — Response format

```json
{
  "annotated_image": "<base64 JPEG>",
  "image_size": { "width": 800, "height": 600 },
  "detections": [
    {
      "label": "Vegetation",
      "confidence": 0.78,
      "bbox": [10, 20, 150, 200],
      "area_px": 18600,
      "area_m2": 4650.0,
      "method": "segmentation"
    }
  ],
  "summary": {
    "Vegetation": { "count": 3, "total_area_m2": 12400.0 }
  }
}
```

---

## 🧪 Test Images

You can download free aerial imagery from:
- **OpenAerialMap**: https://openaerialmap.org
- **Bhuvan (ISRO)**: https://bhuvan.nrsc.gov.in
- **Google Earth** → Save image as PNG/JPEG
- Any urban area screenshot from Google Maps (satellite view)

---

## 💡 Tips for Demo Day

- Use a colourful urban image with mixed assets (green areas + roads + water)
- GSD = 0.5 works well for Google Earth screenshots
- The system handles images up to 50 MB; very large images are auto-resized to 1024px
- Edge cases: low-contrast images may have fewer detections — explain the GSD parameter

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 model loading & inference |
| `opencv-python` | Image processing, colour segmentation |
| `fastapi` + `uvicorn` | Web server |
| `pillow` | Image utilities |
| `numpy` | Array operations |
