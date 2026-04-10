"""
app.py — FastAPI backend for Urban Asset Detection
Run: uvicorn app:app --reload --port 8000
"""

import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from detector import UrbanAssetDetector

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Urban Asset Detection API", version="1.0.0")

# Single shared detector instance (loads YOLO once)
detector = UrbanAssetDetector()

# Serve static files (HTML frontend)
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>Place index.html inside the static/ folder.</h2>")


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    gsd_m: float = 0.5,
):
    """
    Upload an aerial / satellite image and receive detection results.

    Parameters
    ----------
    file  : image file (JPEG / PNG / BMP / TIFF)
    gsd_m : Ground Sampling Distance in metres/pixel (default 0.5)
            Use 0.1–0.3 for drone imagery, 10 for Sentinel-2.
    """
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/tiff",
               "image/jpg", "application/octet-stream"}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. "
                   "Upload JPEG or PNG images.",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(image_bytes) > 50 * 1024 * 1024:  # 50 MB limit
        raise HTTPException(status_code=413, detail="File too large (max 50 MB).")

    try:
        result = detector.detect(image_bytes, gsd_m=gsd_m)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Detection error")
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    return JSONResponse(content=result)


@app.get("/health")
async def health():
    return {"status": "ok", "model": "YOLOv8-nano + colour-segmentation"}
