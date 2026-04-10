"""
detector.py — Urban Asset Detection Engine
Uses YOLOv8 (pre-trained) for object detection +
HSV colour segmentation for land-cover assets.
No GPU required; runs on CPU with YOLOv8-nano.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import base64
import io
from PIL import Image
import logging

logger = logging.getLogger(__name__)

# ── Colour ranges (HSV) for land-cover segmentation ──────────────────────────
HSV_RANGES = {
    "vegetation": [
        ((35, 40, 40),  (85, 255, 255)),   # broad green
        ((25, 40, 40),  (35, 255, 180)),    # olive/yellowed green
    ],
    "water": [
        ((95,  40, 30),  (128, 255, 255)),  # clear blue water (lakes, pools)
        ((100, 25, 20),  (125, 120, 110)),  # dark-blue still water (narrow sat range)
    ],
    "roads": [
        ((0,  0, 100),  (180, 30, 200)),    # light grey asphalt
        ((0,  0, 50),   (180, 25, 130)),    # dark grey roads
    ],
    "bare_soil": [
        ((10, 30, 80),  (25, 180, 200)),    # brownish earth / bare plots
    ],
}

# ── YOLO class mapping → urban asset labels ───────────────────────────────────
YOLO_CLASS_MAP = {
    "car":        "Vehicle",
    "truck":      "Vehicle",
    "bus":        "Vehicle",
    "motorcycle": "Vehicle",
    "bicycle":    "Vehicle",
    "boat":       "Water Body",
    "airplane":   "Other",
    "train":      "Other",
    "person":     "Person",
    "parking meter": "Parking",
}

ASSET_COLORS = {
    "Building":    (255, 140,   0),
    "Vegetation":  ( 34, 197,  94),
    "Park":        (  0, 200, 100),
    "Water Body":  ( 59, 130, 246),
    "Road":        (156, 163, 175),
    "Drain":       (168,  85, 247),
    "Vehicle":     (239,  68,  68),
    "Parking":     (249, 115,  22),
    "Waste Dump":  (234, 179,   8),
    "Other":       (209, 213, 219),
    "Person":      (236,  72, 153),
}


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: list[int]          # [x1, y1, x2, y2]
    area_px: int = 0
    area_m2: Optional[float] = None
    method: str = "yolo"     # "yolo" | "segmentation"


def _mask_to_bboxes(mask: np.ndarray, label: str,
                    min_area: int = 400, conf: float = 0.75) -> list[Detection]:
    """Convert a binary mask into bounding-box detections via contour analysis."""
    detections: list[Detection] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        detections.append(Detection(
            label=label,
            confidence=conf,
            bbox=[x, y, x + w, y + h],
            area_px=int(area),
            method="segmentation",
        ))
    return detections


def _colour_segment(hsv: np.ndarray, ranges: list[tuple]) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return mask


def _estimate_area(area_px: int, img_shape: tuple,
                   gsd_m: float = 0.5) -> float:
    """
    Rough area in m².
    GSD (Ground Sampling Distance) default 0.5 m/pixel ≈ typical drone imagery.
    For satellite imagery pass gsd_m ≈ 10 (Sentinel-2 10m bands).
    """
    return round(area_px * (gsd_m ** 2), 1)


# ── Building detection via edge + morphology (no YOLO class for rooftops) ─────
def _detect_buildings(gray: np.ndarray, hsv: np.ndarray) -> list[Detection]:
    detections: list[Detection] = []

    # Exclude very green or very blue areas (vegetation / water)
    veg_mask   = _colour_segment(hsv, HSV_RANGES["vegetation"])
    water_mask = _colour_segment(hsv, HSV_RANGES["water"])
    exclude    = cv2.dilate(veg_mask | water_mask, np.ones((15, 15), np.uint8))

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)
    edges[exclude > 0] = 0

    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
    dilated = cv2.dilate(closed, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1500:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        # Buildings tend to be roughly rectangular (0.3 – 3.0 aspect ratio)
        if not (0.25 < aspect < 4.0):
            continue
        conf = min(0.55 + (area / 50000) * 0.2, 0.82)
        detections.append(Detection(
            label="Building",
            confidence=round(conf, 2),
            bbox=[x, y, x + w, y + h],
            area_px=int(area),
            method="segmentation",
        ))
    return detections


# ── Drain / dark-linear-feature detection ─────────────────────────────────────
def _detect_drains(gray: np.ndarray) -> list[Detection]:
    detections: list[Detection] = []
    _, dark = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 30))
    h_lines  = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel_h)
    v_lines  = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel_v)
    combined = cv2.bitwise_or(h_lines, v_lines)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect < 3:    # must be elongated (linear feature)
            continue
        detections.append(Detection(
            label="Drain",
            confidence=0.60,
            bbox=[x, y, x + w, y + h],
            area_px=int(area),
            method="segmentation",
        ))
    return detections


def _park_from_vegetation(veg_detections: list[Detection]) -> list[Detection]:
    """Large, compact green blobs are likely parks/open spaces."""
    parks = []
    for d in veg_detections:
        w = d.bbox[2] - d.bbox[0]
        h = d.bbox[3] - d.bbox[1]
        aspect = max(w, h) / max(min(w, h), 1)
        if d.area_px > 20000 and aspect < 3.5:
            parks.append(Detection(
                label="Park",
                confidence=round(d.confidence - 0.05, 2),
                bbox=d.bbox,
                area_px=d.area_px,
                method="segmentation",
            ))
    return parks


def _detect_water(img_bgr: np.ndarray, hsv: np.ndarray,
                  min_area: int = 6000) -> list[Detection]:
    """
    Water body detection with three validation gates:
      1. HSV colour must be genuinely blue (hue 95-128)
      2. Texture must be smooth  (Laplacian variance < threshold)
      3. Shape must be compact   (not a thin line like a drain/road)
    This eliminates false positives from dark rooftops, shadows, and roads.
    """
    mask = _colour_segment(hsv, HSV_RANGES["water"])

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    detections: list[Detection] = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # ── Gate 1: Shape compactness ─────────────────────────────────────────
        # Elongated shapes (drains, road edges) have high perimeter²/area.
        # Real water bodies are roughly blob-shaped.
        perimeter = cv2.arcLength(cnt, True)
        compactness = (perimeter ** 2) / (area + 1e-6)
        if compactness > 400:          # very elongated → skip
            continue

        # ── Gate 2: Hue purity inside bounding box ────────────────────────────
        # Confirm dominant hue is actually blue (95–128), not just dark.
        roi_hsv  = hsv[y:y+h, x:x+w]
        roi_mask = mask[y:y+h, x:x+w]
        hues = roi_hsv[:, :, 0][roi_mask > 0]
        if hues.size == 0:
            continue
        blue_ratio = float(np.mean((hues >= 88) & (hues <= 130)))
        if blue_ratio < 0.45:          # less than 45 % of pixels are blue-hued → skip
            continue

        # ── Gate 3: Texture smoothness ────────────────────────────────────────
        # Water is spectrally smooth; rooftops/tar have high edge variance.
        roi_gray = cv2.cvtColor(img_bgr[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        lap_var  = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
        if lap_var > 600:              # too much texture → not water
            continue

        # Confidence: combine blue_ratio and smoothness signals
        conf = round(min(0.55 + blue_ratio * 0.30 + max(0, 1 - lap_var / 600) * 0.15, 0.92), 2)

        detections.append(Detection(
            label="Water Body",
            confidence=conf,
            bbox=[x, y, x + w, y + h],
            area_px=int(area),
            method="segmentation",
        ))

    return detections

def _nms_detections(detections: list[Detection], iou_thresh: float = 0.45) -> list[Detection]:
    """Simple Non-Maximum Suppression across all detections."""
    if not detections:
        return []
    boxes  = np.array([d.bbox for d in detections], dtype=np.float32)
    scores = np.array([d.confidence for d in detections], dtype=np.float32)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep  = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return [detections[i] for i in keep]


class UrbanAssetDetector:
    """Main detector — call detect(image_bytes) to get results."""

    def __init__(self):
        self._yolo = None
        self._yolo_loaded = False

    def _load_yolo(self):
        if self._yolo_loaded:
            return
        try:
            from ultralytics import YOLO
            self._yolo = YOLO("yolov8n.pt")   # auto-downloads ~6 MB
            logger.info("YOLOv8-nano loaded.")
        except Exception as e:
            logger.warning(f"YOLO load failed ({e}); YOLO detection disabled.")
            self._yolo = None
        self._yolo_loaded = True

    # ── public API ────────────────────────────────────────────────────────────
    def detect(self, image_bytes: bytes,
               gsd_m: float = 0.5) -> dict:
        """
        Run full detection pipeline.

        Returns
        -------
        dict with keys:
            annotated_image  : base64 PNG
            detections       : list of detection dicts
            summary          : counts + total area per label
        """
        self._load_yolo()

        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image. Supported formats: JPEG, PNG, BMP, TIFF.")

        h, w = img.shape[:2]
        # Resize very large images to keep inference fast on CPU
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img   = cv2.resize(img, (int(w * scale), int(h * scale)))
            h, w  = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        all_detections: list[Detection] = []

        # 1. Colour segmentation ──────────────────────────────────────────────
        veg_mask  = _colour_segment(hsv, HSV_RANGES["vegetation"])
        road_mask = _colour_segment(hsv, HSV_RANGES["roads"])

        veg_dets   = _mask_to_bboxes(veg_mask,  "Vegetation", min_area=600,  conf=0.78)
        water_dets = _detect_water(img, hsv, min_area=6000)
        road_dets  = _mask_to_bboxes(road_mask, "Road",       min_area=1200, conf=0.70)
        park_dets  = _park_from_vegetation(veg_dets)

        all_detections += veg_dets + water_dets + road_dets + park_dets

        # 2. Building detection ───────────────────────────────────────────────
        bld_dets = _detect_buildings(gray, hsv)
        all_detections += bld_dets

        # 3. Drain detection ──────────────────────────────────────────────────
        drain_dets = _detect_drains(gray)
        all_detections += drain_dets

        # 4. YOLOv8 object detection ──────────────────────────────────────────
        if self._yolo is not None:
            results = self._yolo(img, verbose=False, conf=0.30)[0]
            for box in results.boxes:
                cls_name = results.names[int(box.cls)]
                label    = YOLO_CLASS_MAP.get(cls_name)
                if label is None:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = round(float(box.conf), 2)
                area = (x2 - x1) * (y2 - y1)
                all_detections.append(Detection(
                    label=label,
                    confidence=conf,
                    bbox=[x1, y1, x2, y2],
                    area_px=area,
                    method="yolo",
                ))

        # 5. NMS across same-label detections ─────────────────────────────────
        by_label: dict[str, list[Detection]] = {}
        for d in all_detections:
            by_label.setdefault(d.label, []).append(d)

        final: list[Detection] = []
        for label_dets in by_label.values():
            final += _nms_detections(label_dets)

        # 6. Estimate real-world areas ─────────────────────────────────────────
        for d in final:
            d.area_m2 = _estimate_area(d.area_px, img.shape, gsd_m)

        # 7. Draw annotations ─────────────────────────────────────────────────
        annotated = img.copy()
        for d in final:
            color = ASSET_COLORS.get(d.label, (200, 200, 200))
            bgr   = (color[2], color[1], color[0])
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, 2)
            tag = f"{d.label} {d.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), bgr, -1)
            cv2.putText(annotated, tag, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Encode annotated image as base64 PNG
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        b64_img = base64.b64encode(buf.tobytes()).decode()

        # 8. Build summary ─────────────────────────────────────────────────────
        summary: dict[str, dict] = {}
        for d in final:
            if d.label not in summary:
                summary[d.label] = {"count": 0, "total_area_m2": 0.0}
            summary[d.label]["count"] += 1
            summary[d.label]["total_area_m2"] += d.area_m2 or 0

        return {
            "annotated_image": b64_img,
            "image_size": {"width": w, "height": h},
            "detections": [
                {
                    "label":      d.label,
                    "confidence": d.confidence,
                    "bbox":       d.bbox,
                    "area_px":    d.area_px,
                    "area_m2":    d.area_m2,
                    "method":     d.method,
                }
                for d in final
            ],
            "summary": summary,
        }