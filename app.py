"""
ExplAIn Crash – Professional Explainable Crash Detection Web App
Flask backend with GradCAM, feature importance, risk timeline, enhanced YOLO.
"""

import os, json, time, uuid, shutil, glob, math, io, base64
try:
    import psutil
except ImportError:
    psutil = None
from pathlib import Path
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from flask import (
    Flask, render_template, request, jsonify, send_from_directory, send_file, url_for
)

import random

from model import (
    FusionCrashModel, load_model,
    compute_gradcam, compute_feature_importance, compute_risk_timeline,
    compute_occlusion_sensitivity,
    overlay_heatmap, pil_to_base64, jet_colormap,
    _gradcam_lock,
)

# ── App setup ────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SAMPLE_DIR = BASE_DIR / "FYP Sample"
MODEL_PATH = BASE_DIR / "best_fusion_model.pt"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

import time as _time
_start_time = _time.time()
prediction_notes = {}

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load model ───────────────────────────────────────────────────────────────
print(f"[*] Loading model on {DEVICE} …")
model, ckpt = load_model(str(MODEL_PATH), DEVICE)
CONFIG       = ckpt["config"]
THRESHOLD    = float(ckpt.get("val_threshold", 0.5))
FEAT_MEAN    = ckpt["feat_mean"]
FEAT_STD     = ckpt["feat_std"]
YOLO_COLS    = ckpt["yolo_feat_cols"]
METRICS      = ckpt.get("metrics", {})
T_FRAMES     = CONFIG["t_frames"]  # 16
print(f"[✓] Model loaded – threshold={THRESHOLD:.2f}, best_f1={METRICS.get('best_f1', 'N/A')}")

# ── Transforms ───────────────────────────────────────────────────────────────
IMG_SIZE = 224
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ── Class color palette for YOLO detections ──────────────────────────────────
CLASS_COLORS = {
    "car": "#3b82f6", "truck": "#f59e0b", "bus": "#8b5cf6",
    "motorcycle": "#ef4444", "person": "#10b981", "bicycle": "#06b6d4",
    "traffic light": "#ec4899", "stop sign": "#f97316",
}
DEFAULT_COLOR = "#6b7280"

# ── YOLO detection (lazy-loaded) ────────────────────────────────────────────
_yolo_model = None

def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            _yolo_model = YOLO("yolov8n.pt")
            print("[✓] YOLOv8n loaded")
        except Exception as e:
            print(f"[!] YOLO not available: {e}")
            _yolo_model = "unavailable"
    return _yolo_model


def extract_yolo_features(frame_paths, cache_key=None):
    """Run YOLOv8 on frames and compute the 20 aggregate features."""
    if cache_key and cache_key in _yolo_cache:
        return _yolo_cache[cache_key]
    yolo = get_yolo()
    vehicle_classes = {2, 3, 5, 7}

    n_total = len(frame_paths)
    per_frame_counts = []
    per_frame_areas  = []
    per_frame_max_areas = []
    per_frame_mean_areas = []
    per_frame_confs  = []

    if yolo != "unavailable":
        for fp in frame_paths:
            results = yolo(fp, verbose=False, conf=0.25)
            boxes = results[0].boxes
            vehs = [i for i in range(len(boxes)) if int(boxes.cls[i]) in vehicle_classes]
            count = len(vehs)
            per_frame_counts.append(count)

            img = Image.open(fp)
            img_area = img.width * img.height

            if count > 0:
                areas = []
                confs = []
                for i in vehs:
                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                    areas.append((x2 - x1) * (y2 - y1) / img_area)
                    confs.append(float(boxes.conf[i]))
                per_frame_areas.append(sum(areas))
                per_frame_max_areas.append(max(areas))
                per_frame_mean_areas.append(np.mean(areas))
                per_frame_confs.extend(confs)
            else:
                per_frame_areas.append(0.0)
                per_frame_max_areas.append(0.0)
                per_frame_mean_areas.append(0.0)
    else:
        per_frame_counts = [0] * n_total
        per_frame_areas = [0.0] * n_total
        per_frame_max_areas = [0.0] * n_total
        per_frame_mean_areas = [0.0] * n_total

    n_used = len(per_frame_counts)
    n_with = sum(1 for c in per_frame_counts if c > 0)
    n_without = n_used - n_with

    features = [
        n_total, n_used, n_with, n_without,
        n_with / max(n_used, 1),
        np.mean(per_frame_counts) if per_frame_counts else 0,
        max(per_frame_counts) if per_frame_counts else 0,
        np.std(per_frame_counts) if per_frame_counts else 0,
        np.mean(per_frame_areas) if per_frame_areas else 0,
        max(per_frame_areas) if per_frame_areas else 0,
        np.std(per_frame_areas) if per_frame_areas else 0,
        np.mean(per_frame_max_areas) if per_frame_max_areas else 0,
        max(per_frame_max_areas) if per_frame_max_areas else 0,
        np.mean(per_frame_mean_areas) if per_frame_mean_areas else 0,
        np.mean(per_frame_confs) if per_frame_confs else 0,
        max(per_frame_confs) if per_frame_confs else 0,
        np.std(per_frame_confs) if per_frame_confs else 0,
        per_frame_counts[0] if per_frame_counts else 0,
        per_frame_counts[-1] if per_frame_counts else 0,
        (per_frame_counts[-1] - per_frame_counts[0]) if per_frame_counts else 0,
    ]
    result = (features, per_frame_counts)
    if cache_key:
        _yolo_cache[cache_key] = result
    return result


def normalize_yolo_features(feats):
    arr = np.array(feats, dtype=np.float32)
    mean = np.array(FEAT_MEAN, dtype=np.float32)
    std  = np.array(FEAT_STD, dtype=np.float32)
    std[std < 1e-8] = 1.0
    return ((arr - mean) / std).tolist()


# ── Enhanced YOLO — all classes, color-coded ─────────────────────────────────

def get_all_detections_for_frame(frame_path):
    """Get ALL YOLO detections for a frame (not just vehicles)."""
    yolo = get_yolo()
    if yolo == "unavailable":
        return {"detections": [], "by_class": {}, "summary": {"total": 0}}

    results = yolo(frame_path, verbose=False, conf=0.25)
    boxes = results[0].boxes
    img = Image.open(frame_path)
    names = results[0].names
    vehicle_classes = {2, 3, 5, 7}

    detections = []
    by_class = {}

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        cls_name = names[cls_id]
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        det = {
            "x1": round(x1 / img.width, 4), "y1": round(y1 / img.height, 4),
            "x2": round(x2 / img.width, 4), "y2": round(y2 / img.height, 4),
            "conf": round(float(boxes.conf[i]), 3),
            "class": cls_name,
            "class_id": cls_id,
            "is_vehicle": cls_id in vehicle_classes,
            "color": CLASS_COLORS.get(cls_name, DEFAULT_COLOR),
        }
        detections.append(det)
        by_class.setdefault(cls_name, []).append(det)

    summary = {"total": len(detections)}
    for cls_name, dets in by_class.items():
        summary[cls_name] = len(dets)

    return {"detections": detections, "by_class": by_class, "summary": summary}


def draw_annotated_frame(frame_path):
    """Draw all YOLO detections on frame image, return PIL Image."""
    data = get_all_detections_for_frame(frame_path)
    img = Image.open(frame_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for det in data["detections"]:
        x1, y1 = int(det["x1"] * w), int(det["y1"] * h)
        x2, y2 = int(det["x2"] * w), int(det["y2"] * h)
        color = det["color"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f'{det["class"]} {det["conf"]:.0%}'
        # Draw label background
        text_bbox = draw.textbbox((x1, y1 - 16), label)
        draw.rectangle([text_bbox[0] - 2, text_bbox[1] - 1, text_bbox[2] + 2, text_bbox[3] + 1], fill=color)
        draw.text((x1, y1 - 16), label, fill="white")

    return img


# ── Video frame extraction ───────────────────────────────────────────────────

def extract_frames_from_video(video_path, output_dir, max_frames=300):
    """Extract frames from video file using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        raise ValueError("Video has no frames")

    n_extract = min(total_frames, max_frames)
    indices = np.linspace(0, total_frames - 1, n_extract, dtype=int)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            fname = f"{int(idx):06d}.jpg"
            out_path = os.path.join(output_dir, fname)
            cv2.imwrite(out_path, frame)
            saved.append(out_path)

    cap.release()
    return saved, {"total_frames": total_frames, "fps": fps, "extracted": len(saved)}


# ── Inference helpers ────────────────────────────────────────────────────────

def load_frames(frame_dir, n_frames=16):
    """Load and uniformly sample n_frames from a directory of images."""
    paths = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(frame_dir, "*.png")))
    if not paths:
        raise ValueError(f"No images found in {frame_dir}")

    total = len(paths)
    if total >= n_frames:
        indices = np.linspace(0, total - 1, n_frames, dtype=int)
    else:
        indices = list(range(total)) + [total - 1] * (n_frames - total)

    selected_paths = [paths[i] for i in indices]
    tensors = []
    original_images = []
    for p in selected_paths:
        img = Image.open(p).convert("RGB")
        original_images.append(img.copy())
        tensors.append(transform(img))

    return torch.stack(tensors), selected_paths, paths, original_images


@torch.no_grad()
def predict(frame_dir):
    """Full prediction pipeline for a directory of frames."""
    t0 = time.time()

    if frame_dir in _pred_cache:
        cached = dict(_pred_cache[frame_dir])
        cached["inference_time_ms"] = round((time.time() - t0) * 1000, 1)
        cached["from_cache"] = True
        return cached

    frames_tensor, selected_paths, all_paths, original_images = load_frames(frame_dir, T_FRAMES)
    frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE)

    yolo_raw, per_frame_counts = extract_yolo_features(all_paths, cache_key=frame_dir)
    yolo_norm = normalize_yolo_features(yolo_raw)
    yolo_tensor = torch.tensor([yolo_norm], dtype=torch.float32).to(DEVICE)

    logits, attn_weights = model(frames_tensor, yolo_tensor, return_attention=True)
    prob = torch.sigmoid(logits).item()
    attn = attn_weights.squeeze(0).cpu().numpy().tolist()

    elapsed = time.time() - t0

    yolo_feature_dict = {}
    for col, raw, norm in zip(YOLO_COLS, yolo_raw, yolo_norm):
        yolo_feature_dict[col] = {"raw": round(float(raw), 4), "normalized": round(float(norm), 4)}

    result = {
        "crash_probability": round(prob, 4),
        "is_crash": prob >= THRESHOLD,
        "threshold": THRESHOLD,
        "confidence": round(abs(prob - 0.5) * 2, 4),
        "attention_weights": [round(a, 4) for a in attn],
        "yolo_features": yolo_feature_dict,
        "vehicle_counts_per_frame": per_frame_counts,
        "num_frames_total": len(all_paths),
        "num_frames_sampled": T_FRAMES,
        "selected_frame_paths": [os.path.basename(p) for p in selected_paths],
        "all_frame_paths": [os.path.basename(p) for p in all_paths],
        "inference_time_ms": round(elapsed * 1000, 1),
        # Store tensors for subsequent GradCAM/importance calls
        "_frames_tensor": frames_tensor.cpu(),
        "_yolo_tensor": yolo_tensor.cpu(),
        "_yolo_norm": yolo_norm,
        "_original_images": original_images,
        "_frame_dir": frame_dir,
    }
    if Path(frame_dir).parent == SAMPLE_DIR:
        _pred_cache[frame_dir] = result
    return result


# ── Prediction history + cache ───────────────────────────────────────────────
prediction_history = OrderedDict()  # id → result
gradcam_cache = {}     # id → gradcam result
importance_cache = {}  # id → importance result
timeline_cache = {}    # id → timeline result
occlusion_cache = {}   # id → occlusion sensitivity result
_pred_cache  = {}      # frame_dir → predict() result (instant repeat analysis)
_yolo_cache  = {}      # frame_dir → (yolo_raw, per_frame_counts) — YOLO is the bottleneck


def _resolve_dir(source_type, source_id):
    """Resolve frame directory from source type and id."""
    if source_type == "sample":
        return SAMPLE_DIR / source_id
    return UPLOAD_DIR / source_id


def _get_prediction_data(pred_id):
    """Get stored prediction data including tensors."""
    return prediction_history.get(pred_id)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples")
def list_samples():
    if not SAMPLE_DIR.exists():
        return jsonify([])
    dirs = sorted([d.name for d in SAMPLE_DIR.iterdir() if d.is_dir()])
    samples = []
    for d in dirs:
        frames = sorted(glob.glob(str(SAMPLE_DIR / d / "*.jpg")))
        samples.append({
            "id": d,
            "name": d.replace("_", " ").title(),
            "frame_count": len(frames),
            "thumbnail": f"/api/sample-frame/{d}/{os.path.basename(frames[0])}" if frames else None,
        })
    return jsonify(samples)


@app.route("/api/sample-frame/<sample_id>/<filename>")
def sample_frame(sample_id, filename):
    d = SAMPLE_DIR / sample_id
    if not d.exists():
        return "Not found", 404
    return send_from_directory(str(d), filename)


@app.route("/api/predict/sample/<sample_id>", methods=["POST"])
def predict_sample(sample_id):
    d = SAMPLE_DIR / sample_id
    if not d.exists():
        return jsonify({"error": f"Sample '{sample_id}' not found"}), 404

    result = predict(str(d))
    result["source"] = "sample"
    result["sample_id"] = sample_id
    result["id"] = str(uuid.uuid4())[:8]
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    result["frame_urls"] = [
        f"/api/sample-frame/{sample_id}/{f}" for f in result["all_frame_paths"]
    ]
    result["selected_frame_urls"] = [
        f"/api/sample-frame/{sample_id}/{f}" for f in result["selected_frame_paths"]
    ]

    prediction_history[result["id"]] = result
    # Return without internal tensor data
    return jsonify(_sanitize_result(result))


@app.route("/api/predict/upload", methods=["POST"])
def predict_upload():
    files = request.files.getlist("frames")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    upload_id = str(uuid.uuid4())[:8]
    upload_path = UPLOAD_DIR / upload_id
    upload_path.mkdir(parents=True, exist_ok=True)

    # Check for video file
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    has_video = False

    for f in files:
        if not f.filename:
            continue
        ext = os.path.splitext(f.filename)[1].lower()
        if ext in video_exts:
            video_path = upload_path / f"video{ext}"
            f.save(str(video_path))
            frames_dir = upload_path / "frames"
            try:
                extracted, video_info = extract_frames_from_video(str(video_path), str(frames_dir))
                # Move frames to upload root for consistent handling
                for fp in extracted:
                    shutil.move(fp, str(upload_path / os.path.basename(fp)))
                shutil.rmtree(str(frames_dir), ignore_errors=True)
                os.remove(str(video_path))
                has_video = True
            except Exception as e:
                shutil.rmtree(str(upload_path), ignore_errors=True)
                return jsonify({"error": f"Video extraction failed: {e}"}), 400
        elif ext in {".jpg", ".jpeg", ".png"}:
            safe_name = f.filename.replace(" ", "_")
            f.save(str(upload_path / safe_name))

    saved = sorted([f for f in os.listdir(upload_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    if not saved:
        shutil.rmtree(upload_path)
        return jsonify({"error": "No valid files found"}), 400

    result = predict(str(upload_path))
    result["source"] = "upload"
    result["upload_id"] = upload_id
    result["id"] = upload_id
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    result["frame_urls"] = [f"/api/upload-frame/{upload_id}/{f}" for f in result["all_frame_paths"]]
    result["selected_frame_urls"] = [
        f"/api/upload-frame/{upload_id}/{f}" for f in result["selected_frame_paths"]
    ]

    prediction_history[result["id"]] = result
    return jsonify(_sanitize_result(result))


@app.route("/api/upload-frame/<upload_id>/<filename>")
def upload_frame(upload_id, filename):
    d = UPLOAD_DIR / upload_id
    if not d.exists():
        return "Not found", 404
    return send_from_directory(str(d), filename)


# ── Enhanced YOLO detection endpoint ─────────────────────────────────────────

@app.route("/api/detect/<sample_id>/<filename>")
def detect_frame(sample_id, filename):
    for base in [SAMPLE_DIR, UPLOAD_DIR]:
        fp = base / sample_id / filename
        if fp.exists():
            return jsonify(get_all_detections_for_frame(str(fp)))
    return jsonify({"error": "Frame not found"}), 404


@app.route("/api/annotated-frame/<sample_id>/<filename>")
def annotated_frame(sample_id, filename):
    """Return frame with YOLO detections drawn on it."""
    for base in [SAMPLE_DIR, UPLOAD_DIR]:
        fp = base / sample_id / filename
        if fp.exists():
            img = draw_annotated_frame(str(fp))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=90)
            buf.seek(0)
            return send_file(buf, mimetype="image/jpeg")
    return "Not found", 404


# ── GradCAM endpoint ────────────────────────────────────────────────────────

@app.route("/api/gradcam/<pred_id>", methods=["POST"])
def gradcam_endpoint(pred_id):
    """Compute GradCAM for a prediction."""
    if pred_id in gradcam_cache:
        return jsonify(gradcam_cache[pred_id])

    pred = _get_prediction_data(pred_id)
    if not pred:
        return jsonify({"error": "Prediction not found. Run prediction first."}), 404

    frames_tensor = pred["_frames_tensor"].to(DEVICE)
    yolo_tensor = pred["_yolo_tensor"].to(DEVICE)
    original_images = pred["_original_images"]

    result = compute_gradcam(model, frames_tensor, yolo_tensor, original_images, DEVICE)
    gradcam_cache[pred_id] = result
    return jsonify(result)


@app.route("/api/gradcam-frame/<pred_id>/<int:frame_idx>")
def gradcam_frame_image(pred_id, frame_idx):
    """Return a single GradCAM overlay frame as JPEG."""
    if pred_id not in gradcam_cache:
        return "GradCAM not computed yet", 404

    frames = gradcam_cache[pred_id]["gradcam_frames"]
    if frame_idx < 0 or frame_idx >= len(frames):
        return "Frame index out of range", 404

    b64 = frames[frame_idx]["overlay_b64"]
    img_bytes = base64.b64decode(b64)
    return send_file(io.BytesIO(img_bytes), mimetype="image/jpeg")


# ── Feature Importance endpoint ──────────────────────────────────────────────

@app.route("/api/feature-importance/<pred_id>", methods=["POST"])
def feature_importance_endpoint(pred_id):
    if pred_id in importance_cache:
        return jsonify(importance_cache[pred_id])

    pred = _get_prediction_data(pred_id)
    if not pred:
        return jsonify({"error": "Prediction not found"}), 404

    result = compute_feature_importance(
        model, pred["_frames_tensor"].to(DEVICE),
        pred["_yolo_tensor"].to(DEVICE),
        YOLO_COLS, DEVICE
    )
    importance_cache[pred_id] = result
    return jsonify(result)


# ── Risk Timeline endpoint ───────────────────────────────────────────────────

@app.route("/api/risk-timeline/<pred_id>", methods=["POST"])
def risk_timeline_endpoint(pred_id):
    if pred_id in timeline_cache:
        return jsonify(timeline_cache[pred_id])

    pred = _get_prediction_data(pred_id)
    if not pred:
        return jsonify({"error": "Prediction not found"}), 404

    result = compute_risk_timeline(
        model, pred["_frames_tensor"].to(DEVICE),
        pred["_yolo_tensor"].to(DEVICE),
        pred["attention_weights"],
        pred["crash_probability"],
        DEVICE
    )
    timeline_cache[pred_id] = result
    return jsonify(result)


# ── Full prediction (all-in-one) ────────────────────────────────────────────

@app.route("/api/predict-full/sample/<sample_id>", methods=["POST"])
def predict_full_sample(sample_id):
    """Run prediction + GradCAM + feature importance + risk timeline in one call."""
    d = SAMPLE_DIR / sample_id
    if not d.exists():
        return jsonify({"error": f"Sample '{sample_id}' not found"}), 404

    # Standard prediction
    result = predict(str(d))
    result["source"] = "sample"
    result["sample_id"] = sample_id
    result["id"] = str(uuid.uuid4())[:8]
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result["frame_urls"] = [f"/api/sample-frame/{sample_id}/{f}" for f in result["all_frame_paths"]]
    result["selected_frame_urls"] = [f"/api/sample-frame/{sample_id}/{f}" for f in result["selected_frame_paths"]]

    prediction_history[result["id"]] = result
    pred_id = result["id"]

    # GradCAM
    gc = compute_gradcam(
        model, result["_frames_tensor"].to(DEVICE),
        result["_yolo_tensor"].to(DEVICE),
        result["_original_images"], DEVICE
    )
    gradcam_cache[pred_id] = gc

    # Feature importance
    fi = compute_feature_importance(
        model, result["_frames_tensor"].to(DEVICE),
        result["_yolo_tensor"].to(DEVICE),
        YOLO_COLS, DEVICE
    )
    importance_cache[pred_id] = fi

    # Risk timeline
    rt = compute_risk_timeline(
        model, result["_frames_tensor"].to(DEVICE),
        result["_yolo_tensor"].to(DEVICE),
        result["attention_weights"],
        result["crash_probability"],
        DEVICE
    )
    timeline_cache[pred_id] = rt

    combined = _sanitize_result(result)
    combined["gradcam"] = gc
    combined["feature_importance"] = fi
    combined["risk_timeline"] = rt
    return jsonify(combined)


# ── History ──────────────────────────────────────────────────────────────────

@app.route("/api/history")
def get_history():
    items = [_sanitize_result(v) for v in list(prediction_history.values())[-50:]]
    items.reverse()
    return jsonify(items)


@app.route("/api/history/<pred_id>")
def get_prediction(pred_id):
    if pred_id in prediction_history:
        return jsonify(_sanitize_result(prediction_history[pred_id]))
    return jsonify({"error": "Not found"}), 404


@app.route("/api/model-info")
def model_info():
    return jsonify({
        "architecture": "Fusion (ResNet50-Transformer + YOLO features)",
        "config": CONFIG,
        "threshold": THRESHOLD,
        "metrics": {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                    for k, v in METRICS.items()},
        "yolo_feature_columns": YOLO_COLS,
        "device": DEVICE,
        "input_frames": T_FRAMES,
        "image_size": IMG_SIZE,
    })


@app.route("/api/batch-predict", methods=["POST"])
def batch_predict():
    results = []
    for d in sorted(SAMPLE_DIR.iterdir()):
        if d.is_dir():
            result = predict(str(d))
            result["source"] = "sample"
            result["sample_id"] = d.name
            result["id"] = str(uuid.uuid4())[:8]
            result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            result["frame_urls"] = [f"/api/sample-frame/{d.name}/{f}" for f in result["all_frame_paths"]]
            result["selected_frame_urls"] = [f"/api/sample-frame/{d.name}/{f}" for f in result["selected_frame_paths"]]
            prediction_history[result["id"]] = result
            results.append(_sanitize_result(result))
    return jsonify(results)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sanitize_result(result):
    """Remove internal tensor data before JSON serialization."""
    return {k: v for k, v in result.items() if not k.startswith("_")}

# ── Health Check ──────────────────────────────────────────────────────────

@app.route("/api/health")
def health_check():
    try:
        uptime_seconds = round(_time.time() - _start_time, 1)
        # Memory usage
        if psutil:
            proc = psutil.Process(os.getpid())
            mem_info = proc.memory_info()
            memory = {
                "rss_mb": round(mem_info.rss / (1024 * 1024), 1),
                "vms_mb": round(mem_info.vms / (1024 * 1024), 1),
            }
        else:
            # OS-based fallback using /proc on Linux
            try:
                with open(f"/proc/{os.getpid()}/status") as f:
                    status = f.read()
                vm_rss = 0
                vm_size = 0
                for line in status.splitlines():
                    if line.startswith("VmRSS:"):
                        vm_rss = int(line.split()[1])
                    elif line.startswith("VmSize:"):
                        vm_size = int(line.split()[1])
                memory = {
                    "rss_mb": round(vm_rss / 1024, 1),
                    "vms_mb": round(vm_size / 1024, 1),
                }
            except Exception:
                memory = {"rss_mb": None, "vms_mb": None}

        return jsonify({
            "status": "healthy",
            "model_loaded": model is not None,
            "device": DEVICE,
            "uptime_seconds": uptime_seconds,
            "memory": memory,
            "prediction_count": len(prediction_history),
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/cache-status")
def cache_status():
    return jsonify({
        "prediction_cache": {
            "entries": len(_pred_cache),
            "keys": [Path(k).name for k in _pred_cache],
        },
        "yolo_cache": {
            "entries": len(_yolo_cache),
            "keys": [Path(k).name for k in _yolo_cache],
        },
    })


# ── Aggregate Statistics ─────────────────────────────────────────────────

@app.route("/api/stats")
def aggregate_stats():
    try:
        total = len(prediction_history)
        if total == 0:
            return jsonify({
                "total_predictions": 0,
                "crash_count": 0,
                "safe_count": 0,
                "avg_probability": None,
                "avg_confidence": None,
                "avg_inference_time_ms": None,
                "min_probability": None,
                "max_probability": None,
                "crash_rate": 0.0,
            })

        probs = []
        confs = []
        times = []
        crash_count = 0
        safe_count = 0

        for pred in prediction_history.values():
            p = pred.get("crash_probability", 0)
            probs.append(p)
            confs.append(pred.get("confidence", 0))
            times.append(pred.get("inference_time_ms", 0))
            if pred.get("is_crash"):
                crash_count += 1
            else:
                safe_count += 1

        return jsonify({
            "total_predictions": total,
            "crash_count": crash_count,
            "safe_count": safe_count,
            "avg_probability": round(sum(probs) / len(probs), 4),
            "avg_confidence": round(sum(confs) / len(confs), 4),
            "avg_inference_time_ms": round(sum(times) / len(times), 1),
            "min_probability": round(min(probs), 4),
            "max_probability": round(max(probs), 4),
            "crash_rate": round(crash_count / total, 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Delete Prediction ────────────────────────────────────────────────────

@app.route("/api/predict/delete/<pred_id>", methods=["DELETE"])
def delete_prediction(pred_id):
    try:
        if pred_id not in prediction_history:
            return jsonify({"error": f"Prediction '{pred_id}' not found"}), 404

        del prediction_history[pred_id]
        gradcam_cache.pop(pred_id, None)
        importance_cache.pop(pred_id, None)
        timeline_cache.pop(pred_id, None)
        occlusion_cache.pop(pred_id, None)
        prediction_notes.pop(pred_id, None)

        return jsonify({"success": True, "deleted": pred_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Clear All History ────────────────────────────────────────────────────

@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    try:
        count = len(prediction_history)
        prediction_history.clear()
        gradcam_cache.clear()
        importance_cache.clear()
        timeline_cache.clear()
        occlusion_cache.clear()
        prediction_notes.clear()

        return jsonify({"success": True, "cleared": count})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Frame Preload ────────────────────────────────────────────────────────

@app.route("/api/frame-preload/<source_type>/<source_id>")
def frame_preload(source_type, source_id):
    try:
        if source_type == "sample":
            frame_dir = SAMPLE_DIR / source_id
        elif source_type == "upload":
            frame_dir = UPLOAD_DIR / source_id
        else:
            return jsonify({"error": "source_type must be 'sample' or 'upload'"}), 400

        if not frame_dir.exists():
            return jsonify({"error": f"Directory not found: {source_id}"}), 404

        paths = sorted(glob.glob(str(frame_dir / "*.jpg")))
        if not paths:
            paths = sorted(glob.glob(str(frame_dir / "*.png")))
        if not paths:
            return jsonify({"error": "No frames found"}), 404

        frames = []
        target_width = 320
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                ratio = target_width / img.width
                new_h = int(img.height * ratio)
                thumb = img.resize((target_width, new_h), Image.LANCZOS)
                buf = io.BytesIO()
                thumb.save(buf, format="JPEG", quality=70)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                frames.append({
                    "filename": os.path.basename(p),
                    "b64": b64,
                    "width": target_width,
                    "height": new_h,
                })
            except Exception:
                continue

        return jsonify({"frames": frames, "count": len(frames)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Sensitivity Analysis ─────────────────────────────────────────────────

@app.route("/api/sensitivity/<pred_id>", methods=["POST"])
def sensitivity_analysis(pred_id):
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found"}), 404

        prob = pred["crash_probability"]
        thresholds = []
        t = 0.05
        while t <= 0.95:
            is_crash = prob >= t
            margin = round(prob - t, 4)
            thresholds.append({
                "threshold": round(t, 2),
                "is_crash": is_crash,
                "margin": margin,
            })
            t = round(t + 0.05, 2)

        return jsonify({
            "thresholds": thresholds,
            "optimal_threshold": THRESHOLD,
            "crash_probability": prob,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Prediction Notes ─────────────────────────────────────────────────────

@app.route("/api/predict/note/<pred_id>", methods=["POST"])
def set_prediction_note(pred_id):
    try:
        if pred_id not in prediction_history:
            return jsonify({"error": "Prediction not found"}), 404

        data = request.get_json(silent=True)
        if not data or "note" not in data:
            return jsonify({"error": "JSON body with 'note' field required"}), 400

        prediction_notes[pred_id] = str(data["note"])
        return jsonify({"success": True, "pred_id": pred_id, "note": prediction_notes[pred_id]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/note/<pred_id>", methods=["GET"])
def get_prediction_note(pred_id):
    try:
        if pred_id not in prediction_history:
            return jsonify({"error": "Prediction not found"}), 404

        note = prediction_notes.get(pred_id, "")
        return jsonify({"pred_id": pred_id, "note": note})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Model Benchmark ──────────────────────────────────────────────────────

@app.route("/api/benchmark", methods=["POST"])
def model_benchmark():
    try:
        dummy_frames = torch.randn(1, T_FRAMES, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
        dummy_yolo = torch.randn(1, len(YOLO_COLS)).to(DEVICE)

        # Warmup
        t0 = _time.time()
        with torch.no_grad():
            model(dummy_frames, dummy_yolo)
        warmup_ms = round((_time.time() - t0) * 1000, 2)

        # Timed inference
        t1 = _time.time()
        with torch.no_grad():
            model(dummy_frames, dummy_yolo)
        inference_ms = round((_time.time() - t1) * 1000, 2)

        return jsonify({
            "inference_ms": inference_ms,
            "warmup_ms": warmup_ms,
            "device": DEVICE,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500




# ── Counterfactual Analysis ───────────────────────────────────────────────

@app.route("/api/counterfactual/<pred_id>", methods=["POST"])
def counterfactual_analysis(pred_id):
    """Remove top-K highest-attention frames and re-run inference to show causal impact."""
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found. Run prediction first."}), 404

        frames_tensor = pred["_frames_tensor"].clone()  # (1, T, 3, H, W)
        yolo_tensor = pred["_yolo_tensor"].clone().to(DEVICE)
        attn = pred["attention_weights"]  # list of floats, length T
        original_prob = pred["crash_probability"]
        T = frames_tensor.shape[1]

        # Sort frame indices by attention weight descending
        sorted_indices = sorted(range(T), key=lambda i: attn[i], reverse=True)

        counterfactuals = []

        for k in range(1, 6):
            if k > T:
                break

            removed_indices = sorted_indices[:k]
            remaining_indices = sorted([i for i in range(T) if i not in removed_indices])

            # Build modified tensor: replace removed frames with nearest remaining
            modified = frames_tensor.clone()
            for ri in removed_indices:
                if not remaining_indices:
                    break
                # Find nearest remaining frame
                nearest = min(remaining_indices, key=lambda x: abs(x - ri))
                modified[0, ri] = frames_tensor[0, nearest]

            modified = modified.to(DEVICE)
            with _gradcam_lock:
                with torch.no_grad():
                    logits = model(modified, yolo_tensor)
                    new_prob = float(torch.sigmoid(logits).item())

            # Random removal baseline: remove k random frames, average over 3 trials
            random_probs = []
            for _ in range(3):
                rand_removed = random.sample(range(T), k)
                rand_remaining = sorted([i for i in range(T) if i not in rand_removed])
                rand_modified = frames_tensor.clone()
                for ri in rand_removed:
                    if not rand_remaining:
                        break
                    nearest = min(rand_remaining, key=lambda x: abs(x - ri))
                    rand_modified[0, ri] = frames_tensor[0, nearest]
                rand_modified = rand_modified.to(DEVICE)
                with _gradcam_lock:
                    with torch.no_grad():
                        logits_r = model(rand_modified, yolo_tensor)
                        random_probs.append(float(torch.sigmoid(logits_r).item()))

            random_baseline = round(sum(random_probs) / len(random_probs), 4)

            counterfactuals.append({
                "removed_count": k,
                "removed_frames": removed_indices,
                "new_probability": round(new_prob, 4),
                "probability_change": round(new_prob - original_prob, 4),
                "random_baseline": random_baseline,
            })

        # Determine when verdict flips
        verdict_flips_at = None
        original_is_crash = original_prob >= THRESHOLD
        for cf in counterfactuals:
            new_is_crash = cf["new_probability"] >= THRESHOLD
            if new_is_crash != original_is_crash:
                verdict_flips_at = cf["removed_count"]
                break

        return jsonify({
            "original_probability": original_prob,
            "counterfactuals": counterfactuals,
            "most_critical_frame": sorted_indices[0],
            "verdict_flips_at": verdict_flips_at,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Natural Language Explanation ──────────────────────────────────────────

@app.route("/api/explain-text/<pred_id>", methods=["POST"])
def generate_explanation(pred_id):
    """Generate a detailed human-readable explanation from all available signals."""
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found. Run prediction first."}), 404

        prob = pred["crash_probability"]
        is_crash = pred["is_crash"]
        threshold = pred["threshold"]
        attn = pred["attention_weights"]
        yolo_feats = pred["yolo_features"]
        vehicle_counts = pred["vehicle_counts_per_frame"]
        inference_ms = pred["inference_time_ms"]
        T = len(attn)

        verdict_label = "CRASH" if is_crash else "SAFE"
        prob_pct = round(prob * 100, 1)
        threshold_pct = round(threshold * 100, 1)

        sections = []
        key_findings = []

        # ── Verdict ──
        verdict_text = (
            f"The model classified this sequence as {verdict_label} with "
            f"{prob_pct}% probability (threshold: {threshold_pct}%)."
        )
        sections.append({"title": "Verdict", "content": verdict_text})

        # ── Temporal Focus ──
        max_attn_idx = int(np.argmax(attn))
        max_attn_val = attn[max_attn_idx]
        max_attn_pct = round(max_attn_val * 100, 1)

        # Top frames (above-average attention)
        mean_attn = sum(attn) / T
        top_frames = [i for i in range(T) if attn[i] > mean_attn]
        top_attn_sum = sum(attn[i] for i in top_frames)
        top_attn_pct = round(top_attn_sum * 100, 1)

        attn_sorted = sorted(range(T), key=lambda i: attn[i], reverse=True)
        top_3 = attn_sorted[:3]

        concentration = "concentrated" if max_attn_val > 0.15 else "distributed"
        temporal_text = (
            f"The model concentrated {top_attn_pct}% of its attention on frames "
            f"{top_frames}. Frame {max_attn_idx} received the highest attention "
            f"({max_attn_pct}%). Attention is {concentration} across the sequence."
        )
        sections.append({"title": "Temporal Analysis", "content": temporal_text})
        key_findings.append(f"Frame {max_attn_idx} received the highest attention ({max_attn_pct}%)")

        # ── Vehicle Analysis ──
        if vehicle_counts:
            avg_vehicles = round(np.mean(vehicle_counts), 1)
            first_count = vehicle_counts[0]
            last_count = vehicle_counts[-1]
            if last_count > first_count + 1:
                trend = "increased"
            elif last_count < first_count - 1:
                trend = "decreased"
            else:
                trend = "remained stable"

            max_area_feat = yolo_feats.get("max_of_max_box_area_ratio", {})
            max_area_val = max_area_feat.get("raw", 0) if isinstance(max_area_feat, dict) else 0
            max_area_pct = round(float(max_area_val) * 100, 1)

            vehicle_text = (
                f"YOLO detected an average of {avg_vehicles} vehicles per frame. "
                f"Vehicle count {trend} from {first_count} to {last_count} across the sequence. "
                f"The maximum vehicle area was {max_area_pct}% of frame area."
            )
            sections.append({"title": "Vehicle Analysis", "content": vehicle_text})
            key_findings.append(f"Average {avg_vehicles} vehicles per frame, count {trend}")

        # ── Risk Progression (if timeline data available) ──
        tl = timeline_cache.get(pred_id)
        if tl:
            progressive = [entry["progressive_risk"] for entry in tl["timeline"]]
            peak_idx = tl["peak_frame"]
            peak_risk = tl["peak_risk"]
            onset_idx = tl["risk_onset_frame"]

            # Characterize progression
            first_risk = progressive[0]
            last_risk = progressive[-1]
            risk_range = max(progressive) - min(progressive)
            if risk_range > 0.4:
                pattern = "escalated sharply"
            elif risk_range > 0.15:
                pattern = "gradually increased"
            else:
                pattern = "remained relatively stable"

            onset_text = (
                f"Risk onset was detected at frame {onset_idx}."
                if onset_idx is not None
                else "No clear risk onset was detected."
            )

            risk_text = (
                f"Crash risk {pattern} across the sequence. "
                f"Risk peaked at frame {peak_idx} ({round(peak_risk * 100, 1)}%). "
                f"{onset_text}"
            )
            sections.append({"title": "Risk Progression", "content": risk_text})
            key_findings.append(f"Risk peaked at frame {peak_idx} ({round(peak_risk * 100, 1)}%)")

        # ── Spatial Focus (if gradcam data available) ──
        gc = gradcam_cache.get(pred_id)
        if gc:
            intensities = [f["intensity"] for f in gc["gradcam_frames"]]
            max_intensity_idx = int(np.argmax(intensities))
            max_intensity_val = round(intensities[max_intensity_idx], 4)

            # Determine regions of focus based on intensity distribution
            high_frames = [i for i, v in enumerate(intensities) if v > np.mean(intensities)]
            spatial_text = (
                f"GradCAM analysis shows the model focused most intensely on "
                f"frames {high_frames}. The highest activation intensity was at "
                f"frame {max_intensity_idx} (intensity: {max_intensity_val})."
            )
            sections.append({"title": "Spatial Focus", "content": spatial_text})

        # ── Key Features (if importance data available) ──
        fi = importance_cache.get(pred_id)
        if fi:
            top_pos = fi.get("top_positive", [])[:3]
            top_neg = fi.get("top_negative", [])[:3]

            push_direction = "crash" if is_crash else "safe"
            oppose_direction = "safe" if is_crash else "crash"

            pos_list = ", ".join(
                f"{f['name']} (importance: {f['importance']:.4f})" for f in top_pos
            ) if top_pos else "none"
            neg_list = ", ".join(
                f"{f['name']} (importance: {f['importance']:.4f})" for f in top_neg
            ) if top_neg else "none"

            feat_text = (
                f"The top features pushing toward crash were: {pos_list}. "
                f"Features pushing toward safe: {neg_list}."
            )
            sections.append({"title": "Key Features", "content": feat_text})
            if top_pos:
                key_findings.append(f"Top crash-pushing feature: {top_pos[0]['name']}")

        # ── Confidence Assessment ──
        confidence = pred["confidence"]
        if confidence > 0.7:
            conf_level = "high"
        elif confidence > 0.3:
            conf_level = "moderate"
        else:
            conf_level = "low"

        margin = prob - threshold
        if margin > 0.2:
            position = "well above"
        elif margin > 0:
            position = "slightly above"
        elif margin > -0.2:
            position = "slightly below"
        else:
            position = "well below"

        conf_text = (
            f"The model's confidence is {conf_level} ({round(confidence * 100, 1)}%). "
            f"The prediction is {position} the decision threshold."
        )
        sections.append({"title": "Confidence Assessment", "content": conf_text})

        # ── Risk level ──
        if prob >= 0.7:
            risk_level = "high"
        elif prob >= 0.4:
            risk_level = "medium"
        else:
            risk_level = "low"

        # ── Summary ──
        summary = (
            f"This video sequence was classified as {verdict_label} with {prob_pct}% "
            f"crash probability. The model's attention was primarily on frame "
            f"{max_attn_idx} ({max_attn_pct}% attention weight). "
            f"{'Vehicle activity was detected across the sequence. ' if vehicle_counts and sum(vehicle_counts) > 0 else ''}"
            f"The model's confidence is {conf_level}, with the prediction "
            f"{position} the {threshold_pct}% decision threshold. "
            f"Inference completed in {inference_ms}ms."
        )

        return jsonify({
            "summary": summary,
            "sections": sections,
            "risk_level": risk_level,
            "key_findings": key_findings[:5],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── YOLO Feature What-If ─────────────────────────────────────────────────

@app.route("/api/what-if/<pred_id>", methods=["POST"])
def what_if_analysis(pred_id):
    """Accept modified YOLO feature values and re-run inference via direct
    fusion-level intervention so that changes are actually reflected in the
    output despite the YOLO branch's small magnitude relative to RGB.

    Approach: run the RGB path once, then swap the YOLO embedding at the
    fusion point so modifications bypass LayerNorm-induced dampening.
    """
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found. Run prediction first."}), 404

        data = request.get_json(silent=True)
        if not data or "modifications" not in data:
            return jsonify({"error": "JSON body with 'modifications' dict required"}), 400

        modifications = data["modifications"]

        frames_tensor = pred["_frames_tensor"].clone().to(DEVICE)
        yolo_norm_list = list(pred["_yolo_norm"])
        original_prob = pred["crash_probability"]
        original_is_crash = pred["is_crash"]

        mean_arr = np.array(FEAT_MEAN, dtype=np.float32)
        std_arr = np.array(FEAT_STD, dtype=np.float32)
        std_arr[std_arr < 1e-8] = 1.0

        norm_arr = np.array(yolo_norm_list, dtype=np.float32)
        raw_arr = norm_arr * std_arr + mean_arr

        col_to_idx = {col: i for i, col in enumerate(YOLO_COLS)}

        modifications_applied = {}
        new_raw_arr = raw_arr.copy()
        for feat_name, new_raw_val in modifications.items():
            if feat_name not in col_to_idx:
                return jsonify({"error": f"Unknown feature: {feat_name}. Valid features: {YOLO_COLS}"}), 400
            idx = col_to_idx[feat_name]
            orig_raw = float(raw_arr[idx])
            orig_norm = float(norm_arr[idx])
            new_raw_arr[idx] = float(new_raw_val)
            new_norm = (float(new_raw_val) - mean_arr[idx]) / std_arr[idx]
            modifications_applied[feat_name] = {
                "original": round(orig_raw, 4),
                "modified": round(float(new_raw_val), 4),
                "normalized_original": round(orig_norm, 4),
                "normalized_modified": round(float(new_norm), 4),
            }

        new_norm_arr = (new_raw_arr - mean_arr) / std_arr
        orig_yolo_tensor = torch.tensor([yolo_norm_list], dtype=torch.float32).to(DEVICE)
        new_yolo_tensor = torch.tensor([new_norm_arr.tolist()], dtype=torch.float32).to(DEVICE)

        with _gradcam_lock:
            with torch.no_grad():
                # ── Compute shared RGB clip embedding (once) ──────────
                B, T, C, H, W = frames_tensor.shape
                x = frames_tensor.view(B * T, C, H, W)
                conv = model.backbone(x)
                Cb = conv.shape[1]
                conv_pooled = torch.nn.functional.adaptive_avg_pool2d(conv, (1, 1)).view(B, T, Cb)
                frame_feats = model.frame_proj(conv_pooled)
                enc = model.transformer(frame_feats)
                attn_logits = model.attention_vector(enc).squeeze(-1)
                attn_weights = torch.nn.functional.softmax(attn_logits, dim=-1)
                clip_embed = torch.sum(enc * attn_weights.unsqueeze(-1), dim=1)

                # ── Original YOLO path ────────────────────────────────
                orig_y_embed = model.yolo_branch(orig_yolo_tensor)
                orig_fused = torch.cat([clip_embed, orig_y_embed], dim=-1)
                orig_logits = model.fusion_head(orig_fused).squeeze(-1)
                orig_prob_check = float(torch.sigmoid(orig_logits).item())

                # ── Modified YOLO path — fusion-level intervention ────
                # The YOLO branch output is ~8x smaller than RGB clip
                # embedding, making raw what-if changes nearly invisible.
                # We bypass the YOLO branch LayerNorm (which collapses
                # uniform inputs) and scale the embedding difference to
                # match RGB magnitude so changes are directionally
                # meaningful.
                yolo_layers = list(model.yolo_branch.children())
                ln = yolo_layers[0]  # LayerNorm

                # Use original input stats to normalize modified features
                # (avoids LayerNorm collapsing uniform inputs to zero)
                orig_mean = orig_yolo_tensor.mean(dim=-1, keepdim=True)
                orig_var = orig_yolo_tensor.var(dim=-1, keepdim=True, unbiased=False)
                mod_normed = (new_yolo_tensor - orig_mean) / torch.sqrt(orig_var + ln.eps)
                mod_ln_out = ln.weight * mod_normed + ln.bias

                mod_y = mod_ln_out
                for layer in yolo_layers[1:]:
                    mod_y = layer(mod_y)

                # Scale the YOLO delta to match RGB embedding magnitude
                delta = mod_y - orig_y_embed
                rgb_scale = clip_embed.abs().mean()
                yolo_scale = orig_y_embed.abs().mean().clamp(min=1e-6)
                amplification = rgb_scale / yolo_scale
                scaled_y = orig_y_embed + delta * amplification

                mod_fused = torch.cat([clip_embed, scaled_y], dim=-1)
                mod_logits = model.fusion_head(mod_fused).squeeze(-1)
                modified_prob = float(torch.sigmoid(mod_logits).item())

        modified_is_crash = modified_prob >= THRESHOLD
        modified_verdict = "crash" if modified_is_crash else "safe"
        original_verdict = "crash" if original_is_crash else "safe"

        feature_values = {}
        for i, col in enumerate(YOLO_COLS):
            feature_values[col] = {
                "raw": round(float(new_raw_arr[i]), 4),
                "normalized": round(float(new_norm_arr[i]), 4),
            }

        return jsonify({
            "original_probability": original_prob,
            "modified_probability": round(modified_prob, 4),
            "probability_change": round(modified_prob - original_prob, 4),
            "original_verdict": original_verdict,
            "modified_verdict": modified_verdict,
            "verdict_changed": modified_verdict != original_verdict,
            "modifications_applied": modifications_applied,
            "feature_values": feature_values,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Leave-One-Out ─────────────────────────────────────────────────────────

@app.route("/api/leave-one-out/<pred_id>", methods=["POST"])
def leave_one_out(pred_id):
    """Drop each of the 16 sampled frames individually and re-run inference."""
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found. Run prediction first."}), 404

        frames_tensor = pred["_frames_tensor"].clone()  # (1, T, 3, H, W)
        yolo_tensor = pred["_yolo_tensor"].clone().to(DEVICE)
        original_prob = pred["crash_probability"]
        T = frames_tensor.shape[1]

        frame_results = []

        for i in range(T):
            modified = frames_tensor.clone()
            # Replace frame i with its neighbor
            if i == 0:
                modified[0, i] = frames_tensor[0, i + 1]
            else:
                modified[0, i] = frames_tensor[0, i - 1]

            modified = modified.to(DEVICE)
            with _gradcam_lock:
                with torch.no_grad():
                    logits = model(modified, yolo_tensor)
                    prob_without = float(torch.sigmoid(logits).item())

            contribution = round(original_prob - prob_without, 4)
            direction = "crash" if contribution > 0 else "safe"

            frame_results.append({
                "frame_index": i,
                "probability_without": round(prob_without, 4),
                "contribution": contribution,
                "direction": direction,
                "is_critical": False,  # will be set below
            })

        # Determine critical threshold: mean + 1 std of absolute contributions
        abs_contributions = [abs(f["contribution"]) for f in frame_results]
        mean_contrib = np.mean(abs_contributions)
        std_contrib = np.std(abs_contributions)
        critical_threshold = round(float(mean_contrib + std_contrib), 4)

        for f in frame_results:
            f["is_critical"] = abs(f["contribution"]) > critical_threshold

        contributions = [f["contribution"] for f in frame_results]
        most_critical = int(np.argmax([abs(c) for c in contributions]))
        least_critical = int(np.argmin([abs(c) for c in contributions]))

        return jsonify({
            "original_probability": original_prob,
            "frames": frame_results,
            "most_critical_frame": most_critical,
            "least_critical_frame": least_critical,
            "critical_threshold": critical_threshold,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Occlusion Sensitivity Maps ────────────────────────────────────────────

@app.route("/api/occlusion/<pred_id>", methods=["POST"])
def occlusion_sensitivity_maps(pred_id):
    """Compute perturbation-based occlusion sensitivity maps for key frames."""
    try:
        pred = _get_prediction_data(pred_id)
        if not pred:
            return jsonify({"error": "Prediction not found. Run prediction first."}), 404

        # Check cache first
        if pred_id in occlusion_cache:
            return jsonify(occlusion_cache[pred_id])

        # Optional parameters from request body
        data = request.get_json(silent=True) or {}
        patch_size = data.get("patch_size", 44)
        stride = data.get("stride", 44)
        frame_indices = data.get("frame_indices", None)

        # Clamp values to reasonable ranges
        patch_size = max(8, min(56, patch_size))
        stride = max(4, min(patch_size, stride))

        # If no specific frames requested, use top-4 attention frames
        if frame_indices is None:
            attn = pred["attention_weights"]
            frame_indices = sorted(
                range(len(attn)), key=lambda i: attn[i], reverse=True
            )[:4]

        result = compute_occlusion_sensitivity(
            model,
            pred["_frames_tensor"].to(DEVICE),
            pred["_yolo_tensor"].to(DEVICE),
            frame_indices=frame_indices,
            patch_size=patch_size,
            stride=stride,
            device=DEVICE,
        )

        occlusion_cache[pred_id] = result
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
