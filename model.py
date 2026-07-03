"""
Fusion Model for Crash Detection
Architecture: ResNet50-Transformer (RGB) + YOLO feature branch → Fusion Head
Includes GradCAM and gradient-based explainability utilities.

Model classes match the training notebook exactly so that `strict=True` loading works.
"""

import io
import base64
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image


# ═══════════════════════════════════════════════════════════════════════════
#  Model Architecture — exact replica of the training notebook
# ═══════════════════════════════════════════════════════════════════════════

class ResNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.out_channels = base.fc.in_features  # 2048

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return x


class CrashPredictorRGB(nn.Module):
    def __init__(self, embed_dim=512, num_layers=2, num_heads=8,
                 dropout=0.1, num_classes=1, t_frames=16):
        super().__init__()
        self.t_frames = t_frames
        self.backbone = ResNetBackbone()
        self.backbone_out_channels = self.backbone.out_channels
        self.frame_proj = nn.Linear(self.backbone_out_channels, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4, dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention_vector = nn.Linear(embed_dim, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, num_classes)
        )

    def forward(self, frames):
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        conv = self.backbone(x)
        Cb = conv.shape[1]
        conv_pooled = F.adaptive_avg_pool2d(conv, (1, 1)).view(B, T, Cb)
        frame_feats = self.frame_proj(conv_pooled)
        enc = self.transformer(frame_feats)
        attn_logits = self.attention_vector(enc).squeeze(-1)
        attn_weights = F.softmax(attn_logits, dim=-1)
        clip_embed = torch.sum(enc * attn_weights.unsqueeze(-1), dim=1)
        logits = self.classifier(clip_embed).squeeze(-1)
        Hc, Wc = conv.shape[2], conv.shape[3]
        conv_maps = conv.view(B, T, Cb, Hc, Wc)
        return logits, attn_weights, conv_maps


class CrashPredictorRGBWithYOLO(nn.Module):
    """Full fusion model. Shares backbone/transformer/attention with rgb_base."""

    def __init__(self, rgb_base_model, yolo_num_feats,
                 yolo_hidden=128, fusion_hidden=256):
        super().__init__()
        self.rgb_base = rgb_base_model
        # Share layers (same objects, not copies)
        self.backbone = self.rgb_base.backbone
        self.frame_proj = self.rgb_base.frame_proj
        self.transformer = self.rgb_base.transformer
        self.attention_vector = self.rgb_base.attention_vector

        embed_dim = self.frame_proj.out_features

        self.yolo_branch = nn.Sequential(
            nn.LayerNorm(yolo_num_feats),
            nn.Linear(yolo_num_feats, yolo_hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(yolo_hidden, yolo_hidden), nn.ReLU(inplace=True),
        )

        fusion_in_dim = embed_dim + yolo_hidden
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_in_dim),
            nn.Linear(fusion_in_dim, fusion_hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(fusion_hidden, 1),
        )

    def forward(self, frames, yolo_feats, return_attention=False):
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        conv = self.backbone(x)
        Cb = conv.shape[1]
        conv_pooled = F.adaptive_avg_pool2d(conv, (1, 1)).view(B, T, Cb)
        frame_feats = self.frame_proj(conv_pooled)
        enc = self.transformer(frame_feats)
        attn_logits = self.attention_vector(enc).squeeze(-1)
        attn_weights = F.softmax(attn_logits, dim=-1)
        clip_embed = torch.sum(enc * attn_weights.unsqueeze(-1), dim=1)

        y_embed = self.yolo_branch(yolo_feats)
        fused = torch.cat([clip_embed, y_embed], dim=-1)
        logits = self.fusion_head(fused).squeeze(-1)

        if return_attention:
            return logits, attn_weights
        return logits


# Aliases for backward compat with app.py imports
FusionCrashModel = CrashPredictorRGBWithYOLO


def load_model(checkpoint_path, device='cpu'):
    """Load trained fusion model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    inferred_yolo_feats = ckpt["model_state"]["yolo_branch.1.weight"].shape[1]

    rgb_base = CrashPredictorRGB(
        embed_dim=cfg.get("embed_dim", 512),
        num_layers=cfg.get("transformer_layers", 2),
        num_heads=cfg.get("transformer_heads", 8),
        dropout=cfg.get("dropout", 0.1),
        t_frames=cfg.get("t_frames", 16),
    )

    model = CrashPredictorRGBWithYOLO(
        rgb_base_model=rgb_base,
        yolo_num_feats=inferred_yolo_feats,
        yolo_hidden=cfg.get("yolo_branch_hidden", 128),
        fusion_hidden=cfg.get("fusion_hidden", 256),
    )

    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()
    return model, ckpt


# ═══════════════════════════════════════════════════════════════════════════
#  GradCAM — exact replica of the notebook's working implementation
# ═══════════════════════════════════════════════════════════════════════════

_gradcam_lock = threading.Lock()


class GradCAM:
    """Gradient-weighted Class Activation Mapping.

    Hooks into a target conv layer, captures activations and gradients,
    and produces per-input spatial heatmaps.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self.forward_hook = target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

    def compute(self, frames_tensor, yolo_feats_tensor):
        """Run forward + backward and extract per-frame heatmaps.

        Returns (heatmaps, probability) where heatmaps is a list of
        (H_cam, W_cam) float32 arrays normalized to [0, 1].
        """
        self.model.eval()
        self.model.zero_grad()
        self.gradients = None
        self.activations = None

        # Single fusion forward: gradients flow through the same backbone the
        # hooks are on, and the shared attention layer supplies the weights.
        logits, attn_weights = self.model(frames_tensor, yolo_feats_tensor,
                                          return_attention=True)
        score = torch.sigmoid(logits)
        score.backward()

        grads = self.gradients   # (B*T, 2048, 7, 7)
        acts = self.activations  # (B*T, 2048, 7, 7)

        # GradCAM: global-average-pool gradients → channel weights → weighted sum
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (B*T, 2048, 1, 1)
        cam = (weights * acts).sum(dim=1)                # (B*T, H, W)
        cam = F.relu(cam)

        heatmaps = []
        for i in range(cam.shape[0]):
            c = cam[i].cpu().numpy()
            c_min, c_max = c.min(), c.max()
            c = (c - c_min) / (c_max - c_min + 1e-8)
            heatmaps.append(c)

        prob = float(score.item())
        return heatmaps, prob, attn_weights


def overlay_heatmap(pil_frame, heatmap, alpha=0.5):
    """Overlay jet-colored heatmap onto a PIL image using OpenCV (matches notebook)."""
    frame_np = np.array(pil_frame.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlaid = (alpha * heatmap_colored + (1 - alpha) * frame_np).astype(np.uint8)
    return Image.fromarray(overlaid)


def pil_to_base64(img, fmt="JPEG", quality=85):
    """Encode PIL Image to base64 string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def jet_colormap(gray):
    """Convert (H, W) float array in [0,1] to (H, W, 3) uint8 jet colormap."""
    r = np.clip(1.5 - np.abs(gray * 4.0 - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(gray * 4.0 - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(gray * 4.0 - 1.0), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def compute_gradcam(model, frames_tensor, yolo_tensor, original_images, device='cpu'):
    """
    Compute GradCAM heatmaps for each of the T sampled frames.

    Uses the exact same approach as the notebook: hook on model.backbone.layer4,
    full forward pass, sigmoid(logits).backward().

    Returns dict with gradcam_frames, composite_b64, attention_weights, crash_probability.
    """
    with _gradcam_lock:
        frames = frames_tensor.clone().to(device)
        yolo = yolo_tensor.clone().to(device)

        # Enable gradients for this computation
        with torch.enable_grad():
            gradcam = GradCAM(model, target_layer=model.backbone.layer4)
            try:
                heatmaps, prob, attn_w = gradcam.compute(frames, yolo)
            finally:
                gradcam.remove()
                model.zero_grad()

        T = len(heatmaps)
        attn = attn_w.squeeze(0).detach().cpu().numpy().tolist()

        # Build per-frame results
        results = []
        all_heatmaps = []

        for i in range(T):
            cam_np = heatmaps[i]
            all_heatmaps.append(cam_np)

            orig_img = original_images[i] if i < len(original_images) else original_images[-1]
            overlay_img = overlay_heatmap(orig_img, cam_np)

            # Standalone heatmap image
            heatmap_resized = cv2.resize(cam_np, (224, 224))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            heatmap_img = Image.fromarray(heatmap_colored)

            results.append({
                "frame_index": i,
                "overlay_b64": pil_to_base64(overlay_img),
                "heatmap_b64": pil_to_base64(heatmap_img),
                "intensity": round(float(cam_np.mean()), 4),
            })

        # Composite: average heatmap of top-4 attention frames
        top_indices = sorted(range(T), key=lambda j: attn[j], reverse=True)[:4]
        composite = np.mean([all_heatmaps[j] for j in top_indices], axis=0)
        c_min, c_max = composite.min(), composite.max()
        composite = (composite - c_min) / (c_max - c_min + 1e-8)

        composite_img = overlay_heatmap(original_images[0], composite, alpha=0.5)

        return {
            "gradcam_frames": results,
            "composite_b64": pil_to_base64(composite_img),
            "attention_weights": attn,
            "crash_probability": round(prob, 4),
        }


# ═══════════════════════════════════════════════════════════════════════════
#  Feature Importance (Gradient × Input Attribution)
# ═══════════════════════════════════════════════════════════════════════════

def compute_feature_importance(model, frames_tensor, yolo_tensor, yolo_cols, device='cpu'):
    """Compute gradient × input attribution for each YOLO feature."""
    with _gradcam_lock:
        model.eval()
        model.zero_grad()

        frames = frames_tensor.clone().to(device)
        yolo = yolo_tensor.clone().to(device).requires_grad_(True)

        with torch.enable_grad():
            logits = model(frames, yolo)
            score = torch.sigmoid(logits)
            score.backward()

        grad = yolo.grad.squeeze(0).cpu().numpy()
        vals = yolo_tensor.squeeze(0).cpu().numpy()
        importance = grad * vals

        model.zero_grad()

    result = {}
    for i, col in enumerate(yolo_cols):
        result[col] = {
            "importance": round(float(importance[i]), 6),
            "gradient": round(float(grad[i]), 6),
            "value": round(float(vals[i]), 4),
            "direction": "crash" if importance[i] > 0 else "safe",
        }

    sorted_items = sorted(result.items(), key=lambda x: abs(x[1]["importance"]), reverse=True)
    top_positive = [{"name": k, **v} for k, v in sorted_items if v["direction"] == "crash"][:5]
    top_negative = [{"name": k, **v} for k, v in sorted_items if v["direction"] == "safe"][:5]

    return {
        "feature_importance": result,
        "top_positive": top_positive,
        "top_negative": top_negative,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Risk Timeline (Progressive Accumulation)
# ═══════════════════════════════════════════════════════════════════════════

def compute_risk_timeline(model, frames_tensor, yolo_tensor, attention_weights,
                          crash_prob, device='cpu'):
    """Compute per-frame risk timeline via progressive accumulation."""
    T = frames_tensor.shape[1]
    attn = attention_weights

    # Attention-weighted risk (instant)
    attention_risk = [round(a * crash_prob, 4) for a in attn]

    # Progressive accumulation: run model with frames[0:k] padded to T
    progressive_risk = []
    with _gradcam_lock:
        model.eval()
        with torch.no_grad():
            for k in range(1, T + 1):
                partial = frames_tensor[:, :k, ...]
                if k < T:
                    pad = frames_tensor[:, k-1:k, ...].expand(-1, T - k, -1, -1, -1)
                    partial = torch.cat([partial, pad], dim=1)
                partial = partial.to(device)
                logits = model(partial, yolo_tensor.to(device))
                p = torch.sigmoid(logits).item()
                progressive_risk.append(round(p, 4))

    peak_idx = int(np.argmax(progressive_risk))
    threshold = 0.5
    onset_idx = None
    for i, r in enumerate(progressive_risk):
        if r >= threshold:
            onset_idx = i
            break

    return {
        "timeline": [
            {
                "frame_index": i,
                "attention_risk": attention_risk[i],
                "progressive_risk": progressive_risk[i],
                "attention_weight": round(attn[i], 4),
            }
            for i in range(T)
        ],
        "peak_frame": peak_idx,
        "peak_risk": progressive_risk[peak_idx],
        "risk_onset_frame": onset_idx,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Occlusion Sensitivity Maps (Perturbation-based XAI)
# ═══════════════════════════════════════════════════════════════════════════

def _partial_forward(model, conv_pooled_all, yolo, device):
    """Run the lightweight part of the model (proj → transformer → attention →
    fusion) given pre-computed CNN features.  conv_pooled_all: (B, T, Cb)."""
    frame_feats = model.frame_proj(conv_pooled_all)
    enc = model.transformer(frame_feats)
    attn_logits = model.attention_vector(enc).squeeze(-1)
    attn_weights = F.softmax(attn_logits, dim=-1)
    clip_embed = torch.sum(enc * attn_weights.unsqueeze(-1), dim=1)
    y_embed = model.yolo_branch(yolo)
    fused = torch.cat([clip_embed, y_embed], dim=-1)
    logits = model.fusion_head(fused).squeeze(-1)
    return logits


def compute_occlusion_sensitivity(model, frames_tensor, yolo_tensor,
                                  frame_indices=None, patch_size=32, stride=32,
                                  device='cpu'):
    """Compute occlusion sensitivity maps for selected frames.

    Optimised version: pre-computes backbone features for all unoccluded
    frames so that only ONE frame is re-run through the CNN per patch
    position, making it ~16× faster than the naive approach.

    Args:
        model: The fusion model.
        frames_tensor: (1, T, 3, H, W) tensor.
        yolo_tensor:   (1, F) tensor.
        frame_indices: Which of the T frames to analyse (default: top-3 by
                       attention).
        patch_size: Side length of the occluding square (pixels).
        stride:     Step between patch positions.
        device:     'cpu' or 'cuda'.

    Returns:
        dict with per-frame sensitivity maps and metadata.
    """
    with _gradcam_lock:
        model.eval()
        frames = frames_tensor.clone().to(device)
        yolo = yolo_tensor.clone().to(device)

        B, T, C, H, W = frames.shape  # (1, T, 3, 224, 224)

        # ── Pre-compute backbone features for ALL frames (once) ──────────
        with torch.no_grad():
            all_pixels = frames.view(B * T, C, H, W)               # (T, 3, 224, 224)
            all_conv = model.backbone(all_pixels)                   # (T, Cb, Hc, Wc)
            Cb = all_conv.shape[1]
            all_pooled = F.adaptive_avg_pool2d(all_conv, (1, 1))    # (T, Cb, 1, 1)
            all_pooled = all_pooled.view(B, T, Cb)                  # (1, T, Cb)

        # Baseline probability using pre-computed features
        with torch.no_grad():
            base_logits = _partial_forward(model, all_pooled, yolo, device)
            base_prob = float(torch.sigmoid(base_logits).item())

        # Default: analyse top-3 attention frames
        if frame_indices is None:
            with torch.no_grad():
                logits, attn_w = model(frames, yolo, return_attention=True)
            attn = attn_w.squeeze(0).detach().cpu().numpy()
            frame_indices = sorted(
                range(T), key=lambda i: attn[i], reverse=True
            )[:3]

        # Grid positions
        positions_y = list(range(0, H - patch_size + 1, stride))
        positions_x = list(range(0, W - patch_size + 1, stride))
        grid_h = len(positions_y)
        grid_w = len(positions_x)

        occluder = torch.zeros(3, patch_size, patch_size, device=device)

        frame_results = []

        for fi in frame_indices:
            sensitivity_map = np.zeros((grid_h, grid_w), dtype=np.float32)

            for gy, py in enumerate(positions_y):
                # Build a batch of occluded versions of frame fi only
                frame_batch = frames[0, fi].unsqueeze(0).expand(grid_w, -1, -1, -1).clone()
                for gx, px in enumerate(positions_x):
                    frame_batch[gx, :, py:py + patch_size, px:px + patch_size] = occluder

                with torch.no_grad():
                    # Run backbone ONLY on the occluded frame (not all 16)
                    occ_conv = model.backbone(frame_batch)                     # (grid_w, Cb, Hc, Wc)
                    occ_pooled = F.adaptive_avg_pool2d(occ_conv, (1, 1))       # (grid_w, Cb, 1, 1)
                    occ_pooled = occ_pooled.view(grid_w, Cb)                   # (grid_w, Cb)

                    # Reassemble: replace frame fi's features with occluded version
                    pooled_batch = all_pooled.expand(grid_w, T, Cb).clone()    # (grid_w, T, Cb)
                    pooled_batch[:, fi, :] = occ_pooled

                    yolo_batch = yolo.expand(grid_w, -1)
                    logits_batch = _partial_forward(model, pooled_batch, yolo_batch, device)
                    probs_batch = torch.sigmoid(logits_batch).cpu().numpy()

                for gx in range(grid_w):
                    sensitivity_map[gy, gx] = base_prob - float(probs_batch[gx])

            # Normalise to [0, 1]
            s_min, s_max = sensitivity_map.min(), sensitivity_map.max()
            if s_max - s_min > 1e-8:
                norm_map = (sensitivity_map - s_min) / (s_max - s_min)
            else:
                norm_map = np.zeros_like(sensitivity_map)

            # Up-sample to 224×224
            hires = cv2.resize(norm_map, (W, H), interpolation=cv2.INTER_LINEAR)

            # Build overlay image
            frame_img_np = frames[0, fi].cpu().permute(1, 2, 0).numpy()
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            frame_img_np = np.clip(frame_img_np * std + mean, 0, 1)
            frame_img_np = (frame_img_np * 255).astype(np.uint8)

            heatmap_colored = cv2.applyColorMap(
                np.uint8(255 * hires), cv2.COLORMAP_JET
            )
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

            overlay = (0.5 * heatmap_colored + 0.5 * frame_img_np).astype(np.uint8)
            overlay_img = Image.fromarray(overlay)
            heatmap_img = Image.fromarray(heatmap_colored)

            peak_gy, peak_gx = np.unravel_index(
                np.argmax(sensitivity_map), sensitivity_map.shape
            )
            peak_y_frac = positions_y[peak_gy] / H
            peak_x_frac = positions_x[peak_gx] / W

            mean_sensitivity = float(np.mean(sensitivity_map))

            frame_results.append({
                "frame_index": fi,
                "overlay_b64": pil_to_base64(overlay_img),
                "heatmap_b64": pil_to_base64(heatmap_img),
                "sensitivity_grid": sensitivity_map.tolist(),
                "grid_size": [grid_h, grid_w],
                "mean_sensitivity": round(mean_sensitivity, 6),
                "peak_sensitivity": round(float(sensitivity_map.max()), 6),
                "peak_location": {
                    "x": round(peak_x_frac, 3),
                    "y": round(peak_y_frac, 3),
                },
            })

        frame_results.sort(key=lambda f: f["peak_sensitivity"], reverse=True)

        return {
            "base_probability": round(base_prob, 4),
            "patch_size": patch_size,
            "stride": stride,
            "image_size": [H, W],
            "frames_analysed": len(frame_results),
            "frame_results": frame_results,
        }
