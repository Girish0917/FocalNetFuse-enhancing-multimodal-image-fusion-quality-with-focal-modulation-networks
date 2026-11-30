import os
import sys
import glob
import argparse
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

# Add current and parent dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
from utils.Evaluator import Evaluator

_DETECTOR = None
_DETECTOR_LABELS = None
_CUSTOM_DETECTOR_ACTIVE = False

_VALID_TARGET_CLASSES = {
    'person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck',
    'traffic light', 'stop sign', 'fire hydrant', 'skateboard', 'surfboard',
    'sports ball', 'bench', 'umbrella', 'chair', 'dog', 'cat'
}


def _class_priority(label):
    label_lower = label.lower()
    if label_lower in {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck'}:
        return 4
    if label_lower in {'traffic light', 'stop sign', 'fire hydrant'}:
        return 3
    if label_lower in {'dog', 'cat', 'bench', 'umbrella', 'chair'}:
        return 2
    return 1


def _non_maximum_suppression(detections, iou_threshold=0.35):
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: d['score'], reverse=True)
    kept = []

    for current in ordered:
        box = current['box']
        x1, y1, x2, y2 = box
        area_current = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area_current <= 0:
            continue

        suppressed = False
        for kept_item in kept:
            x1_k, y1_k, x2_k, y2_k = kept_item['box']
            inter_x1 = max(x1, x1_k)
            inter_y1 = max(y1, y1_k)
            inter_x2 = min(x2, x2_k)
            inter_y2 = min(y2, y2_k)
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            if inter_area <= 0:
                continue

            if kept_item['label'] != current['label']:
                continue

            union_area = max(1.0, area_current + max(0.0, (x2_k - x1_k) * (y2_k - y1_k)) - inter_area)
            iou = inter_area / union_area
            if iou >= iou_threshold:
                suppressed = True
                break

        if not suppressed:
            kept.append(current)

    return kept


def _score_threshold_for_label(label):
    label_lower = label.lower()
    if label_lower in {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck'}:
        return 0.22
    if label_lower in {'traffic light', 'stop sign', 'fire hydrant'}:
        return 0.25
    return 0.35


def _filter_detected_objects(detections, image_h, image_w):
    filtered = []
    for item in detections:
        label = str(item.get('label', '')).strip()
        score = float(item.get('score', 0.0))
        box = item.get('box', [0, 0, 0, 0])
        if len(box) != 4:
            continue

        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(image_w - 1, x1))
        y1 = max(0, min(image_h - 1, y1))
        x2 = max(0, min(image_w, x2))
        y2 = max(0, min(image_h, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        label_lower = label.lower()
        if not _CUSTOM_DETECTOR_ACTIVE and label_lower not in _VALID_TARGET_CLASSES:
            continue
        minimum_score = 0.25 if _CUSTOM_DETECTOR_ACTIVE else _score_threshold_for_label(label_lower)
        if score < minimum_score:
            continue

        area = (x2 - x1) * (y2 - y1)
        min_area = max(0.0006 * image_h * image_w, 120.0)
        if area < min_area:
            continue

        filtered.append({
            'label': label,
            'score': score,
            'box': [x1, y1, x2, y2],
            'priority': _class_priority(label_lower)
        })

    filtered.sort(key=lambda d: (d['priority'], d['score']), reverse=True)
    return _non_maximum_suppression(filtered, iou_threshold=0.35)


def load_model(model_path=None, device="cpu"):
    device = torch.device(device)
    encoder = Restormer_Encoder().to(device)
    decoder = Restormer_Decoder().to(device)
    base_fuse = BaseFeatureExtraction(dim=64, num_heads=8).to(device)
    detail_fuse = DetailFeatureExtraction(num_layers=1).to(device)

    if model_path and os.path.exists(model_path):
        print(f"[INFO] Loading checkpoint from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        encoder.load_state_dict(checkpoint['DIDF_Encoder'])
        decoder.load_state_dict(checkpoint['DIDF_Decoder'])
        base_fuse.load_state_dict(checkpoint['BaseFuseLayer'])
        detail_fuse.load_state_dict(checkpoint['DetailFuseLayer'])
        print("[SUCCESS] Checkpoint loaded successfully!")
    else:
        print("[INFO] No pretrained checkpoint specified or found. Using initialized FocalNetFuse weights.")

    encoder.eval()
    decoder.eval()
    base_fuse.eval()
    detail_fuse.eval()

    return {
        'encoder': encoder,
        'decoder': decoder,
        'base_fuse': base_fuse,
        'detail_fuse': detail_fuse,
        'device': device
    }


def normalize_feature_map(feat):
    # feat: (1, C, H, W)
    feat_np = feat.squeeze(0).mean(dim=0).cpu().numpy()
    feat_np = (feat_np - feat_np.min()) / (feat_np.max() - feat_np.min() + 1e-8)
    feat_uint8 = np.uint8(feat_np * 255)
    return feat_uint8


def _registration_feature(image):
    softened = cv2.GaussianBlur(image, (5, 5), 0).astype(np.float32) / 255.0
    gradient_x = cv2.Sobel(softened, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(softened, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    return cv2.normalize(magnitude, None, 0.0, 1.0, cv2.NORM_MINMAX)


def align_visible_to_infrared(vis_bgr, ir_gray, enabled=True):
    height, width = ir_gray.shape[:2]
    if vis_bgr.shape[:2] != (height, width):
        vis_bgr = cv2.resize(vis_bgr, (width, height), interpolation=cv2.INTER_AREA)

    alignment = {'enabled': bool(enabled), 'applied': False, 'score': None}
    if not enabled or min(height, width) < 32:
        return vis_bgr, alignment

    vis_gray = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        score, warp = cv2.findTransformECC(
            _registration_feature(ir_gray),
            _registration_feature(vis_gray),
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5
        )
        scale = np.linalg.svd(warp[:, :2], compute_uv=False)
        translation_limit = 0.15 * max(height, width)
        valid = (
            np.isfinite(score)
            and score >= 0.2
            and np.all((scale >= 0.8) & (scale <= 1.25))
            and np.linalg.norm(warp[:, 2]) <= translation_limit
        )
        alignment['score'] = float(score)
        if valid:
            vis_bgr = cv2.warpAffine(
                vis_bgr,
                warp,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT
            )
            alignment['applied'] = True
    except cv2.error:
        pass

    return vis_bgr, alignment


def _to_bgr(image):
    if image is None:
        return None
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def prepare_real_world_pair(vis_image, ir_image, max_side=1200):
    vis_bgr = _to_bgr(vis_image)
    if vis_bgr is None:
        raise ValueError("Visible image could not be decoded.")

    if len(ir_image.shape) == 3:
        ir_gray = cv2.cvtColor(ir_image, cv2.COLOR_BGR2GRAY)
        if ir_image.shape[2] == 4:
            ir_gray = cv2.cvtColor(ir_image, cv2.COLOR_BGRA2GRAY)
    else:
        ir_gray = ir_image.astype(np.uint8, copy=False)

    h_vis, w_vis = vis_bgr.shape[:2]
    h_ir, w_ir = ir_gray.shape[:2]
    max_dim = max(h_vis, w_vis, h_ir, w_ir)
    scale = 1.0 if max_dim <= max_side else max_side / float(max_dim)

    if scale < 1.0:
        new_vis = (int(round(w_vis * scale)), int(round(h_vis * scale)))
        new_ir = (int(round(w_ir * scale)), int(round(h_ir * scale)))
        vis_bgr = cv2.resize(vis_bgr, new_vis, interpolation=cv2.INTER_AREA)
        ir_gray = cv2.resize(ir_gray, new_ir, interpolation=cv2.INTER_AREA)

    target_h = max(vis_bgr.shape[0], ir_gray.shape[0])
    target_w = max(vis_bgr.shape[1], ir_gray.shape[1])
    if vis_bgr.shape[:2] != (target_h, target_w):
        padded_vis = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        padded_vis[:vis_bgr.shape[0], :vis_bgr.shape[1]] = vis_bgr
        vis_bgr = padded_vis
    if ir_gray.shape[:2] != (target_h, target_w):
        padded_ir = np.zeros((target_h, target_w), dtype=np.uint8)
        padded_ir[:ir_gray.shape[0], :ir_gray.shape[1]] = ir_gray
        ir_gray = padded_ir

    return vis_bgr, ir_gray


def adaptive_modality_weight_maps(vis_image, ir_image):
    def quality(image):
        normalized = image.astype(np.float32) / 255.0
        laplacian = cv2.Laplacian(normalized, cv2.CV_32F, ksize=3)
        local_laplacian = cv2.medianBlur(laplacian, 5)
        noise = cv2.medianBlur(np.abs(laplacian - local_laplacian), 5) * (1.4826 / np.sqrt(20.0))
        signal = cv2.GaussianBlur(normalized, (5, 5), 1.1)
        mean_small = cv2.GaussianBlur(signal, (7, 7), 0)
        mean_large = cv2.GaussianBlur(signal, (21, 21), 0)
        contrast_small = np.sqrt(np.maximum(
            cv2.GaussianBlur(signal * signal, (7, 7), 0) - mean_small * mean_small,
            0.0
        ))
        contrast_large = np.sqrt(np.maximum(
            cv2.GaussianBlur(signal * signal, (21, 21), 0) - mean_large * mean_large,
            0.0
        ))
        gradient_x = cv2.Sobel(signal, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gradient_y = cv2.Sobel(signal, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        gradient = np.clip(cv2.magnitude(gradient_x, gradient_y), 0.0, 1.0)
        detail = 0.3 * contrast_small + 0.25 * contrast_large + 0.45 * gradient
        return cv2.GaussianBlur(detail / (1.0 + 32.0 * noise), (7, 7), 0)

    vis_quality = quality(vis_image)
    ir_quality = quality(ir_image)
    quality_total = vis_quality + ir_quality
    local_visible = np.divide(
        vis_quality,
        quality_total,
        out=np.full_like(vis_quality, 0.5),
        where=quality_total > 1e-8
    )
    global_visible = float(np.mean(vis_quality) / (np.mean(quality_total) + 1e-8))
    visible = 0.65 * global_visible + 0.35 * local_visible
    visible = np.clip(0.1 + 0.8 * visible, 0.1, 0.9)
    return visible.astype(np.float32), (1.0 - visible).astype(np.float32)


def adaptive_modality_weights(vis_image, ir_image):
    visible_map, infrared_map = adaptive_modality_weight_maps(vis_image, ir_image)
    return {
        'visible': float(np.mean(visible_map)),
        'infrared': float(np.mean(infrared_map))
    }


def enhance_low_light(image):
    if float(np.mean(image)) >= 75.0 or float(np.mean(image < 32)) < 0.6:
        return image, False
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image), True


def detect_objects(image_bgr, score_threshold=0.10):
    global _DETECTOR, _DETECTOR_LABELS, _CUSTOM_DETECTOR_ACTIVE
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large
    )

    if _DETECTOR is None:
        custom_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "detector_custom.pth")
        if os.path.exists(custom_path):
            checkpoint = torch.load(custom_path, map_location="cpu", weights_only=True)
            classes = checkpoint.get("classes", [])
            if not classes:
                raise ValueError(f"Custom detector checkpoint has no classes: {custom_path}")
            _DETECTOR = ssdlite320_mobilenet_v3_large(
                weights=None, weights_backbone=None, num_classes=len(classes) + 1
            )
            _DETECTOR.load_state_dict(checkpoint["model_state"])
            _DETECTOR_LABELS = ["__background__"] + classes
            _CUSTOM_DETECTOR_ACTIVE = True
        else:
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            _DETECTOR = ssdlite320_mobilenet_v3_large(weights=weights).eval()
            _DETECTOR_LABELS = weights.meta['categories']
        _DETECTOR.eval()

    start_time = time.perf_counter()
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image_rgb.copy()).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        result = _DETECTOR([tensor])[0]

    height, width = image_bgr.shape[:2]
    raw_detections = []
    for box, label, score in zip(result['boxes'], result['labels'], result['scores']):
        confidence = float(score)
        if confidence < score_threshold:
            continue
        x1, y1, x2, y2 = box.round().to(torch.int64).tolist()
        raw_detections.append({
            'label': _DETECTOR_LABELS[int(label)],
            'score': confidence,
            'box': [max(0, min(width, x1)), max(0, min(height, y1)),
                    max(0, min(width, x2)), max(0, min(height, y2))]
        })

    filtered = _filter_detected_objects(raw_detections, height, width)
    return filtered, (time.perf_counter() - start_time) * 1000.0


def draw_detections(image_bgr, detections):
    annotated = image_bgr.copy()
    for item in detections:
        x1, y1, x2, y2 = item['box']
        label = f"{item['label']} {item['score']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 180), 2)
        cv2.putText(annotated, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 180), 1, cv2.LINE_AA)
    return annotated


def fuse_pair(models, vis_path, ir_path, output_dir=None, prefix="fused",
              align=True, denoise=False, enhance_low_light_inputs=True, detect=False):
    inference_start = time.perf_counter()
    device = models['device']
    encoder = models['encoder']
    base_fuse = models['base_fuse']
    detail_fuse = models['detail_fuse']

    # Read images
    vis_bgr = cv2.imread(vis_path)
    ir_gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    if vis_bgr is None or ir_gray is None:
        raise ValueError(f"Could not read image: {vis_path} or {ir_path}")

    vis_bgr, ir_gray = prepare_real_world_pair(vis_bgr, ir_gray, max_side=1200)
    H, W = ir_gray.shape[:2]
    vis_bgr, alignment = align_visible_to_infrared(vis_bgr, ir_gray, enabled=align)

    # Detect if visible image is grayscale or color
    is_color = len(vis_bgr.shape) == 3 and not (
        np.array_equal(vis_bgr[:, :, 0], vis_bgr[:, :, 1]) and np.array_equal(vis_bgr[:, :, 1], vis_bgr[:, :, 2])
    )

    if is_color:
        vis_ycrcb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2YCrCb)
        vis_y = vis_ycrcb[:, :, 0]
        cr = vis_ycrcb[:, :, 1]
        cb = vis_ycrcb[:, :, 2]
    else:
        vis_y = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY) if len(vis_bgr.shape) == 3 else vis_bgr
        cr, cb = None, None

    low_light_enhanced = False
    if enhance_low_light_inputs:
        vis_y, low_light_enhanced = enhance_low_light(vis_y)

    if denoise:
        vis_y = cv2.bilateralFilter(vis_y, 5, 18, 18)
        ir_gray = cv2.bilateralFilter(ir_gray, 5, 18, 18)

    vis_weight_map, ir_weight_map = adaptive_modality_weight_maps(vis_y, ir_gray)
    source_detections = {'visible': [], 'infrared': []}
    detector_ms = 0.0
    if detect:
        source_detections['visible'], visible_detector_ms = detect_objects(vis_bgr, score_threshold=0.10)
        infrared_bgr = cv2.cvtColor(ir_gray, cv2.COLOR_GRAY2BGR)
        source_detections['infrared'], infrared_detector_ms = detect_objects(infrared_bgr, score_threshold=0.10)
        detector_ms += visible_detector_ms + infrared_detector_ms

        visible_evidence = np.zeros((H, W), dtype=np.float32)
        infrared_evidence = np.zeros((H, W), dtype=np.float32)
        for detection in source_detections['visible']:
            x1, y1, x2, y2 = detection['box']
            cv2.rectangle(visible_evidence, (x1, y1), (x2, y2), detection['score'], -1)
        for detection in source_detections['infrared']:
            x1, y1, x2, y2 = detection['box']
            cv2.rectangle(infrared_evidence, (x1, y1), (x2, y2), detection['score'], -1)
        evidence_delta = cv2.GaussianBlur(visible_evidence - infrared_evidence, (31, 31), 0)
        vis_weight_map = np.clip(vis_weight_map + 0.15 * evidence_delta, 0.1, 0.9)
        ir_weight_map = 1.0 - vis_weight_map

    # Network inputs use the normalized luminance range used during training.
    tensor_vis = torch.from_numpy(vis_y).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
    tensor_ir = torch.from_numpy(ir_gray).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        feat_V_B, feat_V_D, _ = encoder(tensor_vis)
        feat_I_B, feat_I_D, _ = encoder(tensor_ir)

        feat_F_B = base_fuse(feat_I_B + feat_V_B)
        feat_F_D = detail_fuse(feat_I_D + feat_V_D)
        fused_tensor, _ = models['decoder'](tensor_vis, feat_F_B, feat_F_D)
        fused_y = np.clip(fused_tensor[0, 0].clamp(0.0, 1.0).mul(255.0).cpu().numpy(), 0.0, 255.0).round().astype(np.uint8)

    fused_detections = []
    if detect:
        fused_detections, fused_detector_ms = detect_objects(cv2.cvtColor(fused_y, cv2.COLOR_GRAY2BGR), score_threshold=0.10)
        detector_ms += fused_detector_ms

    # Reconstruct final fused image
    if is_color and cr is not None and cb is not None:
        fused_ycrcb = np.stack([fused_y, cr, cb], axis=-1)
        fused_bgr = cv2.cvtColor(fused_ycrcb, cv2.COLOR_YCrCb2BGR)
        fused_gray = fused_y
    else:
        fused_bgr = cv2.cvtColor(fused_y, cv2.COLOR_GRAY2BGR)
        fused_gray = fused_y

    detections_vis = draw_detections(fused_bgr, fused_detections)
    vis_contribution = cv2.applyColorMap(
        np.uint8(np.clip(vis_weight_map * 255.0, 0, 255)), cv2.COLORMAP_TURBO
    )
    ir_contribution = cv2.applyColorMap(
        np.uint8(np.clip(ir_weight_map * 255.0, 0, 255)), cv2.COLORMAP_TURBO
    )

    # Generate Feature Visualizations
    base_feat_vis = cv2.applyColorMap(normalize_feature_map(feat_F_B), cv2.COLORMAP_VIRIDIS)
    detail_feat_vis = cv2.applyColorMap(normalize_feature_map(feat_F_D), cv2.COLORMAP_MAGMA)

    # Resize feature maps to output size if different
    if base_feat_vis.shape[:2] != (H, W):
        base_feat_vis = cv2.resize(base_feat_vis, (W, H))
        detail_feat_vis = cv2.resize(detail_feat_vis, (W, H))

    # Evaluate metrics
    vis_gray_eval = vis_y.astype(np.float64)
    ir_gray_eval = ir_gray.astype(np.float64)
    fused_gray_eval = fused_gray.astype(np.float64)

    metrics = {}
    try:
        metrics['EN'] = float(Evaluator.EN(fused_gray_eval))
    except Exception as e:
        metrics['EN'] = 0.0
    try:
        metrics['SD'] = float(Evaluator.SD(fused_gray_eval))
    except Exception as e:
        metrics['SD'] = 0.0
    try:
        metrics['SF'] = float(Evaluator.SF(fused_gray_eval))
    except Exception as e:
        metrics['SF'] = 0.0
    try:
        metrics['AG'] = float(Evaluator.AG(fused_gray_eval))
    except Exception as e:
        metrics['AG'] = 0.0
    try:
        metrics['MI'] = float(Evaluator.MI(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['MI'] = 0.0
    try:
        metrics['MSE'] = float(Evaluator.MSE(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['MSE'] = 0.0
    try:
        metrics['CC'] = float(Evaluator.CC(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['CC'] = 0.0
    try:
        metrics['PSNR'] = float(Evaluator.PSNR(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['PSNR'] = 0.0
    try:
        metrics['SCD'] = float(Evaluator.SCD(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['SCD'] = 0.0
    try:
        metrics['VIFF'] = float(Evaluator.VIFF(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['VIFF'] = 0.0
    try:
        metrics['Qabf'] = float(Evaluator.Qabf(fused_gray_eval, vis_gray_eval, ir_gray_eval))
    except Exception as e:
        metrics['Qabf'] = 0.0
    metrics['inference_ms'] = (time.perf_counter() - inference_start) * 1000.0
    metrics['detector_ms'] = detector_ms
    metrics['detection_count'] = len(fused_detections)
    metrics['alignment_score'] = alignment['score'] if alignment['score'] is not None else 0.0
    metrics['alignment_applied'] = int(alignment['applied'])
    metrics['low_light_enhanced'] = int(low_light_enhanced)
    metrics = {
        key: float(value) if np.isfinite(value) else 0.0
        for key, value in metrics.items()
    }

    adaptive_weights = {
        'visible': float(np.mean(vis_weight_map)),
        'infrared': float(np.mean(ir_weight_map))
    }

    # Save outputs if output_dir specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fused_file = os.path.join(output_dir, f"{prefix}_fused.png")
        base_file = os.path.join(output_dir, f"{prefix}_feat_base.png")
        detail_file = os.path.join(output_dir, f"{prefix}_feat_detail.png")
        vis_contribution_file = os.path.join(output_dir, f"{prefix}_contribution_visible.png")
        ir_contribution_file = os.path.join(output_dir, f"{prefix}_contribution_infrared.png")
        detections_file = os.path.join(output_dir, f"{prefix}_detections.png")

        cv2.imwrite(fused_file, fused_bgr)
        cv2.imwrite(base_file, base_feat_vis)
        cv2.imwrite(detail_file, detail_feat_vis)
        cv2.imwrite(vis_contribution_file, vis_contribution)
        cv2.imwrite(ir_contribution_file, ir_contribution)
        cv2.imwrite(detections_file, detections_vis)

    if is_color and cr is not None and cb is not None:
        visible_processed = cv2.cvtColor(np.stack([vis_y, cr, cb], axis=-1), cv2.COLOR_YCrCb2BGR)
    else:
        visible_processed = cv2.cvtColor(vis_y, cv2.COLOR_GRAY2BGR)

    return {
        'fused_bgr': fused_bgr,
        'fused_gray': fused_gray,
        'visible_aligned': visible_processed,
        'base_feat': base_feat_vis,
        'detail_feat': detail_feat_vis,
        'visible_contribution': vis_contribution,
        'infrared_contribution': ir_contribution,
        'detections_img': detections_vis,
        'detections': fused_detections,
        'source_detections': source_detections,
        'alignment': alignment,
        'metrics': metrics,
        'adaptive_weights': adaptive_weights
    }


def main():
    parser = argparse.ArgumentParser(description="FocalNetFuse Test & Inference")
    parser.add_argument("--test_dir", type=str, default="../test_samples", help="Directory containing test pairs")
    parser.add_argument("--model_path", type=str, default="models/FocalNetFuse_latest.pth", help="Checkpoint path")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    models = load_model(args.model_path, device=args.device)

    # Locate test pairs
    test_dir = os.path.abspath(args.test_dir)
    vis_files = sorted(glob.glob(os.path.join(test_dir, "*_vis.png")))
    if not vis_files:
        vis_files = sorted(glob.glob(os.path.join("test_samples", "*_vis.png")))

    print(f"\n========================================================")
    print(f"        FocalNetFuse Multimodal Image Fusion            ")
    print(f"========================================================")
    print(f"Found {len(vis_files)} test pairs in: {test_dir}\n")

    all_metrics = []

    for vis_path in vis_files:
        base_name = os.path.basename(vis_path).replace("_vis.png", "")
        ir_path = vis_path.replace("_vis.png", "_ir.png")
        if not os.path.exists(ir_path):
            print(f"[SKIP] Missing IR pair for: {vis_path}")
            continue

        print(f"--> Processing: {base_name} ...")
        res = fuse_pair(models, vis_path, ir_path, output_dir=args.output_dir, prefix=base_name)
        m = res['metrics']
        m['pair'] = base_name
        all_metrics.append(m)

        print(f"    EN: {m['EN']:.3f} | SD: {m['SD']:.3f} | SF: {m['SF']:.3f} | AG: {m['AG']:.3f} | MI: {m['MI']:.3f} | PSNR: {m['PSNR']:.2f}dB | CC: {m['CC']:.3f}")

    # Print summary table
    if all_metrics:
        print("\n" + "=" * 80)
        print(f"{'Test Pair':<26} | {'EN':<6} | {'SD':<6} | {'SF':<6} | {'AG':<6} | {'MI':<6} | {'PSNR':<6} | {'CC':<6}")
        print("-" * 80)
        for m in all_metrics:
            print(f"{m['pair']:<26} | {m['EN']:<6.2f} | {m['SD']:<6.2f} | {m['SF']:<6.2f} | {m['AG']:<6.2f} | {m['MI']:<6.2f} | {m['PSNR']:<6.2f} | {m['CC']:<6.3f}")
        print("=" * 80)
        print(f"[SUCCESS] All fused images and feature maps saved to: {os.path.abspath(args.output_dir)}\n")


if __name__ == "__main__":
    main()
