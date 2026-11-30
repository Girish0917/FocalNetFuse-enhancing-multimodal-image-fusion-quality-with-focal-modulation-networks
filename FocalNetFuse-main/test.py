import os
import sys
import glob
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn

# Add current and parent dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
from utils.Evaluator import Evaluator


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


def fuse_pair(models, vis_path, ir_path, output_dir=None, prefix="fused"):
    device = models['device']
    encoder = models['encoder']
    decoder = models['decoder']
    base_fuse = models['base_fuse']
    detail_fuse = models['detail_fuse']

    # Read images
    vis_bgr = cv2.imread(vis_path)
    ir_gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    if vis_bgr is None or ir_gray is None:
        raise ValueError(f"Could not read image: {vis_path} or {ir_path}")

    # Ensure same height and width
    H, W = ir_gray.shape[:2]
    if vis_bgr.shape[:2] != (H, W):
        vis_bgr = cv2.resize(vis_bgr, (W, H))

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

    # Tensors [1, 1, H, W] in [0, 1]
    tensor_vis = torch.from_numpy(vis_y).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
    tensor_ir = torch.from_numpy(ir_gray).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        # Encode
        feat_V_B, feat_V_D, _ = encoder(tensor_vis)
        feat_I_B, feat_I_D, _ = encoder(tensor_ir)

        # Fuse
        feat_F_B = base_fuse(feat_I_B + feat_V_B)
        feat_F_D = detail_fuse(feat_I_D + feat_V_D)

        # Decode
        fused_tensor, _ = decoder(None, feat_F_B, feat_F_D)
        fused_y = fused_tensor.squeeze().cpu().numpy()
        fused_y = np.clip(fused_y * 255.0, 0, 255).astype(np.uint8)

    # Reconstruct final fused image
    if is_color and cr is not None and cb is not None:
        fused_ycrcb = np.stack([fused_y, cr, cb], axis=-1)
        fused_bgr = cv2.cvtColor(fused_ycrcb, cv2.COLOR_YCrCb2BGR)
        fused_gray = fused_y
    else:
        fused_bgr = cv2.cvtColor(fused_y, cv2.COLOR_GRAY2BGR)
        fused_gray = fused_y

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

    # Save outputs if output_dir specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fused_file = os.path.join(output_dir, f"{prefix}_fused.png")
        base_file = os.path.join(output_dir, f"{prefix}_feat_base.png")
        detail_file = os.path.join(output_dir, f"{prefix}_feat_detail.png")

        cv2.imwrite(fused_file, fused_bgr)
        cv2.imwrite(base_file, base_feat_vis)
        cv2.imwrite(detail_file, detail_feat_vis)

    return {
        'fused_bgr': fused_bgr,
        'fused_gray': fused_gray,
        'base_feat': base_feat_vis,
        'detail_feat': detail_feat_vis,
        'metrics': metrics
    }


from inference import fuse_pair, load_model


def main():
    parser = argparse.ArgumentParser(description="FocalNetFuse Test & Inference")
    parser.add_argument("--test_dir", type=str, default="../test_samples", help="Directory containing test pairs")
    parser.add_argument("--model_path", type=str, default="models/FocalNetFuse_latest.pth", help="Checkpoint path")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--no-align", action="store_true", help="Disable ECC visible-to-infrared alignment")
    parser.add_argument("--denoise", action="store_true", help="Apply bilateral input denoising")
    parser.add_argument("--no-low-light-enhancement", action="store_true", help="Disable automatic visible low-light enhancement")
    parser.add_argument("--detect", action="store_true", help="Run pretrained COCO object detection and task guidance")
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
        res = fuse_pair(
            models,
            vis_path,
            ir_path,
            output_dir=args.output_dir,
            prefix=base_name,
            align=not args.no_align,
            denoise=args.denoise,
            enhance_low_light_inputs=not args.no_low_light_enhancement,
            detect=args.detect
        )
        m = res['metrics']
        m['pair'] = base_name
        all_metrics.append(m)

        weights = res['adaptive_weights']
        print(f"    EN: {m['EN']:.3f} | MI: {m['MI']:.3f} | Qabf: {m['Qabf']:.3f} | "
              f"VIS: {weights['visible']:.1%} | IR: {weights['infrared']:.1%} | "
              f"Align: {res['alignment']['applied']} | Detections: {m['detection_count']} | "
              f"Latency: {m['inference_ms']:.0f} ms")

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
