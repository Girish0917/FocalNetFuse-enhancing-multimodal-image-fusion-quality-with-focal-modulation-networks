import os
import sys
import glob
import argparse
import numpy as np
import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.Evaluator import Evaluator


def evaluate_folder(fused_dir, test_dir):
    fused_files = sorted(glob.glob(os.path.join(fused_dir, "*_fused.png")))
    if not fused_files:
        print(f"[ERROR] No *_fused.png images found in: {fused_dir}")
        return

    results = []

    print("\n" + "=" * 90)
    print("                     FocalNetFuse Evaluation Benchmark")
    print("=" * 90)
    print(f"{'Image Pair':<24} | {'EN':<6} | {'SD':<6} | {'SF':<6} | {'AG':<6} | {'MI':<6} | {'PSNR (dB)':<10} | {'CC':<6}")
    print("-" * 90)

    for fused_path in fused_files:
        name = os.path.basename(fused_path).replace("_fused.png", "")
        vis_path = os.path.join(test_dir, f"{name}_vis.png")
        ir_path = os.path.join(test_dir, f"{name}_ir.png")

        if not os.path.exists(vis_path) or not os.path.exists(ir_path):
            continue

        fused_img = cv2.imread(fused_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        vis_img = cv2.imread(vis_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        ir_img = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE).astype(np.float64)

        if vis_img.shape != fused_img.shape:
            vis_img = cv2.resize(vis_img, (fused_img.shape[1], fused_img.shape[0]))
        if ir_img.shape != fused_img.shape:
            ir_img = cv2.resize(ir_img, (fused_img.shape[1], fused_img.shape[0]))

        en = Evaluator.EN(fused_img)
        sd = Evaluator.SD(fused_img)
        sf = Evaluator.SF(fused_img)
        ag = Evaluator.AG(fused_img)
        mi = Evaluator.MI(fused_img, vis_img, ir_img)
        psnr = Evaluator.PSNR(fused_img, vis_img, ir_img)
        cc = Evaluator.CC(fused_img, vis_img, ir_img)

        results.append({
            'name': name,
            'EN': en, 'SD': sd, 'SF': sf, 'AG': ag, 'MI': mi, 'PSNR': psnr, 'CC': cc
        })

        print(f"{name:<24} | {en:<6.2f} | {sd:<6.2f} | {sf:<6.2f} | {ag:<6.2f} | {mi:<6.2f} | {psnr:<10.2f} | {cc:<6.3f}")

    if results:
        print("-" * 90)
        avg_en = np.mean([r['EN'] for r in results])
        avg_sd = np.mean([r['SD'] for r in results])
        avg_sf = np.mean([r['SF'] for r in results])
        avg_ag = np.mean([r['AG'] for r in results])
        avg_mi = np.mean([r['MI'] for r in results])
        avg_psnr = np.mean([r['PSNR'] for r in results])
        avg_cc = np.mean([r['CC'] for r in results])
        print(f"{'AVERAGE (MEAN)':<24} | {avg_en:<6.2f} | {avg_sd:<6.2f} | {avg_sf:<6.2f} | {avg_ag:<6.2f} | {avg_mi:<6.2f} | {avg_psnr:<10.2f} | {avg_cc:<6.3f}")
        print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Image Fusion Metrics")
    parser.add_argument("--fused_dir", type=str, default="results", help="Directory with fused images")
    parser.add_argument("--test_dir", type=str, default="../test_samples", help="Directory with source test images")
    args = parser.parse_args()

    evaluate_folder(args.fused_dir, args.test_dir)
