import os
import cv2
import numpy as np

def create_sample_datasets():
    # Directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    focal_dir = os.path.join(base_dir, "FocalNetFuse-main")
    train_ir_dir = os.path.join(focal_dir, "MSRS_train", "ir")
    train_vi_dir = os.path.join(focal_dir, "MSRS_train", "vi")
    test_dir = os.path.join(base_dir, "test_samples")
    os.makedirs(train_ir_dir, exist_ok=True)
    os.makedirs(train_vi_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(os.path.join(focal_dir, "data"), exist_ok=True)

    H, W = 256, 256

    def generate_night_street():
        vis = np.zeros((H, W, 3), dtype=np.uint8)
        vis[:140, :] = [20, 22, 35]
        vis[140:, :] = [45, 45, 50]
        cv2.rectangle(vis, (20, 40), (80, 140), (40, 42, 60), -1)
        cv2.rectangle(vis, (110, 20), (190, 140), (35, 38, 55), -1)
        for wy in range(50, 130, 25):
            for wx in range(30, 75, 20):
                vis[wy:wy+12, wx:wx+12] = [180, 220, 255]
        cv2.circle(vis, (220, 60), 12, (220, 245, 255), -1)
        for r in range(12, 40, 4):
            cv2.circle(vis, (220, 60), r, (100, 120, 140), 1)
        for x in range(10, W, 40):
            cv2.line(vis, (x, 200), (x+25, 200), (40, 200, 230), 3)
        cv2.ellipse(vis, (220, 140), (25, 45), 0, 0, 360, (30, 70, 40), -1)

        ir = np.zeros((H, W), dtype=np.uint8)
        ir[:] = 40
        cv2.ellipse(ir, (95, 175), (10, 22), 0, 0, 360, 240, -1)
        cv2.circle(ir, (95, 145), 8, 250, -1)
        cv2.line(ir, (90, 195), (86, 230), 220, 4)
        cv2.line(ir, (100, 195), (104, 230), 220, 4)
        cv2.rectangle(ir, (140, 170), (215, 215), 160, -1)
        cv2.rectangle(ir, (185, 175), (210, 205), 255, -1)
        cv2.circle(ir, (155, 215), 10, 210, -1)
        cv2.circle(ir, (200, 215), 10, 210, -1)
        cv2.circle(ir, (220, 60), 10, 230, -1)
        return vis, ir

    def generate_pedestrian_scene():
        vis = np.zeros((H, W, 3), dtype=np.uint8)
        vis[:130, :] = [30, 35, 45]
        vis[130:, :] = [60, 62, 65]
        for x in range(30, 230, 30):
            cv2.rectangle(vis, (x, 150), (x+18, 220), (220, 220, 220), -1)
        cv2.rectangle(vis, (30, 120), (70, 145), (180, 50, 40), -1)
        cv2.rectangle(vis, (210, 100), (214, 150), (120, 120, 120), -1)
        cv2.circle(vis, (212, 95), 12, (50, 60, 220), -1)

        ir = np.zeros((H, W), dtype=np.uint8)
        ir[:] = 50
        for px, py in [(80, 160), (140, 155)]:
            cv2.circle(ir, (px, py - 25), 7, 245, -1)
            cv2.ellipse(ir, (px, py), (9, 20), 0, 0, 360, 235, -1)
            cv2.line(ir, (px - 4, py + 18), (px - 7, py + 45), 210, 3)
            cv2.line(ir, (px + 4, py + 18), (px + 7, py + 45), 210, 3)
        cv2.rectangle(ir, (35, 125), (65, 143), 200, -1)
        return vis, ir

    def generate_medical_brain():
        mri = np.zeros((H, W), dtype=np.uint8)
        center = (128, 128)
        cv2.ellipse(mri, center, (85, 105), 0, 0, 360, 120, -1)
        for ang in range(0, 360, 20):
            rad = np.deg2rad(ang)
            x1 = int(128 + 65 * np.cos(rad))
            y1 = int(128 + 80 * np.sin(rad))
            cv2.line(mri, center, (x1, y1), 80, 2)
        cv2.ellipse(mri, (115, 125), (10, 28), 15, 0, 360, 30, -1)
        cv2.ellipse(mri, (141, 125), (10, 28), -15, 0, 360, 30, -1)
        cv2.ellipse(mri, center, (83, 103), 0, 0, 360, 175, 4)

        ct = np.zeros((H, W), dtype=np.uint8)
        cv2.ellipse(ct, center, (88, 108), 0, 0, 360, 250, 7)
        cv2.ellipse(ct, center, (83, 103), 0, 0, 360, 85, -1)
        cv2.ellipse(ct, (115, 125), (9, 25), 15, 0, 360, 25, -1)
        cv2.ellipse(ct, (141, 125), (9, 25), -15, 0, 360, 25, -1)
        cv2.circle(ct, (155, 100), 5, 245, -1)

        vis_med = cv2.cvtColor(mri, cv2.COLOR_GRAY2BGR)
        return vis_med, ct

    def generate_vehicle_surveillance():
        vis = np.zeros((H, W, 3), dtype=np.uint8)
        vis[:100, :] = [30, 30, 40]
        vis[100:, :] = [70, 70, 75]
        for x in range(0, W, 20):
            cv2.line(vis, (x, 110), (x+10, 130), (200, 200, 50), 3)
        cv2.rectangle(vis, (160, 70), (240, 150), (140, 130, 120), -1)
        cv2.rectangle(vis, (180, 90), (210, 120), (230, 240, 255), -1)

        ir = np.zeros((H, W), dtype=np.uint8)
        ir[:] = 45
        cv2.rectangle(ir, (50, 130), (140, 185), 150, -1)
        cv2.rectangle(ir, (100, 135), (135, 175), 255, -1)
        cv2.circle(ir, (70, 185), 12, 220, -1)
        cv2.circle(ir, (125, 185), 12, 220, -1)
        cv2.circle(ir, (195, 100), 7, 240, -1)
        cv2.ellipse(ir, (195, 125), (8, 16), 0, 0, 360, 220, -1)
        return vis, ir

    generators = [
        ("01_night_street", generate_night_street),
        ("02_pedestrian_crossing", generate_pedestrian_scene),
        ("03_medical_brain_mri_ct", generate_medical_brain),
        ("04_vehicle_surveillance", generate_vehicle_surveillance),
    ]

    for name, gen in generators:
        vis, ir = gen()
        cv2.imwrite(os.path.join(test_dir, f"{name}_vis.png"), vis)
        cv2.imwrite(os.path.join(test_dir, f"{name}_ir.png"), ir)
        print(f"Created test pair: {name}")

    train_count = 16
    for idx in range(train_count):
        gen = generators[idx % len(generators)][1]
        vis, ir = gen()
        noise = np.random.normal(0, 3, ir.shape).astype(np.int16)
        ir_var = np.clip(ir.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(train_ir_dir, f"{idx:04d}.png"), ir_var)
        cv2.imwrite(os.path.join(train_vi_dir, f"{idx:04d}.png"), vis)

    print(f"Created {train_count} training pairs in {train_ir_dir} and {train_vi_dir}")

if __name__ == "__main__":
    create_sample_datasets()
