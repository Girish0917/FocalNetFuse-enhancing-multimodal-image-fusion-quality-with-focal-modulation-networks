"""
Quick training wrapper that redirects sys.stdout properly and 
adds newlines so progress is visible in log files.
"""
import sys
import os

# Force line-buffered output
sys.stdout.reconfigure(line_buffering=True)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['PYTHONUNBUFFERED'] = '1'

# Add FocalNetFuse-main to path (we run this from project root)
FOCALNET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'FocalNetFuse-main')
os.chdir(FOCALNET_DIR)
sys.path.insert(0, FOCALNET_DIR)

import time
import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
from utils.dataset import H5Dataset
from utils.loss import Fusionloss, cc
import kornia

# ─── Config ────────────────────────────────────────────
num_epochs    = 5
epoch_gap     = 2     # Phase I: reconstruction only
batch_size    = 4
lr            = 1e-4
data_path     = "data/MSRS_train_imgsize_128_stride_200.h5"
save_dir      = os.path.join(FOCALNET_DIR, '..', 'models')
os.makedirs(save_dir, exist_ok=True)

device = torch.device('cpu')
print(f"[INFO] Device: {device}")
print(f"[INFO] Epochs: {num_epochs}  (Phase I gap: {epoch_gap})")
print(f"[INFO] Data: {data_path}")

# ─── Dataset ───────────────────────────────────────────
if not os.path.exists(data_path):
    print(f"[ERROR] Dataset not found: {data_path}")
    sys.exit(1)

dataset    = H5Dataset(data_path)
trainloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
print(f"[INFO] Loaded {len(dataset)} patches, {len(trainloader)} batches/epoch")

# ─── Models ────────────────────────────────────────────
print("[INFO] Building model...")
DIDF_Encoder     = Restormer_Encoder().to(device)
DIDF_Decoder     = Restormer_Decoder().to(device)
BaseFuseLayer    = BaseFeatureExtraction(dim=64, num_heads=8).to(device)
DetailFuseLayer  = DetailFeatureExtraction(num_layers=1).to(device)
criteria_fusion  = Fusionloss().to(device)

# Try loading existing checkpoint
ckpt_path = os.path.join(save_dir, 'FocalNetFuse_latest.pth')
if os.path.exists(ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        DIDF_Encoder.load_state_dict(ckpt['DIDF_Encoder'])
        DIDF_Decoder.load_state_dict(ckpt['DIDF_Decoder'])
        BaseFuseLayer.load_state_dict(ckpt['BaseFuseLayer'])
        DetailFuseLayer.load_state_dict(ckpt['DetailFuseLayer'])
        print(f"[OK] Loaded checkpoint: {ckpt_path}")
    except Exception as e:
        print(f"[WARN] Could not load checkpoint: {e}. Starting fresh.")
else:
    print("[INFO] No checkpoint found. Starting from scratch.")

# ─── Optimizers ────────────────────────────────────────
opt1 = torch.optim.Adam(DIDF_Encoder.parameters(),    lr=lr)
opt2 = torch.optim.Adam(DIDF_Decoder.parameters(),    lr=lr)
opt3 = torch.optim.Adam(BaseFuseLayer.parameters(),   lr=lr)
opt4 = torch.optim.Adam(DetailFuseLayer.parameters(), lr=lr)

MSELoss   = nn.MSELoss()
L1Loss    = nn.L1Loss()
Loss_ssim = kornia.losses.SSIMLoss(11, reduction='mean') if hasattr(kornia.losses, 'SSIMLoss') else kornia.losses.SSIM(11, reduction='mean')

clip_val  = 0.01

# ─── Training Loop ─────────────────────────────────────
print("=" * 60)
print("  TRAINING FocalNetFuse")
print("=" * 60)

for epoch in range(num_epochs):
    phase = "I (Reconstruct)" if epoch < epoch_gap else "II (Fuse)"
    epoch_loss = 0.0
    t0 = time.time()

    for i, (data_VIS, data_IR) in enumerate(trainloader):
        data_VIS = data_VIS.to(device)
        data_IR  = data_IR.to(device)

        DIDF_Encoder.train(); DIDF_Decoder.train()
        BaseFuseLayer.train(); DetailFuseLayer.train()

        opt1.zero_grad(); opt2.zero_grad()
        opt3.zero_grad(); opt4.zero_grad()

        if epoch < epoch_gap:
            # Phase I: train encoder + decoder on reconstruction
            feature_V_B, feature_V_D, _ = DIDF_Encoder(data_VIS)
            feature_I_B, feature_I_D, _ = DIDF_Encoder(data_IR)
            data_VIS_hat, _ = DIDF_Decoder(data_VIS, feature_V_B, feature_V_D)
            data_IR_hat,  _ = DIDF_Decoder(data_IR,  feature_I_B, feature_I_D)

            cc_loss_B   = cc(feature_V_B, feature_I_B)
            cc_loss_D   = cc(feature_V_D, feature_I_D)
            mse_V       = 5 * Loss_ssim(data_VIS, data_VIS_hat) + MSELoss(data_VIS, data_VIS_hat)
            mse_I       = 5 * Loss_ssim(data_IR,  data_IR_hat)  + MSELoss(data_IR,  data_IR_hat)
            grad_loss   = L1Loss(kornia.filters.SpatialGradient()(data_VIS),
                                 kornia.filters.SpatialGradient()(data_VIS_hat))
            loss_decomp = (cc_loss_D)**2 / (1.01 + cc_loss_B)
            loss        = mse_V + mse_I + 2*loss_decomp + 5*grad_loss

            loss.backward()
            nn.utils.clip_grad_norm_(DIDF_Encoder.parameters(), clip_val)
            nn.utils.clip_grad_norm_(DIDF_Decoder.parameters(), clip_val)
            opt1.step(); opt2.step()
        else:
            # Phase II: train full pipeline including fusion layers
            feature_V_B, feature_V_D, _ = DIDF_Encoder(data_VIS)
            feature_I_B, feature_I_D, _ = DIDF_Encoder(data_IR)
            feature_F_B = BaseFuseLayer(feature_I_B + feature_V_B)
            feature_F_D = DetailFuseLayer(feature_I_D + feature_V_D)
            data_Fuse, _ = DIDF_Decoder(data_VIS, feature_F_B, feature_F_D)

            mse_V       = 5*Loss_ssim(data_VIS, data_Fuse) + MSELoss(data_VIS, data_Fuse)
            mse_I       = 5*Loss_ssim(data_IR,  data_Fuse) + MSELoss(data_IR,  data_Fuse)
            cc_loss_B   = cc(feature_V_B, feature_I_B)
            cc_loss_D   = cc(feature_V_D, feature_I_D)
            loss_decomp = (cc_loss_D)**2 / (1.01 + cc_loss_B)
            fusionloss, _, _ = criteria_fusion(data_VIS, data_IR, data_Fuse)
            loss        = fusionloss + 2*loss_decomp

            loss.backward()
            for params in [DIDF_Encoder, DIDF_Decoder, BaseFuseLayer, DetailFuseLayer]:
                nn.utils.clip_grad_norm_(params.parameters(), clip_val)
            opt1.step(); opt2.step(); opt3.step(); opt4.step()

        epoch_loss += loss.item()

        # Print batch progress
        if (i + 1) % max(1, len(trainloader)//5) == 0 or i == 0:
            pct = (i+1)/len(trainloader)*100
            print(f"  Epoch {epoch+1}/{num_epochs} Ph{phase} "
                  f"| Batch {i+1}/{len(trainloader)} ({pct:.0f}%) "
                  f"| loss={loss.item():.6f}")
            sys.stdout.flush()

    avg_loss = epoch_loss / max(len(trainloader), 1)
    elapsed  = time.time() - t0
    print(f"[Epoch {epoch+1}/{num_epochs}] Phase {phase} | AvgLoss={avg_loss:.6f} | Time={elapsed:.1f}s")
    sys.stdout.flush()

# ─── Save checkpoint ───────────────────────────────────
timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M")
def get_state(m):
    return m.module.state_dict() if isinstance(m, nn.DataParallel) else m.state_dict()

checkpoint = {
    'DIDF_Encoder':    get_state(DIDF_Encoder),
    'DIDF_Decoder':    get_state(DIDF_Decoder),
    'BaseFuseLayer':   get_state(BaseFuseLayer),
    'DetailFuseLayer': get_state(DetailFuseLayer),
}
ts_path     = os.path.join(save_dir, f"FocalNetFuse_{timestamp}.pth")
latest_path = os.path.join(save_dir, "FocalNetFuse_latest.pth")
torch.save(checkpoint, ts_path)
torch.save(checkpoint, latest_path)

print("=" * 60)
print(f"[SUCCESS] Training complete!")
print(f"  Saved: {ts_path}")
print(f"  Saved: {latest_path}")
print("=" * 60)
