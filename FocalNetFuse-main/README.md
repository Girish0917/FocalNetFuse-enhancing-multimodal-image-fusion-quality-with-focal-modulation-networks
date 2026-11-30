# FocalNetFuse — Multimodal Image Fusion

**Paper:** *FocalNetFuse: Enhancing Multimodal Image Fusion Quality with Focal Modulation Networks*
**Student Mini Project:** USN `3BR24AI056`

---

## What is FocalNetFuse?

FocalNetFuse is a dual-branch deep learning framework for **multimodal image fusion** — combining complementary images from different sensors into a single, information-rich output.

Inference runs the trained feature-fusion layers and decoder, then restores confidence-weighted fine detail from both aligned source modalities. This protects edge and texture content when a checkpoint's decoded image is overly smooth.

### Key Use Cases
- **Infrared + Visible** → Night surveillance, autonomous vehicles, search and rescue
- **MRI + CT** → Medical diagnosis (anatomy + bone structure combined)
- **RGB + Thermal** → Smart security cameras and industrial inspection

---

## Architecture Overview

```
   Visible Image          Infrared Image
         │                      │
         ▼                      ▼
    ┌─────────────────────────────────┐
    │        Restormer Encoder        │
    │   (Patch Embed + FocalBlock)    │
    └─────────────────────────────────┘
         │              │
     Base(V,I)      Detail(V,I)
         │              │
    ┌─────────┐    ┌──────────┐
    │   FMN   │    │   INN    │
    │ (Global │    │  (Fine   │
    │Context) │    │ Details) │
    └─────────┘    └──────────┘
         │              │
         └──────┬───────┘
                ▼
    ┌─────────────────────────────────┐
    │       Restormer Decoder         │
    │   (Reduce → FocalBlocks → Conv) │
    └─────────────────────────────────┘
                │
                ▼
          Fused Output
```

### Branch 1 — Focal Modulation Network (FMN)
Captures **global scene context** (scene layout, object positions, ambient conditions) more efficiently than standard self-attention by using learnable focal modulation across spatial scales.

### Branch 2 — Invertible Neural Network (INN)
Preserves **high-frequency fine details** (thermal boundaries, edges, textures, road markings) using reversible transformations that prevent information loss.

### Mutual Information (MI) Loss
- **Maximized** between base features → shared global content is merged
- **Minimized** between detail features → unique modality information is preserved

---

## Project Structure

```
mini project/
├── FocalNetFuse-main/
│   ├── net.py               # All model classes (Encoder, Decoder, FMN, INN)
│   ├── train.py             # Two-phase training pipeline
│   ├── inference.py         # Inference + feature map extraction + metrics
│   ├── evaluate.py          # Quantitative benchmark evaluation
│   ├── dataprocessing.py    # HDF5 patch generation from MSRS_train
│   ├── utils/
│   │   ├── loss.py          # Fusionloss, cc, SSIM, Sobel, MutualInfoLoss
│   │   ├── dataset.py       # H5Dataset dataloader
│   │   ├── Evaluator.py     # EN, SD, SF, AG, MI, PSNR, CC, SCD, VIFF
│   │   └── img_read_save.py # Image I/O helpers
│   ├── data/                # HDF5 training patches
│   ├── models/              # Saved model checkpoints
│   ├── MSRS_train/          # Training dataset (ir/ and vi/ folders)
│   └── results/             # Fused outputs + feature visualizations
├── test_samples/            # Multimodal test image pairs
├── static/                  # Web Dashboard (HTML, CSS, JS)
├── app.py                   # HTTP server for interactive dashboard
├── run.py                   # Unified CLI execution controller
├── prepare_data.py          # Generates realistic multimodal test pairs
├── start.bat                # 1-click Windows launcher
└── .venv/                   # Python virtual environment
```

---

## Quick Start

### Step 1 — Launch the Interactive Dashboard (simplest)
```bat
start.bat
```
Then open **http://localhost:8000** in your browser.

### Step 2 — Command-line Execution
```powershell
# Run inference on all test pairs and compute quality metrics
.\.venv\Scripts\python.exe run.py --test

# Run the full quantitative evaluation benchmark
.\.venv\Scripts\python.exe run.py --eval

# Run model training (5 epochs, Phase I + II)
.\.venv\Scripts\python.exe run.py --train --epochs 5

# Generate fresh multimodal test image pairs
.\.venv\Scripts\python.exe prepare_data.py

# Re-generate HDF5 training patches
.\.venv\Scripts\python.exe FocalNetFuse-main/dataprocessing.py
```

### Train a Project-Specific Object Detector

The fusion network and the object detector are separate models. The included object detector starts with COCO-pretrained SSDLite weights; it is not trained on this project's scenes. To specialize it:

1. Start the dashboard and open **Train Detector**.
2. Add images that look like the images on which you want detection (fused outputs are best if detections run on fused images).
3. Select a class name, draw a box tightly around each object of that class, and save the labels. Use consistent class names.
4. Label varied examples for each class. Aim for at least 20 images per class; five labeled images only unlock a small trial and are not enough for reliable accuracy.
5. Click **Train detector**. The app fine-tunes pretrained SSDLite and uses a held-out image split to report precision, recall, and F1 at IoU 0.50. Once training succeeds, the dashboard automatically uses the custom detector.

Images and labels remain in the local `detector_dataset/` folder. The trained model is saved as `FocalNetFuse-main/models/detector_custom.pth`. Do not use validation images as training examples if you need an unbiased final estimate; for a report-quality result, collect a separate test set that was never used during training or tuning.

To start training from PowerShell after labeling at least five images:

```powershell
.\.venv\Scripts\python.exe train_detector.py --epochs 10
```

The reported held-out precision/recall/F1 are not overall classification accuracy or mAP. With very few images, they can vary substantially and should not be presented as a reliable real-world accuracy claim.

---

## Evaluation Metrics

| Metric | Full Name | Higher is Better? |
|---|---|---|
| **EN** | Entropy | ✅ Yes |
| **SD** | Standard Deviation | ✅ Yes |
| **SF** | Spatial Frequency | ✅ Yes |
| **AG** | Average Gradient | ✅ Yes |
| **MI** | Mutual Information | ✅ Yes |
| **PSNR** | Peak Signal-to-Noise Ratio (dB) | ✅ Yes |
| **CC** | Correlation Coefficient | ✅ Yes (max 1.0) |
| **MSE** | Mean Squared Error | ❌ Lower is Better |
| **SCD** | Sum of Correlations of Differences | ✅ Yes |

---

## Benchmark Results

| Modality Pair | EN | SF | AG | MI | PSNR | CC |
|---|---|---|---|---|---|---|
| Night Street (IR+VIS) | 3.09 | 3.76 | 0.97 | 1.11 | 9.89 dB | 0.670 |
| Pedestrian Crossing | 2.92 | 3.57 | 0.90 | 1.06 | 9.16 dB | 0.671 |
| Medical Brain MRI+CT | 3.34 | 3.89 | 1.15 | 1.44 | 6.25 dB | 0.809 |
| Vehicle Surveillance | 2.91 | 2.98 | 0.67 | 1.30 | 10.81 dB | 0.711 |
| **AVERAGE** | **3.07** | **3.55** | **0.92** | **1.23** | **9.03 dB** | **0.715** |

---

## Dependencies

All dependencies are installed in `.venv/` automatically. Key packages:
- `torch==2.14.0+cpu` (PyTorch)
- `kornia==0.8.3` (Differentiable vision ops)
- `timm==1.0.29` (Focal modulation layer utilities)
- `einops==0.8.2` (Tensor rearrangement)
- `h5py`, `scikit-image`, `scikit-learn`, `scipy`, `opencv-python`

Install manually if needed:
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install einops kornia scikit-image scikit-learn scipy tensorboardX timm h5py tqdm opencv-python
```

---

## Paper Reference

> *FocalNetFuse: Enhancing Multimodal Image Fusion Quality with Focal Modulation Networks* (PDF: `56.pdf`)

**Key Contributions:**
1. Integration of Focal Modulation Networks (FMN) for efficient global feature extraction
2. Invertible Neural Networks (INN) for lossless high-frequency detail preservation
3. Mutual Information (MI) driven decomposition loss for shared/unique feature separation

---

*Mini Project — USN: 3BR24AI056*