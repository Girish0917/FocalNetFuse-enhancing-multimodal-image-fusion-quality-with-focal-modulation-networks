import os
import sys
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(SCRIPT_DIR, ".venv", "Scripts", "python.exe")

if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable


def run_command(cmd_list):
    print(f"\n[EXEC] Running: {' '.join(cmd_list)}\n")
    res = subprocess.run(cmd_list, cwd=SCRIPT_DIR)
    return res.returncode


def main():
    parser = argparse.ArgumentParser(
        description="FocalNetFuse: Multimodal Image Fusion (USN: 3BR24AI056) - Execution Controller"
    )
    parser.add_argument("--test", action="store_true", help="Run inference on test multimodal image pairs")
    parser.add_argument("--eval", action="store_true", help="Run quantitative evaluation benchmark")
    parser.add_argument("--train", action="store_true", help="Run model training (Phase I + Phase II)")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs for training")
    parser.add_argument("--data", action="store_true", help="Preprocess images and generate H5 patch dataset")
    parser.add_argument("--app", action="store_true", help="Launch interactive Web Execution Dashboard")
    parser.add_argument("--port", type=int, default=8000, help="Port for web dashboard")
    parser.add_argument("--all", action="store_true", help="Execute complete pipeline (data, train, test, eval, and launch app)")

    args = parser.parse_args()

    # If no flags passed, show help or run test + launch app
    if not (args.test or args.eval or args.train or args.data or args.app or args.all):
        print("=" * 70)
        print("      FocalNetFuse: Multimodal Image Fusion Execution System")
        print("=" * 70)
        print("Usage options:")
        print("  python run.py --test     : Run image fusion inference on test pairs")
        print("  python run.py --eval     : Compute quantitative metrics benchmark")
        print("  python run.py --train    : Train model (Phase I decomposition & Phase II fusion)")
        print("  python run.py --data     : Generate H5 patch dataset")
        print("  python run.py --app      : Launch interactive Web Execution Dashboard")
        print("  python run.py --all      : Run full pipeline end-to-end")
        print("=" * 70)
        print("\nExecuting test inference and launching dashboard by default...\n")
        args.test = True
        args.app = True

    if args.all or args.data:
        print("\n>>> STEP 1: PREPARING DATASET & GENERATING H5 PATCHES")
        run_command([VENV_PYTHON, "prepare_data.py"])
        run_command([VENV_PYTHON, "FocalNetFuse-main/dataprocessing.py"])

    if args.all or args.train:
        print("\n>>> STEP 2: RUNNING MODEL TRAINING")
        run_command([
            VENV_PYTHON, "FocalNetFuse-main/train.py",
            "--epochs", str(args.epochs),
            "--epoch_gap", str(max(1, args.epochs // 2)),
            "--batch_size", "4",
            "--data_path", "FocalNetFuse-main/data/MSRS_train_imgsize_128_stride_200.h5"
        ])

    if args.all or args.test:
        print("\n>>> STEP 3: RUNNING INFERENCE ON TEST PAIRS")
        run_command([
            VENV_PYTHON, "FocalNetFuse-main/test.py",
            "--test_dir", "test_samples",
            "--output_dir", "FocalNetFuse-main/results"
        ])

    if args.all or args.eval:
        print("\n>>> STEP 4: RUNNING EVALUATION BENCHMARK")
        run_command([
            VENV_PYTHON, "FocalNetFuse-main/evaluate.py",
            "--fused_dir", "FocalNetFuse-main/results",
            "--test_dir", "test_samples"
        ])

    if args.all or args.app:
        print("\n>>> STEP 5: LAUNCHING INTERACTIVE WEB DASHBOARD")
        run_command([VENV_PYTHON, "app.py", "--port", str(args.port)])


if __name__ == "__main__":
    main()
