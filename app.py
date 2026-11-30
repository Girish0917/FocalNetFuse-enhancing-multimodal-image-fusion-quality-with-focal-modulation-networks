import os
import sys
import json
import base64
import argparse
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import urllib.parse
import uuid
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, "FocalNetFuse-main"))

from inference import load_model, fuse_pair
from evaluate import evaluate_folder

# Global model cache
MODELS = None
TEST_SAMPLES_DIR = os.path.join(SCRIPT_DIR, "test_samples")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "FocalNetFuse-main", "results")
STATIC_DIR = os.path.join(SCRIPT_DIR, "static")
DETECTOR_DATASET_DIR = os.path.join(SCRIPT_DIR, "detector_dataset")
DETECTOR_IMAGES_DIR = os.path.join(DETECTOR_DATASET_DIR, "images")
DETECTOR_ANNOTATIONS_PATH = os.path.join(DETECTOR_DATASET_DIR, "annotations.json")
DETECTOR_TRAIN_LOG = os.path.join(DETECTOR_DATASET_DIR, "training.log")
DETECTOR_CHECKPOINT_PATH = os.path.join(
    SCRIPT_DIR, "FocalNetFuse-main", "models", "detector_custom.pth"
)
TRAIN_PROCESS = None
TRAIN_PROCESS_FINISHED = False

def get_models():
    global MODELS
    if MODELS is None:
        model_paths = [
            os.path.join(SCRIPT_DIR, "models", "FocalNetFuse_latest.pth"),
            os.path.join(SCRIPT_DIR, "FocalNetFuse-main", "models", "FocalNetFuse_latest.pth")
        ]
        model_path = next((path for path in model_paths if os.path.exists(path)), None)
        MODELS = load_model(model_path, device="cpu")
    return MODELS

def img_to_base64(img_bgr):
    _, buf = cv2.imencode('.png', img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode('utf-8')


def get_inference_options(body):
    return {
        'align': body.get('align', True) is not False,
        'denoise': body.get('denoise', False) is True,
        'enhance_low_light_inputs': body.get('enhance_low_light', True) is not False,
        'detect': body.get('detect', False) is True
    }


def fusion_response(pair_id, ir_gray, result):
    output_dir = os.path.join(RESULTS_DIR, "custom") if pair_id == "custom" else RESULTS_DIR
    os.makedirs(output_dir, exist_ok=True)
    image_files = {
        "vis_img": f"{pair_id}_visible.png",
        "ir_img": f"{pair_id}_infrared.png",
        "fused_img": f"{pair_id}_fused.png",
        "base_feat": f"{pair_id}_feat_base.png",
        "detail_feat": f"{pair_id}_feat_detail.png",
        "visible_contribution": f"{pair_id}_contribution_visible.png",
        "infrared_contribution": f"{pair_id}_contribution_infrared.png",
        "detections_img": f"{pair_id}_detections.png",
    }
    image_values = {
        "vis_img": result['visible_aligned'],
        "ir_img": cv2.cvtColor(ir_gray, cv2.COLOR_GRAY2BGR),
        "fused_img": result['fused_bgr'],
        "base_feat": result['base_feat'],
        "detail_feat": result['detail_feat'],
        "visible_contribution": result['visible_contribution'],
        "infrared_contribution": result['infrared_contribution'],
        "detections_img": result['detections_img'],
    }
    image_urls = {}
    for key, filename in image_files.items():
        cv2.imwrite(os.path.join(output_dir, filename), image_values[key])
        image_urls[key] = f"/outputs/{'custom/' if pair_id == 'custom' else ''}{filename}"

    return {
        "pair_id": pair_id,
        **image_urls,
        "detections": result['detections'],
        "source_detections": result['source_detections'],
        "alignment": result['alignment'],
        "metrics": result['metrics'],
        "adaptive_weights": result['adaptive_weights']
    }


class FocalNetFuseHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        # Serve static directory for root or /static
        path = urllib.parse.unquote(path)
        clean_path = path.split('?', 1)[0].split('#', 1)[0]
        if clean_path == '/' or clean_path == '/index.html':
            return os.path.join(STATIC_DIR, 'index.html')
        elif clean_path.startswith('/static/'):
            rel = clean_path[len('/static/'):]
            return os.path.join(STATIC_DIR, rel)
        elif clean_path.startswith('/outputs/'):
            rel = clean_path[len('/outputs/'):]
            return os.path.join(RESULTS_DIR, rel)
        elif clean_path.startswith('/training-images/'):
            filename = clean_path[len('/training-images/'):]
            if os.path.basename(filename) == filename and filename.endswith('.png'):
                return os.path.join(DETECTOR_IMAGES_DIR, filename)
            return os.path.join(DETECTOR_IMAGES_DIR, '__invalid__')
        return super().translate_path(path)

    def end_headers(self):
        if self.path == '/' or self.path.startswith('/?') or self.path.startswith('/static/'):
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == '/api/pairs':
            self.handle_get_pairs()
        elif url.path == '/api/benchmark':
            self.handle_get_benchmark()
        elif url.path == '/api/annotations':
            self.handle_get_annotations()
        elif url.path == '/api/detector/train-status':
            self.handle_get_detector_train_status()
        else:
            super().do_GET()

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get('Content-Length', 0))
        if content_length > 32 * 1024 * 1024:
            self.send_json({"error": "Request is too large (maximum 32 MB)."}, status=413)
            return
        post_data = self.rfile.read(content_length)

        try:
            body = json.loads(post_data.decode('utf-8')) if post_data else {}
        except Exception:
            body = {}

        if url.path == '/api/fuse':
            self.handle_fuse(body)
        elif url.path == '/api/fuse_custom':
            self.handle_fuse_custom(body)
        elif url.path == '/api/annotations/upload':
            self.handle_annotation_upload(body)
        elif url.path == '/api/annotations/save':
            self.handle_annotation_save(body)
        elif url.path == '/api/detector/train':
            self.handle_start_detector_training()
        else:
            self.send_response(404)
            self.end_headers()

    def send_json(self, data, status=200):
        resp = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(resp)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(resp)

    def read_annotation_data(self):
        if not os.path.exists(DETECTOR_ANNOTATIONS_PATH):
            return {"images": []}
        with open(DETECTOR_ANNOTATIONS_PATH, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict) or not isinstance(data.get("images"), list):
            raise ValueError("The local annotation file is invalid.")
        return data

    def write_annotation_data(self, data):
        os.makedirs(DETECTOR_DATASET_DIR, exist_ok=True)
        temporary_path = DETECTOR_ANNOTATIONS_PATH + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
        os.replace(temporary_path, DETECTOR_ANNOTATIONS_PATH)

    def handle_get_annotations(self):
        try:
            data = self.read_annotation_data()
            images = [
                {
                    **record,
                    "url": f"/training-images/{record['filename']}",
                }
                for record in data["images"]
            ]
            labeled_count = sum(bool(record.get("boxes")) for record in images)
            self.send_json({
                "images": images,
                "labeled_images": labeled_count,
                "minimum_images": 5,
            })
        except (OSError, ValueError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, status=500)

    def handle_annotation_upload(self, body):
        filename = os.path.basename(str(body.get("filename", "upload")).strip())
        encoded_image = str(body.get("image_b64", "")).split("base64,")[-1]
        try:
            image_bytes = base64.b64decode(encoded_image, validate=True)
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("This file is not a readable image.")
            height, width = image.shape[:2]
            if min(height, width) < 32:
                raise ValueError("Image dimensions must be at least 32 by 32 pixels.")
            max_side = 1600
            if max(height, width) > max_side:
                scale = max_side / float(max(height, width))
                image = cv2.resize(
                    image,
                    (int(round(width * scale)), int(round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            image_id = uuid.uuid4().hex
            output_filename = f"{image_id}.png"
            os.makedirs(DETECTOR_IMAGES_DIR, exist_ok=True)
            if not cv2.imwrite(os.path.join(DETECTOR_IMAGES_DIR, output_filename), image):
                raise OSError("Could not save the uploaded image.")
            height, width = image.shape[:2]
            data = self.read_annotation_data()
            data["images"].append({
                "id": image_id,
                "filename": output_filename,
                "original_name": filename[:180],
                "width": width,
                "height": height,
                "boxes": [],
            })
            self.write_annotation_data(data)
            self.send_json({
                "image": {
                    **data["images"][-1],
                    "url": f"/training-images/{output_filename}",
                }
            })
        except (ValueError, OSError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, status=400)

    def handle_annotation_save(self, body):
        image_id = body.get("image_id")
        boxes = body.get("boxes")
        if not isinstance(image_id, str) or not isinstance(boxes, list) or len(boxes) > 200:
            self.send_json({"error": "Invalid image ID or annotation list."}, status=400)
            return

        try:
            data = self.read_annotation_data()
            record = next((item for item in data["images"] if item.get("id") == image_id), None)
            if record is None:
                self.send_json({"error": "Image not found in the local annotation set."}, status=404)
                return

            cleaned_boxes = []
            for item in boxes:
                if not isinstance(item, dict):
                    raise ValueError("Each annotation must contain a class and box.")
                label = str(item.get("label", "")).strip()
                box = item.get("box")
                if not label or len(label) > 60 or not isinstance(box, list) or len(box) != 4:
                    raise ValueError("Each box needs a class name (1-60 characters) and four coordinates.")
                coords = [float(value) for value in box]
                if not np.all(np.isfinite(coords)):
                    raise ValueError("Bounding-box coordinates must be finite numbers.")
                x1, y1, x2, y2 = coords
                if x1 < 0 or y1 < 0 or x2 > record["width"] or y2 > record["height"] or x2 <= x1 or y2 <= y1:
                    raise ValueError("A bounding box is outside the image or has zero area.")
                cleaned_boxes.append({"label": label, "box": coords})

            record["boxes"] = cleaned_boxes
            self.write_annotation_data(data)
            labeled_count = sum(bool(item.get("boxes")) for item in data["images"])
            self.send_json({"saved": True, "labeled_images": labeled_count})
        except (ValueError, OSError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, status=400)

    def handle_start_detector_training(self):
        global TRAIN_PROCESS, TRAIN_PROCESS_FINISHED
        if TRAIN_PROCESS is not None and TRAIN_PROCESS.poll() is None:
            self.send_json({"error": "Detector training is already running."}, status=409)
            return
        try:
            data = self.read_annotation_data()
            labeled_count = sum(bool(record.get("boxes")) for record in data["images"])
        except (OSError, ValueError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, status=500)
            return
        if labeled_count < 5:
            self.send_json({
                "error": f"Label at least 5 images first. Currently labeled: {labeled_count}."
            }, status=400)
            return

        os.makedirs(DETECTOR_DATASET_DIR, exist_ok=True)
        try:
            with open(DETECTOR_TRAIN_LOG, "w", encoding="utf-8") as log_file:
                TRAIN_PROCESS = subprocess.Popen(
                    [sys.executable, os.path.join(SCRIPT_DIR, "train_detector.py"), "--epochs", "10"],
                    cwd=SCRIPT_DIR,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            TRAIN_PROCESS_FINISHED = False
            self.send_json({"started": True})
        except OSError as error:
            self.send_json({"error": f"Could not start training: {error}"}, status=500)

    def handle_get_detector_train_status(self):
        global TRAIN_PROCESS_FINISHED
        status = "idle"
        exit_code = None
        if TRAIN_PROCESS is not None:
            exit_code = TRAIN_PROCESS.poll()
            if exit_code is None:
                status = "running"
            else:
                status = "complete" if exit_code == 0 else "failed"
                if not TRAIN_PROCESS_FINISHED:
                    inference_module = sys.modules.get("inference")
                    if inference_module is not None:
                        inference_module._DETECTOR = None
                        inference_module._DETECTOR_LABELS = None
                        inference_module._CUSTOM_DETECTOR_ACTIVE = False
                    TRAIN_PROCESS_FINISHED = True

        log = ""
        if os.path.exists(DETECTOR_TRAIN_LOG):
            with open(DETECTOR_TRAIN_LOG, "r", encoding="utf-8", errors="replace") as stream:
                stream.seek(max(0, os.path.getsize(DETECTOR_TRAIN_LOG) - 6000))
                log = stream.read()
        self.send_json({
            "status": status,
            "exit_code": exit_code,
            "custom_model_available": os.path.exists(DETECTOR_CHECKPOINT_PATH),
            "log": log,
        })

    def handle_get_pairs(self):
        pairs = []
        if os.path.exists(TEST_SAMPLES_DIR):
            vis_files = sorted([f for f in os.listdir(TEST_SAMPLES_DIR) if f.endswith("_vis.png")])
            for vf in vis_files:
                base = vf.replace("_vis.png", "")
                ir_file = f"{base}_ir.png"
                if os.path.exists(os.path.join(TEST_SAMPLES_DIR, ir_file)):
                    label = base.replace("01_", "").replace("02_", "").replace("03_", "").replace("04_", "").replace("_", " ").title()
                    category = "Medical" if "medical" in base.lower() else "Surveillance / Street"
                    pairs.append({
                        "id": base,
                        "label": label,
                        "category": category,
                        "vis_path": os.path.join(TEST_SAMPLES_DIR, vf),
                        "ir_path": os.path.join(TEST_SAMPLES_DIR, ir_file)
                    })
        self.send_json({"pairs": pairs})

    def handle_get_benchmark(self):
        # Read metrics from results
        pairs = ["01_night_street", "02_pedestrian_crossing", "03_medical_brain_mri_ct", "04_vehicle_surveillance"]
        benchmark_data = []
        models = get_models()
        for p in pairs:
            vis_path = os.path.join(TEST_SAMPLES_DIR, f"{p}_vis.png")
            ir_path = os.path.join(TEST_SAMPLES_DIR, f"{p}_ir.png")
            if os.path.exists(vis_path) and os.path.exists(ir_path):
                res = fuse_pair(models, vis_path, ir_path, output_dir=RESULTS_DIR, prefix=p, detect=True)
                m = res['metrics']
                m['pair'] = p.replace("01_", "").replace("02_", "").replace("03_", "").replace("04_", "").replace("_", " ").title()
                benchmark_data.append(m)
        self.send_json({"benchmark": benchmark_data})

    def handle_fuse(self, body):
        pair_id = body.get('pair_id', '01_night_street')
        vis_path = os.path.join(TEST_SAMPLES_DIR, f"{pair_id}_vis.png")
        ir_path = os.path.join(TEST_SAMPLES_DIR, f"{pair_id}_ir.png")

        if not (os.path.exists(vis_path) and os.path.exists(ir_path)):
            self.send_json({"error": f"Pair {pair_id} not found"}, status=400)
            return

        models = get_models()
        options = get_inference_options(body)
        res = fuse_pair(models, vis_path, ir_path, output_dir=RESULTS_DIR, prefix=pair_id, **options)

        ir_gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        self.send_json(fusion_response(pair_id, ir_gray, res))

    def handle_fuse_custom(self, body):
        try:
            vis_data = body.get('vis_b64', '').split('base64,')[-1]
            ir_data = body.get('ir_b64', '').split('base64,')[-1]

            vis_bytes = base64.b64decode(vis_data)
            ir_bytes = base64.b64decode(ir_data)

            vis_np = cv2.imdecode(np.frombuffer(vis_bytes, np.uint8), cv2.IMREAD_COLOR)
            ir_np = cv2.imdecode(np.frombuffer(ir_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)

            if vis_np is None or ir_np is None:
                self.send_json({"error": "Failed to decode uploaded images"}, status=400)
                return

            # Save temporarily
            os.makedirs(os.path.join(RESULTS_DIR, "custom"), exist_ok=True)
            vis_path = os.path.join(RESULTS_DIR, "custom", "custom_vis.png")
            ir_path = os.path.join(RESULTS_DIR, "custom", "custom_ir.png")
            cv2.imwrite(vis_path, vis_np)
            cv2.imwrite(ir_path, ir_np)

            models = get_models()
            options = get_inference_options(body)
            res = fuse_pair(
                models,
                vis_path,
                ir_path,
                output_dir=os.path.join(RESULTS_DIR, "custom"),
                prefix="custom",
                **options
            )

            self.send_json(fusion_response("custom", ir_np, res))
        except Exception as e:
            self.send_json({"error": str(e)}, status=500)


def run_server(port=8000):
    server_address = ('', port)
    httpd = ThreadingHTTPServer(server_address, FocalNetFuseHandler)
    print(f"\n" + "=" * 70)
    print(f"      FocalNetFuse Interactive Web Execution Dashboard")
    print(f"=======================================================")
    print(f"  --> Local Web UI: http://localhost:{port}")
    print(f"  --> Architecture: Focal Modulation Network + Invertible Neural Net")
    print(f"  --> Student Mini Project ID: 3BR24AI056")
    print(f"=" * 70 + "\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    args = parser.parse_args()
    run_server(args.port)
