import argparse
import json
import os
import random
import sys
import time

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import box_iou

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "detector_dataset")
ANNOTATIONS_PATH = os.path.join(DATASET_DIR, "annotations.json")
CHECKPOINT_PATH = os.path.join(SCRIPT_DIR, "FocalNetFuse-main", "models", "detector_custom.pth")


class DetectionDataset(Dataset):
    def __init__(self, records, class_to_id):
        self.records = records
        self.class_to_id = class_to_id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = os.path.join(DATASET_DIR, "images", record["filename"])
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read training image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0

        boxes = []
        labels = []
        height, width = image.shape[:2]
        for item in record.get("boxes", []):
            x1, y1, x2, y2 = [float(value) for value in item["box"]]
            x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
            y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bounding box in {record['filename']}: {item['box']}")
            boxes.append([x1, y1, x2, y2])
            labels.append(self.class_to_id[item["label"]])

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return image_tensor, target


def collate_detection_batch(batch):
    return tuple(zip(*batch))


def intersection_over_union(box_a, box_b):
    return float(box_iou(box_a.reshape(1, 4), box_b.reshape(1, 4))[0, 0])


def evaluate(model, records, class_to_id, device):
    model.eval()
    dataset = DetectionDataset(records, class_to_id)
    true_positive = 0
    false_positive = 0
    false_negative = 0

    with torch.inference_mode():
        for image, target in DataLoader(
            dataset, batch_size=1, shuffle=False, collate_fn=collate_detection_batch
        ):
            prediction = model([image[0].to(device)])[0]
            pred_boxes = prediction["boxes"].cpu()
            pred_labels = prediction["labels"].cpu()
            pred_scores = prediction["scores"].cpu()
            gt_boxes = target[0]["boxes"]
            gt_labels = target[0]["labels"]
            matched = set()

            for pred_index in torch.argsort(pred_scores, descending=True):
                if pred_scores[pred_index] < 0.25:
                    continue
                candidates = [
                    index for index, label in enumerate(gt_labels.tolist())
                    if index not in matched and label == int(pred_labels[pred_index])
                ]
                if not candidates:
                    false_positive += 1
                    continue
                overlaps = box_iou(pred_boxes[pred_index].reshape(1, 4), gt_boxes[candidates])[0]
                best_position = int(torch.argmax(overlaps))
                if float(overlaps[best_position]) >= 0.5:
                    matched.add(candidates[best_position])
                    true_positive += 1
                else:
                    false_positive += 1

            false_negative += len(gt_boxes) - len(matched)

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "iou_threshold": 0.5}


def load_records():
    if not os.path.exists(ANNOTATIONS_PATH):
        raise FileNotFoundError(
            f"No labels found at {ANNOTATIONS_PATH}. Upload and label images in the dashboard first."
        )
    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    records = data.get("images", [])
    labeled_records = [record for record in records if record.get("boxes")]
    if len(labeled_records) < 5:
        raise ValueError(
            f"Need at least 5 images with labeled objects; found {len(labeled_records)}. "
            "For useful results, label many more varied images per class."
        )
    classes = sorted({
        item["label"].strip()
        for record in labeled_records
        for item in record["boxes"]
        if item.get("label", "").strip()
    })
    if not classes:
        raise ValueError("No object classes were found in the saved annotations.")
    for record in records:
        for item in record["boxes"]:
            if item.get("label") not in classes:
                raise ValueError(f"Unknown class in annotation for {record.get('filename')}.")
    return records, classes


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SSDLite on locally annotated project images.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive, and learning-rate must be greater than zero.")

    records, classes = load_records()
    random.seed(args.seed)
    labeled_records = [record for record in records if record.get("boxes")]
    empty_records = [record for record in records if not record.get("boxes")]
    random.shuffle(labeled_records)
    random.shuffle(empty_records)
    validation_count = max(1, int(round(len(records) * 0.2)))
    validation_positive_count = min(
        len(labeled_records) - 1,
        max(1, int(round(len(labeled_records) * 0.2))),
    )
    validation_records = labeled_records[:validation_positive_count]
    validation_records.extend(empty_records[:max(0, validation_count - len(validation_records))])
    training_records = labeled_records[validation_positive_count:]
    training_records.extend(empty_records[len(validation_records) - validation_positive_count:])
    if not training_records:
        raise ValueError("Not enough labeled images to create separate training and validation sets.")

    class_to_id = {name: index + 1 for index, name in enumerate(classes)}
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")

    print(f"Images: {len(training_records)} train / {len(validation_records)} validation")
    print(f"Classes: {', '.join(classes)}")
    print(f"Device: {device}")
    print("Loading COCO-pretrained SSDLite weights for transfer learning...")

    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    )
    old_head = model.head.classification_head
    class_count = len(classes) + 1
    for index, layer in enumerate(old_head.module_list):
        old_predictor = layer[-1]
        new_predictor = torch.nn.Conv2d(
            old_predictor.in_channels,
            model.anchor_generator.num_anchors_per_location()[index] * class_count,
            kernel_size=1,
        )
        torch.nn.init.normal_(new_predictor.weight, std=0.01)
        torch.nn.init.zeros_(new_predictor.bias)
        layer[-1] = new_predictor
    old_head.num_columns = class_count
    model.to(device)

    dataset = DetectionDataset(training_records, class_to_id)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)

    for epoch in range(args.epochs):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
        total_loss = 0.0
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        metrics = evaluate(model, validation_records, class_to_id, device)
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={total_loss / max(1, len(loader)):.4f} "
            f"val_precision={metrics['precision']:.3f} "
            f"val_recall={metrics['recall']:.3f} val_f1={metrics['f1']:.3f}"
        )

    final_metrics = evaluate(model, validation_records, class_to_id, device)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    temporary_path = CHECKPOINT_PATH + ".tmp"
    torch.save({
        "model_state": model.cpu().state_dict(),
        "classes": classes,
        "validation": final_metrics,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, temporary_path)
    os.replace(temporary_path, CHECKPOINT_PATH)
    print(f"Saved project detector: {CHECKPOINT_PATH}")
    print(
        "Held-out validation at IoU 0.50: "
        f"precision={final_metrics['precision']:.3f}, "
        f"recall={final_metrics['recall']:.3f}, "
        f"F1={final_metrics['f1']:.3f}"
    )
    print("These scores use only the small held-out split and are not a guarantee of real-world accuracy.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Training could not start: {error}", file=sys.stderr)
        sys.exit(1)
