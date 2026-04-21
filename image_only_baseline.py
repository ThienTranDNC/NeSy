import csv
import contextlib
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from torchvision import models
from torchvision.io import read_image


CONFIG_PATH = Path("config.json")
with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

DATASET_ROOT = Path(CONFIG["dataset"]["root"])
THERMAL_IMAGES_ROOT = DATASET_ROOT / CONFIG["dataset"]["thermal_images_subdir"]
GAS_SENSOR_CSV = DATASET_ROOT / CONFIG["dataset"]["gas_sensor_csv_subpath"]
LABEL_COLUMN_NAME = CONFIG["dataset"].get("label_column", "Gas")
IMAGE_NAME_COLUMN_NAME = CONFIG["dataset"].get("image_name_column", "Corresponding Image Name")
TRAIN_SPLIT_RATIO = float(CONFIG["dataset"]["split"]["train"])
VAL_SPLIT_RATIO = float(CONFIG["dataset"]["split"]["val"])
TEST_SPLIT_RATIO = float(CONFIG["dataset"]["split"]["test"])

OUTPUT_DIR = Path(CONFIG["dataset"]["output_dir"]) / "image_only_best"

IMAGE_SIZE = int(CONFIG["data"]["image_size"])
DEFAULT_BATCH_SIZE = int(CONFIG["data"]["batch_size"])
GAS_CLASSES = list(CONFIG["dataset"]["gas_classes"])
IMAGE_NORMALIZE_MEAN = torch.tensor(CONFIG["data"]["image_normalize_mean"], dtype=torch.float32).view(3, 1, 1)
IMAGE_NORMALIZE_STD = torch.tensor(CONFIG["data"]["image_normalize_std"], dtype=torch.float32).view(3, 1, 1)

DEFAULT_SEED = int(CONFIG["training"]["seed"])
TRAIN_NUM_WORKERS = int(CONFIG["training"]["num_workers"])
PIN_MEMORY_ENABLED = bool(CONFIG["training"]["pin_memory"])

NUM_CLASSES = len(GAS_CLASSES)

# Tuned for strong transfer-learning performance on medium-scale datasets.
BASE_LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 8
FREEZE_EPOCHS = 2
BACKBONE = "efficientnet_b3"


class ThermalImageDataset(Dataset):
    """Image-only dataset that returns (image, label)."""

    def __init__(self, rows, image_root, image_size=IMAGE_SIZE, augment=False):
        super().__init__()
        self.rows = list(rows)
        self.image_root = image_root
        self.image_size = image_size
        self.augment = augment
        self.class_to_idx = {name: idx for idx, name in enumerate(GAS_CLASSES)}
        self.labels = torch.tensor(
            [self.class_to_idx[row[LABEL_COLUMN_NAME].strip()] for row in self.rows],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.rows)

    def _load_image(self, row):
        gas_label = row[LABEL_COLUMN_NAME].strip()
        image_stem = row[IMAGE_NAME_COLUMN_NAME].strip()
        image_name = image_stem if image_stem.lower().endswith(".png") else f"{image_stem}.png"
        image_path = self.image_root / gas_label / image_name
        if not image_path.exists():
            raise FileNotFoundError(f"Thermal image not found: {image_path}")

        image = read_image(str(image_path)).float() / 255.0
        if image.size(0) == 1:
            image = image.repeat(3, 1, 1)
        elif image.size(0) > 3:
            image = image[:3]

        image = F.interpolate(
            image.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        ).squeeze(0)

        # Lightweight augmentation suitable for thermal images.
        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])
            if torch.rand(1).item() < 0.2:
                image = torch.flip(image, dims=[1])

        image = (image - IMAGE_NORMALIZE_MEAN) / IMAGE_NORMALIZE_STD
        return image

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = self._load_image(row)
        label = self.class_to_idx[row[LABEL_COLUMN_NAME].strip()]
        return image, torch.tensor(label, dtype=torch.long)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def load_and_split_rows(seed):
    with GAS_SENSOR_CSV.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    class_to_idx = {name: idx for idx, name in enumerate(GAS_CLASSES)}
    valid_rows = []
    for row in rows:
        gas_label = row[LABEL_COLUMN_NAME].strip()
        if gas_label not in class_to_idx:
            continue
        image_stem = row[IMAGE_NAME_COLUMN_NAME].strip()
        image_name = image_stem if image_stem.lower().endswith(".png") else f"{image_stem}.png"
        image_path = THERMAL_IMAGES_ROOT / gas_label / image_name
        if image_path.exists():
            valid_rows.append(row)

    labels = [row[LABEL_COLUMN_NAME].strip() for row in valid_rows]
    train_val_rows, test_rows = train_test_split(
        valid_rows,
        test_size=TEST_SPLIT_RATIO,
        stratify=labels,
        random_state=seed,
    )

    train_val_labels = [row[LABEL_COLUMN_NAME].strip() for row in train_val_rows]
    val_ratio = VAL_SPLIT_RATIO / (TRAIN_SPLIT_RATIO + VAL_SPLIT_RATIO)
    train_rows, val_rows = train_test_split(
        train_val_rows,
        test_size=val_ratio,
        stratify=train_val_labels,
        random_state=seed,
    )

    return train_rows, val_rows, test_rows


def build_model(num_classes):
    weights = models.EfficientNet_B3_Weights.DEFAULT
    backbone = models.efficientnet_b3(weights=weights)
    in_features = backbone.classifier[1].in_features
    backbone.classifier = nn.Identity()

    model = nn.Sequential(
        backbone,
        nn.LayerNorm(in_features),
        nn.Dropout(0.25),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )
    return model


def set_backbone_trainable(model, trainable):
    backbone = model[0]
    for param in backbone.parameters():
        param.requires_grad = trainable


def macro_f1_from_confusion(conf):
    f1_scores = []
    for cls in range(conf.size(0)):
        tp = conf[cls, cls].item()
        fp = conf[:, cls].sum().item() - tp
        fn = conf[cls, :].sum().item() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / max(len(f1_scores), 1)


def evaluate(model, loader, device, criterion, progress_desc=None):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    iterable = tqdm(loader, desc=progress_desc, leave=False, dynamic_ncols=True, unit="batch") if progress_desc else loader

    with torch.inference_mode():
        for images, labels in iterable:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)

            amp_ctx = torch.cuda.amp.autocast if device.type == "cuda" else contextlib.nullcontext
            with amp_ctx():
                logits = model(images)
                loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

            labels_cpu = labels.detach().cpu().long()
            preds_cpu = preds.detach().cpu().long()
            indices = labels_cpu * NUM_CLASSES + preds_cpu
            conf += torch.bincount(indices, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

            if progress_desc:
                running_acc = total_correct / max(total_samples, 1)
                running_loss = total_loss / max(total_samples, 1)
                iterable.set_postfix(loss=f"{running_loss:.4f}", acc=f"{running_acc:.4f}")

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)
    macro_f1 = macro_f1_from_confusion(conf)
    return avg_loss, accuracy, macro_f1, conf


def train_image_only(batch_size=DEFAULT_BATCH_SIZE, seed=DEFAULT_SEED):
    set_seed(seed)
    device = resolve_device()

    train_rows, val_rows, test_rows = load_and_split_rows(seed)
    train_ds = ThermalImageDataset(train_rows, THERMAL_IMAGES_ROOT, image_size=IMAGE_SIZE, augment=True)
    val_ds = ThermalImageDataset(val_rows, THERMAL_IMAGES_ROOT, image_size=IMAGE_SIZE, augment=False)
    test_ds = ThermalImageDataset(test_rows, THERMAL_IMAGES_ROOT, image_size=IMAGE_SIZE, augment=False)

    print(f"Device: {device}")
    print(f"Backbone: {BACKBONE}")
    print(f"Train/Val/Test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    # Validation is often input-pipeline bound; force worker parallelism when config sets 0.
    effective_workers = TRAIN_NUM_WORKERS
    if device.type == "cuda" and effective_workers == 0:
        cpu_count = os.cpu_count() or 4
        effective_workers = max(2, min(8, cpu_count // 2))
        print(f"Adjusted num_workers from 0 to {effective_workers} to speed up validation")

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": effective_workers,
        "pin_memory": PIN_MEMORY_ENABLED and device.type == "cuda",
    }
    if effective_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    model = build_model(NUM_CLASSES).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    # Freeze then unfreeze backbone for stable fine-tuning.
    set_backbone_trainable(model, trainable=False)

    class_counts = torch.bincount(train_ds.labels, minlength=NUM_CLASSES).float()
    class_weights = class_counts.sum() / (NUM_CLASSES * class_counts.clamp_min(1.0))
    class_weights = (class_weights / class_weights.mean()).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=BASE_LR * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = OUTPUT_DIR / "best_image_only_efficientnet.pt"

    best_val_f1 = -1.0
    epochs_no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        if epoch == FREEZE_EPOCHS + 1:
            set_backbone_trainable(model, trainable=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR * 0.5, weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=MAX_EPOCHS - FREEZE_EPOCHS,
                eta_min=BASE_LR * 0.03,
            )

        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_samples = 0

        train_iter = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d} Train",
            leave=False,
            dynamic_ncols=True,
            unit="batch",
        )
        for images, labels in train_iter:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.cuda.amp.autocast if device.type == "cuda" else contextlib.nullcontext
            with amp_ctx():
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            preds = logits.argmax(dim=1)
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (preds == labels).sum().item()
            train_samples += labels.size(0)

            running_train_loss = train_loss_sum / max(train_samples, 1)
            running_train_acc = train_correct / max(train_samples, 1)
            train_iter.set_postfix(loss=f"{running_train_loss:.4f}", acc=f"{running_train_acc:.4f}")

        scheduler.step()

        train_loss = train_loss_sum / max(train_samples, 1)
        train_acc = train_correct / max(train_samples, 1)

        val_loss, val_acc, val_f1, _ = evaluate(
            model,
            val_loader,
            device,
            criterion,
            progress_desc=f"Epoch {epoch:02d} Val",
        )
        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_macro_f1": best_val_f1,
                    "backbone": BACKBONE,
                    "num_classes": NUM_CLASSES,
                    "class_names": GAS_CLASSES,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch} (no macro-F1 improvement)")
                break

    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_f1, conf = evaluate(
        model,
        test_loader,
        device,
        criterion,
        progress_desc="Test",
    )
    print("=" * 72)
    print(f"Best val macro-F1: {best_val_f1:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test macro-F1: {test_f1:.4f}")
    print("Confusion matrix:")
    print(conf)
    print(f"Saved best checkpoint: {best_ckpt_path.resolve()}")


if __name__ == "__main__":
    train_image_only()
