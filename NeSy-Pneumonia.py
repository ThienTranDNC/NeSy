import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import csv
import json
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image
from sklearn.model_selection import train_test_split

from trainer import run_training_mode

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

DATA_DIR = Path(CONFIG["dataset"]["data_dir"])
KG_EDGES_CSV_PATH = DATA_DIR / CONFIG["dataset"]["kg_edges_csv"]
KG_NODES_CSV_PATH = DATA_DIR / CONFIG["dataset"]["kg_nodes_csv"]
OUTPUT_DIR = Path(CONFIG["dataset"]["output_dir"])

IMAGE_SIZE = int(CONFIG["data"]["image_size"])
DEFAULT_BATCH_SIZE = int(CONFIG["data"]["batch_size"])
SENSOR_FEATURE_NAMES = list(CONFIG["dataset"]["sensor_feature_names"])
GAS_CLASSES = list(CONFIG["dataset"]["gas_classes"])
IMAGE_NORMALIZE_MEAN = torch.tensor(CONFIG["data"]["image_normalize_mean"], dtype=torch.float32).view(3, 1, 1)
IMAGE_NORMALIZE_STD = torch.tensor(CONFIG["data"]["image_normalize_std"], dtype=torch.float32).view(3, 1, 1)

EARLY_STOPPING_PATIENCE = int(CONFIG["training"]["patience"])
DEFAULT_SEED = int(CONFIG["training"]["seed"])
TRAIN_NUM_WORKERS = int(CONFIG["training"]["num_workers"])
PIN_MEMORY_ENABLED = bool(CONFIG["training"]["pin_memory"])
FREEZE_VISION = bool(CONFIG["training"]["freeze_vision"])
LR_WITH_KG = float(CONFIG["training"]["lr_with_kg"])
LR_WITHOUT_KG = float(CONFIG["training"]["lr_without_kg"])
GRAD_CLIP_MAX_NORM = float(CONFIG["training"]["grad_clip_max_norm"])

# Ablation/loss config for KG regularization.
KG_LOSS_CONFIG = dict(CONFIG["kg_loss"])
MODEL_CONFIG = dict(CONFIG.get("model", {}))
MODES = [tuple(mode) for mode in CONFIG["modes"]]
NUM_CLASSES = len(GAS_CLASSES)

class GasMultimodalDataset(Dataset):
    """Dataset that pairs thermal images with gas sensor readings."""

    def __init__(self, samples, image_root, image_size=IMAGE_SIZE, clinical_mean=None, clinical_std=None):
        super().__init__()
        self.image_root = image_root
        self.image_size = image_size
        self.samples = list(samples)
        self.class_to_idx = {name: idx for idx, name in enumerate(GAS_CLASSES)}
        self.clinical_mean = clinical_mean
        self.clinical_std = clinical_std
        self.labels = torch.tensor(
            [self._encode_label(sample[LABEL_COLUMN_NAME]) for sample in self.samples],
            dtype=torch.long,
        )

    def _encode_label(self, label_text):
        normalized = label_text.strip()
        if normalized not in self.class_to_idx:
            raise ValueError(f"Invalid gas label: {normalized}")
        return self.class_to_idx[normalized]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        gas_label = sample[LABEL_COLUMN_NAME].strip()
        image_stem = sample[IMAGE_NAME_COLUMN_NAME].strip()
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
        image = (image - IMAGE_NORMALIZE_MEAN) / IMAGE_NORMALIZE_STD

        clinical = torch.tensor(
            [float(sample[feature_name]) for feature_name in SENSOR_FEATURE_NAMES],
            dtype=torch.float32,
        )
        if self.clinical_mean is not None and self.clinical_std is not None:
            clinical = (clinical - self.clinical_mean) / self.clinical_std
        label = torch.tensor(self._encode_label(sample[LABEL_COLUMN_NAME]), dtype=torch.long)
        return image, clinical, label


def compute_clinical_normalization_stats(samples):
    """Compute train-split mean/std for sensor feature normalization."""
    if len(samples) == 0:
        raise ValueError("Cannot compute normalization stats from an empty training split")

    features = torch.tensor(
        [[float(sample[feature_name]) for feature_name in SENSOR_FEATURE_NAMES] for sample in samples],
        dtype=torch.float32,
    )
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def _compute_split_counts(total_count, ratios):
    counts = [int(total_count * ratio) for ratio in ratios]
    counts[-1] += total_count - sum(counts)
    return counts


def load_and_split_sensor_data(
    csv_path,
    seed,
    ratios=(TRAIN_SPLIT_RATIO, VAL_SPLIT_RATIO, TEST_SPLIT_RATIO),
    image_root=THERMAL_IMAGES_ROOT,
):
    """Read gas-sensor CSV rows and perform a stratified train/val/test split using sklearn."""
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    # Validate rows and filter out missing images
    class_to_idx = {name: idx for idx, name in enumerate(GAS_CLASSES)}
    valid_rows = []
    skipped_missing_images = 0
    for row in rows:
        gas_label = row[LABEL_COLUMN_NAME].strip()
        if gas_label not in class_to_idx:
            continue
        image_stem = row[IMAGE_NAME_COLUMN_NAME].strip()
        image_name = image_stem if image_stem.lower().endswith(".png") else f"{image_stem}.png"
        image_path = image_root / gas_label / image_name
        if not image_path.exists():
            skipped_missing_images += 1
            continue
        valid_rows.append(row)

    if skipped_missing_images > 0:
        print(f"Skipped {skipped_missing_images} rows due to missing corresponding thermal images")

    # Extract labels for stratified split
    labels = [row[LABEL_COLUMN_NAME].strip() for row in valid_rows]
    
    # First split: train+val vs test (using train_test_split for stratification)
    test_ratio = ratios[2]
    train_val_ratio = 1 - test_ratio
    train_val_rows, test_rows = train_test_split(
        valid_rows,
        test_size=test_ratio,
        stratify=labels,
        random_state=seed
    )
    
    # Second split: train vs val (using train_test_split for stratification)
    train_val_labels = [row[LABEL_COLUMN_NAME].strip() for row in train_val_rows]
    val_ratio = ratios[1] / train_val_ratio  # Adjust ratio relative to train+val size
    train_rows, val_rows = train_test_split(
        train_val_rows,
        test_size=val_ratio,
        stratify=train_val_labels,
        random_state=seed
    )

    return {
        "train": train_rows,
        "val": val_rows,
        "test": test_rows,
    }


def ensure_mock_knowledge_graph_files(kg_edges_csv_path, kg_nodes_csv_path):
    """Validate that KG CSV files exist and are readable (read-only behavior)."""
    if not kg_edges_csv_path.exists():
        raise FileNotFoundError(f"KG edges file not found: {kg_edges_csv_path}")
    if not kg_nodes_csv_path.exists():
        raise FileNotFoundError(f"KG nodes file not found: {kg_nodes_csv_path}")

    with kg_nodes_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_node_columns = {"node_id", "node_name"}
        if not required_node_columns.issubset(set(reader.fieldnames or [])):
            raise ValueError("Invalid KG nodes CSV format. Required columns: node_id,node_name")
        try:
            first_row = next(reader)
        except StopIteration as exc:
            raise ValueError("KG nodes CSV is empty") from exc
        _ = int(first_row["node_id"])
        _ = str(first_row["node_name"])

    with kg_edges_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_edge_columns = {"src", "dst", "weight"}
        if not required_edge_columns.issubset(set(reader.fieldnames or [])):
            raise ValueError("Invalid KG edges CSV format. Required columns: src,dst,weight")
        try:
            first_row = next(reader)
        except StopIteration as exc:
            raise ValueError("KG edges CSV is empty") from exc
        _ = int(first_row["src"])
        _ = int(first_row["dst"])
        _ = float(first_row["weight"])


def load_mock_knowledge_graph(edges_csv_path, nodes_csv_path):
    """Load a weighted knowledge graph from CSV edge/node files."""
    edge_rows = []
    with edges_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            edge_rows.append((int(row["src"]), int(row["dst"]), float(row["weight"])))

    node_rows = []
    with nodes_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            node_rows.append((int(row["node_id"]), row["node_name"]))

    edge_index = torch.tensor([[row[0] for row in edge_rows], [row[1] for row in edge_rows]], dtype=torch.long)
    edge_weight = torch.tensor([[row[2]] for row in edge_rows], dtype=torch.float32)
    node_rows.sort(key=lambda item: item[0])
    node_labels = [row[1] for row in node_rows]
    return edge_index, edge_weight, node_labels


def describe_dataset(train_dataset, val_dataset, test_dataset, num_nodes, edge_index, edge_weight):
    """Print a concise description of the multimodal gas dataset."""
    train_label_counts = torch.bincount(train_dataset.labels, minlength=NUM_CLASSES)
    val_label_counts = torch.bincount(val_dataset.labels, minlength=NUM_CLASSES)
    test_label_counts = torch.bincount(test_dataset.labels, minlength=NUM_CLASSES)

    def _fmt_counts(label_counts):
        return ", ".join(
            f"{GAS_CLASSES[class_id]}={label_counts[class_id].item()}" for class_id in range(NUM_CLASSES)
        )

    print("=== Input Dataset Summary ===")
    print(f"Sensor CSV source: {GAS_SENSOR_CSV}")
    print(f"Thermal image directory: {THERMAL_IMAGES_ROOT}")
    print("Dataset type: Thermal images + gas sensors")
    print(
        f"Data split ratio: train={TRAIN_SPLIT_RATIO:.0%} | val={VAL_SPLIT_RATIO:.0%} | test={TEST_SPLIT_RATIO:.0%}"
    )
    print(f"Gas sensor features: {', '.join(SENSOR_FEATURE_NAMES)}")
    print(f"Classes: {', '.join(GAS_CLASSES)}")
    print(f"Train samples: {len(train_dataset)} | {_fmt_counts(train_label_counts)}")
    print(f"Val samples: {len(val_dataset)} | {_fmt_counts(val_label_counts)}")
    print(f"Test samples: {len(test_dataset)} | {_fmt_counts(test_label_counts)}")
    print(f"Input images are resized to {IMAGE_SIZE}x{IMAGE_SIZE} and normalized with ViT statistics")
    print(f"Knowledge graph: {num_nodes} nodes, {edge_index.size(1)} directed edges")
    print(
        f"GAT edge weights: min={edge_weight.min().item():.2f}, max={edge_weight.max().item():.2f}, edge_attr dim=1"
    )
    print(f"KG edge CSV: {KG_EDGES_CSV_PATH.resolve()}")
    print(f"KG node CSV: {KG_NODES_CSV_PATH.resolve()}")
    print()


def save_training_curves(history, output_dir, suffix=""):
    """Save loss and accuracy curves by epoch into the output directory.
    suffix: optional suffix for file names, e.g. '_baseline' or '_nesy'.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    tag = f"_{suffix}" if suffix else ""

    loss_path = output_dir / f"loss_curve{tag}.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train loss")
    plt.plot(epochs, history["val_loss"], marker="s", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss by epoch ({suffix or 'default'})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_path, dpi=200)
    plt.close()

    accuracy_path = output_dir / f"accuracy_curve{tag}.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train accuracy")
    plt.plot(epochs, history["val_acc"], marker="s", label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy by epoch ({suffix or 'default'})")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(accuracy_path, dpi=200)
    plt.close()

    print(f"Saved loss curve to: {loss_path.resolve()}")
    print(f"Saved accuracy curve to: {accuracy_path.resolve()}")


def save_comparison_summary_csv(all_results, ordered_modes, output_dir):
    """Export model comparison metrics to a CSV file in the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "model_comparison_summary.csv"

    metric_columns = ["accuracy", "macro_f1"]
    for class_name in GAS_CLASSES:
        safe_name = class_name.lower()
        metric_columns.extend([
            f"{safe_name}_precision",
            f"{safe_name}_recall",
            f"{safe_name}_f1",
        ])

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["model", *metric_columns])

        for mode_name in ordered_modes:
            metrics = all_results[mode_name]["metrics"]
            row_values = [mode_name, f"{metrics['accuracy']:.6f}", f"{metrics['macro_f1']:.6f}"]
            for class_name in GAS_CLASSES:
                row_values.extend([
                    f"{metrics[class_name]['precision']:.6f}",
                    f"{metrics[class_name]['recall']:.6f}",
                    f"{metrics[class_name]['f1']:.6f}",
                ])
            writer.writerow(row_values)

    print(f"Exported comparison summary CSV: {csv_path.resolve()}")

def resolve_training_device():
    """Prefer CUDA when available; otherwise fall back to CPU with diagnostics."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return device

    print("No available CUDA GPU detected. Falling back to CPU.")
    print(f"Current Torch build: {torch.__version__} | torch.version.cuda={torch.version.cuda}")
    return torch.device("cpu")


def train_convergence_test(batch_size=DEFAULT_BATCH_SIZE, seed=DEFAULT_SEED, patience=EARLY_STOPPING_PATIENCE):
    torch.manual_seed(seed)

    device = resolve_training_device()

    ensure_mock_knowledge_graph_files(KG_EDGES_CSV_PATH, KG_NODES_CSV_PATH)

    split_rows = load_and_split_sensor_data(GAS_SENSOR_CSV, seed=seed)
    clinical_mean, clinical_std = compute_clinical_normalization_stats(split_rows["train"])

    train_dataset = GasMultimodalDataset(
        split_rows["train"],
        THERMAL_IMAGES_ROOT,
        image_size=IMAGE_SIZE,
        clinical_mean=clinical_mean,
        clinical_std=clinical_std,
    )
    val_dataset = GasMultimodalDataset(
        split_rows["val"],
        THERMAL_IMAGES_ROOT,
        image_size=IMAGE_SIZE,
        clinical_mean=clinical_mean,
        clinical_std=clinical_std,
    )
    test_dataset = GasMultimodalDataset(
        split_rows["test"],
        THERMAL_IMAGES_ROOT,
        image_size=IMAGE_SIZE,
        clinical_mean=clinical_mean,
        clinical_std=clinical_std,
    )

    clinical_dim = len(SENSOR_FEATURE_NAMES)
    train_counts = torch.bincount(train_dataset.labels, minlength=NUM_CLASSES).float()
    class_weights = train_counts.sum() / (NUM_CLASSES * train_counts.clamp_min(1.0))
    class_weights = (class_weights / class_weights.mean()).to(device)

    kg_edge_index, kg_edge_weight, node_labels = load_mock_knowledge_graph(
        KG_EDGES_CSV_PATH, KG_NODES_CSV_PATH
    )
    num_nodes = len(node_labels)
    describe_dataset(train_dataset, val_dataset, test_dataset, num_nodes, kg_edge_index, kg_edge_weight)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": TRAIN_NUM_WORKERS,
        "pin_memory": PIN_MEMORY_ENABLED and device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    kg_edge_index = kg_edge_index.to(device)
    kg_edge_weight = kg_edge_weight.to(device)

    print(f"Device: {device}")

    # ---------------------------------------------------------------
    # Run four modes sequentially: image-only, sensor-only, fusion baseline, NeSy
    # ---------------------------------------------------------------
    all_results = {}
    for mode_name, model_kind, use_kg, suffix in MODES:
        history, metrics, reasoning = run_training_mode(
            mode_name=mode_name,
            model_kind=model_kind,
            use_kg=use_kg,
            train_loader=train_loader,
            test_loader=test_loader,
            num_nodes=num_nodes,
            clinical_dim=clinical_dim,
            kg_edge_index=kg_edge_index,
            kg_edge_weight=kg_edge_weight,
            device=device,
            patience=patience,
            node_labels=node_labels,
            suffix=suffix,
            val_loader=val_loader,
            class_weights=class_weights,
            num_classes=NUM_CLASSES,
            class_names=GAS_CLASSES,
            output_dir=OUTPUT_DIR,
            save_training_curves_fn=save_training_curves,
            kg_loss_config=KG_LOSS_CONFIG,
            lr_with_kg=LR_WITH_KG,
            lr_without_kg=LR_WITHOUT_KG,
            grad_clip_max_norm=GRAD_CLIP_MAX_NORM,
            freeze_vision=FREEZE_VISION,
            model_config=MODEL_CONFIG,
        )
        all_results[mode_name] = {"metrics": metrics, "reasoning": reasoning}

    # ---------------------------------------------------------------
    # Summary table for all modes
    # ---------------------------------------------------------------
    print("\n" + "="*60)
    print("METRIC COMPARISON: Image-only vs Sensor-only vs Fusion vs NeSy")
    print("="*60)
    ordered_modes = [mode_name for mode_name, _, _, _ in MODES]

    header = f"{'Model':<30} {'Accuracy':>10} {'Macro F1':>10}"
    print(header)
    print("-" * len(header))
    for mode_name in ordered_modes:
        mode_metrics = all_results[mode_name]["metrics"]
        print(
            f"{mode_name:<30} "
            f"{mode_metrics['accuracy']:>10.4f} "
            f"{mode_metrics['macro_f1']:>10.4f}"
        )

    print("\nPer-class Precision/Recall/F1 details:")
    for mode_name in ordered_modes:
        mode_metrics = all_results[mode_name]["metrics"]
        print(f"\n[{mode_name}]")
        for cls_name in GAS_CLASSES:
            print(
                f"  {cls_name}: "
                f"Precision={mode_metrics[cls_name]['precision']:.4f} | "
                f"Recall={mode_metrics[cls_name]['recall']:.4f} | "
                f"F1={mode_metrics[cls_name]['f1']:.4f}"
            )

    save_comparison_summary_csv(all_results, ordered_modes, OUTPUT_DIR)

    print()
    reasoning = all_results["NeSy (MKG)"]["reasoning"]
    if reasoning:
        print("Top reasoning path (NeSy):")
        for step in reasoning:
            print(f"  {step['node']} | attention={step['confidence']:.4f}")

# =================================================================
# RUN DEMO (CONVERGENCE TEST)
# =================================================================
if __name__ == "__main__":
    train_convergence_test()