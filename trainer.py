import copy

import torch
from tqdm.auto import tqdm

from losses import knowledge_guided_loss
from models import PNPNet, ImageOnlyBaseline, SensorOnlyBaseline


def get_reasoning_path(attn_weights, node_names, top_k=3):
    """Extract top-k attended KG nodes from the first sample in a batch."""
    avg_attn = attn_weights.mean(dim=1)[0]
    values, indices = torch.topk(avg_attn, top_k)

    path = []
    for i in range(top_k):
        path.append({"node": node_names[indices[i]], "confidence": values[i].item()})
    return path


def run_epoch(model, loader, optimizer, device, kg_edge_index=None, kg_edge_weight=None, progress_desc=None,
              class_weights=None, kg_loss_config=None, grad_clip_max_norm=1.0):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_cuda = device.type == "cuda"
    iterable = tqdm(loader, desc=progress_desc, leave=False, dynamic_ncols=True, unit="batch") if progress_desc else loader

    for images, clinical, targets in iterable:
        images = images.to(device, non_blocking=use_cuda)
        clinical = clinical.to(device, non_blocking=use_cuda)
        targets = targets.to(device, non_blocking=use_cuda)

        optimizer.zero_grad()
        logits, attn_weights = model(images, clinical, kg_edge_index, kg_edge_weight)
        loss = knowledge_guided_loss(
            logits,
            targets,
            attn_weights,
            edge_index=kg_edge_index,
            edge_weight=kg_edge_weight,
            class_weights=class_weights,
            **(kg_loss_config or {}),
        )
        loss.backward()
        if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        total_correct += (logits.argmax(dim=-1) == targets).sum().item()
        total_samples += targets.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, device, kg_edge_index=None, kg_edge_weight=None, progress_desc=None,
             class_weights=None, kg_loss_config=None):
    """Return (avg_loss, accuracy, last_attn_weights, all_preds, all_labels)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    last_attn_weights = None
    use_cuda = device.type == "cuda"
    iterable = tqdm(loader, desc=progress_desc, leave=False, dynamic_ncols=True, unit="batch") if progress_desc else loader

    for images, clinical, targets in iterable:
        images = images.to(device, non_blocking=use_cuda)
        clinical = clinical.to(device, non_blocking=use_cuda)
        targets = targets.to(device, non_blocking=use_cuda)

        logits, attn_weights = model(images, clinical, kg_edge_index, kg_edge_weight)
        loss = knowledge_guided_loss(
            logits,
            targets,
            attn_weights,
            edge_index=kg_edge_index,
            edge_weight=kg_edge_weight,
            class_weights=class_weights,
            **(kg_loss_config or {}),
        )

        total_loss += loss.item() * targets.size(0)
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_labels.append(targets.cpu())
        last_attn_weights = attn_weights

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    accuracy = (all_preds == all_labels).float().mean().item()
    return total_loss / len(all_labels), accuracy, last_attn_weights, all_preds, all_labels


def compute_classification_metrics(preds, labels, class_names):
    """Compute precision/recall/f1 for each class and macro metrics."""
    num_classes = len(class_names)
    metrics = {"accuracy": (preds == labels).float().mean().item()}
    f1_values = []
    for cls in range(num_classes):
        tp = ((preds == cls) & (labels == cls)).sum().item()
        fp = ((preds == cls) & (labels != cls)).sum().item()
        fn = ((preds != cls) & (labels == cls)).sum().item()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        class_name = class_names[cls]
        metrics[class_name] = {"precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)
    metrics["macro_f1"] = sum(f1_values) / max(len(f1_values), 1)
    return metrics


def build_model(model_kind, use_kg, num_nodes, clinical_dim, device, num_classes, freeze_vision=True,
                model_config=None):
    """Build model for a benchmark mode."""
    if model_kind == "image_only":
        model = ImageOnlyBaseline(
            num_classes=num_classes,
            freeze_vision=freeze_vision,
            model_config=model_config,
        )
    elif model_kind == "sensor_only":
        model = SensorOnlyBaseline(
            clinical_dim=clinical_dim,
            num_classes=num_classes,
            model_config=model_config,
        )
    else:
        model = PNPNet(
            num_kg_nodes=num_nodes,
            clinical_dim=clinical_dim,
            num_classes=num_classes,
            freeze_vision=freeze_vision,
            use_kg=use_kg,
            model_config=model_config,
        )
    return model.to(device)


def run_training_mode(mode_name, model_kind, use_kg, train_loader, test_loader, num_nodes, clinical_dim,
                      kg_edge_index, kg_edge_weight, device, patience, node_labels, suffix, val_loader,
                      class_weights, num_classes, class_names, output_dir, save_training_curves_fn,
                      kg_loss_config=None, lr_with_kg=7e-4, lr_without_kg=1e-3,
                      grad_clip_max_norm=1.0, freeze_vision=True, model_config=None):
    """Train and evaluate one mode, returning (history, metrics, reasoning_path)."""
    edge_idx = kg_edge_index if use_kg else None
    edge_wt = kg_edge_weight if use_kg else None

    model = build_model(
        model_kind,
        use_kg,
        num_nodes,
        clinical_dim,
        device,
        num_classes,
        freeze_vision=freeze_vision,
        model_config=model_config,
    )
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    base_lr = lr_with_kg if use_kg else lr_without_kg
    optimizer = torch.optim.Adam(trainable_params, lr=base_lr)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{'=' * 60}")
    print(f"Mode: {mode_name}")
    print(f"{'=' * 60}")

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    epoch = 0
    best_state_dict = None

    while epochs_without_improvement < patience:
        epoch += 1
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            edge_idx,
            edge_wt,
            progress_desc=f"{mode_name} | Epoch {epoch:02d} Train",
            class_weights=class_weights,
            kg_loss_config=kg_loss_config if use_kg else None,
            grad_clip_max_norm=grad_clip_max_norm,
        )
        val_loss, val_acc, _, _, _ = evaluate(
            model,
            val_loader,
            device,
            edge_idx,
            edge_wt,
            progress_desc=f"{mode_name} | Epoch {epoch:02d} Val",
            class_weights=class_weights,
            kg_loss_config=kg_loss_config if use_kg else None,
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"test_loss={val_loss:.4f} | test_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            epochs_without_improvement += 1
            print(f"No validation loss improvement for {epochs_without_improvement}/{patience} consecutive epochs")

    print(f"Early stopping after {epoch} epochs due to no validation loss improvement for {patience} epochs")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    test_loss, test_acc, _, test_preds, test_labels = evaluate(
        model,
        test_loader,
        device,
        edge_idx,
        edge_wt,
        progress_desc=f"{mode_name} | Test",
        class_weights=class_weights,
        kg_loss_config=kg_loss_config if use_kg else None,
    )
    print(f"Best test-set performance | test_loss={test_loss:.4f} | test_acc={test_acc:.4f}")

    metrics = compute_classification_metrics(test_preds, test_labels, class_names=class_names)
    save_training_curves_fn(history, output_dir, suffix=suffix)

    reasoning = None
    if use_kg and model_kind == "multimodal":
        sample_images, sample_clinical, _ = next(iter(test_loader))
        sample_images = sample_images.to(device)
        sample_clinical = sample_clinical.to(device)
        with torch.no_grad():
            _, attn_weights = model(sample_images, sample_clinical, edge_idx, edge_wt)
        reasoning = get_reasoning_path(attn_weights.cpu(), node_labels)

    return history, metrics, reasoning

