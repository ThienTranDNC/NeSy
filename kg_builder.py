import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _add_edge(edge_store, src, dst, weight):
    key = (int(src), int(dst))
    clipped = float(np.clip(weight, 0.0, 1.0))
    current = edge_store.get(key)
    if current is None or clipped > current:
        edge_store[key] = clipped


def _normalize_positive(values, eps=1e-8):
    arr = np.asarray(values, dtype=np.float64)
    vmax = float(arr.max()) if arr.size > 0 else 1.0
    if vmax < eps:
        return np.zeros_like(arr)
    return arr / vmax


def _compute_sensor_class_effects(features_z, labels, class_names):
    num_samples, num_sensors = features_z.shape
    effects = np.zeros((len(class_names), num_sensors), dtype=np.float64)
    for class_idx, class_name in enumerate(class_names):
        pos_mask = labels == class_name
        neg_mask = ~pos_mask
        if pos_mask.sum() < 2 or neg_mask.sum() < 2:
            continue

        pos = features_z[pos_mask]
        neg = features_z[neg_mask]

        mu_pos = pos.mean(axis=0)
        mu_neg = neg.mean(axis=0)
        var_pos = pos.var(axis=0)
        var_neg = neg.var(axis=0)

        pooled_std = np.sqrt((var_pos + var_neg) / 2.0 + 1e-8)
        # Cohen's d on z-scored sensor space, signed for interpretability.
        effects[class_idx] = (mu_pos - mu_neg) / pooled_std

    return effects


def build_knowledge_graph_from_sensor_csv(
    config_path=Path("config.json"),
    output_nodes_path=None,
    output_edges_path=None,
    seed=42,
    use_train_split_only=True,
    top_k_sensor_per_class=4,
    min_sensor_class_effect=0.25,
    min_sensor_correlation=0.35,
    max_sensor_sensor_edges=14,
    top_k_class_neighbors=2,
    min_class_similarity=0.20,
    reverse_edge_scale=0.8,
):
    """Build a data-driven KG from sensor CSV and export nodes/edges CSV files.

    The graph emphasizes relationships that are strongly supported by data:
    - Sensor -> Class edges from effect size (Cohen's d, one-vs-rest)
    - Sensor <-> Sensor edges from Pearson correlation
    - Class <-> Class edges from prototype cosine similarity
    - Sensor/Class -> Task concept edges
    """
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # Override defaults with values from config.json's kg_builder section
    kg_cfg = config.get("kg_builder", {})
    use_train_split_only = kg_cfg.get("use_train_split_only", use_train_split_only)
    top_k_sensor_per_class = int(kg_cfg.get("top_k_sensor_per_class", top_k_sensor_per_class))
    min_sensor_class_effect = float(kg_cfg.get("min_sensor_class_effect", min_sensor_class_effect))
    min_sensor_correlation = float(kg_cfg.get("min_sensor_correlation", min_sensor_correlation))
    max_sensor_sensor_edges = int(kg_cfg.get("max_sensor_sensor_edges", max_sensor_sensor_edges))
    top_k_class_neighbors = int(kg_cfg.get("top_k_class_neighbors", top_k_class_neighbors))
    min_class_similarity = float(kg_cfg.get("min_class_similarity", min_class_similarity))
    reverse_edge_scale = float(kg_cfg.get("reverse_edge_scale", reverse_edge_scale))

    dataset_cfg = config["dataset"]
    data_root = Path(dataset_cfg["root"])
    sensor_csv_path = data_root / dataset_cfg["gas_sensor_csv_subpath"]
    label_col = dataset_cfg.get("label_column", "Gas")
    sensor_names = list(dataset_cfg["sensor_feature_names"])
    class_names = list(dataset_cfg["gas_classes"])

    if output_nodes_path is None:
        output_nodes_path = Path(dataset_cfg["data_dir"]) / dataset_cfg["kg_nodes_csv"]
    if output_edges_path is None:
        output_edges_path = Path(dataset_cfg["data_dir"]) / dataset_cfg["kg_edges_csv"]

    output_nodes_path = Path(output_nodes_path)
    output_edges_path = Path(output_edges_path)
    output_nodes_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with sensor_csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            label = str(row.get(label_col, "")).strip()
            if label not in class_names:
                continue
            values = [_safe_float(row.get(sensor_name)) for sensor_name in sensor_names]
            if any(v is None for v in values):
                continue
            rows.append((np.asarray(values, dtype=np.float64), label))

    if len(rows) < 16:
        raise ValueError("Not enough valid rows to build a stable KG")

    x_all = np.stack([item[0] for item in rows], axis=0)
    y_all = np.asarray([item[1] for item in rows])

    if use_train_split_only:
        train_ratio = float(dataset_cfg["split"]["train"])
        val_ratio = float(dataset_cfg["split"]["val"])
        test_ratio = float(dataset_cfg["split"]["test"])
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("dataset.split ratios must sum to 1.0")

        train_val_ratio = 1.0 - test_ratio
        x_train_val, _, y_train_val, _ = train_test_split(
            x_all,
            y_all,
            test_size=test_ratio,
            stratify=y_all,
            random_state=seed,
        )
        val_within_train_val = val_ratio / train_val_ratio
        x_train, _, y_train, _ = train_test_split(
            x_train_val,
            y_train_val,
            test_size=val_within_train_val,
            stratify=y_train_val,
            random_state=seed,
        )
        x_use = x_train
        y_use = y_train
    else:
        x_use = x_all
        y_use = y_all

    mu = x_use.mean(axis=0, keepdims=True)
    std = x_use.std(axis=0, keepdims=True) + 1e-8
    x_z = (x_use - mu) / std

    sensor_nodes = [f"{name}_Sensor" for name in sensor_names]
    class_nodes = [f"{name}_Class" for name in class_names]
    concept_nodes = [
        "Detection_Capability",
        "Classification_Capability",
        "Sensor_Correlation_Pattern",
    ]
    all_nodes = sensor_nodes + class_nodes + concept_nodes
    node_to_idx = {node_name: idx for idx, node_name in enumerate(all_nodes)}

    edge_store = {}

    effects = _compute_sensor_class_effects(x_z, y_use, class_names)
    abs_effects = np.abs(effects)
    abs_effects_norm = _normalize_positive(abs_effects.flatten()).reshape(abs_effects.shape)

    # Keep only top-k most discriminative sensors for each class.
    for class_idx, class_name in enumerate(class_names):
        class_scores = abs_effects[class_idx]
        ranked_sensors = np.argsort(-class_scores)
        kept = 0
        for sensor_idx in ranked_sensors:
            effect_size = class_scores[sensor_idx]
            if effect_size < min_sensor_class_effect:
                continue
            w = 0.45 + 0.5 * abs_effects_norm[class_idx, sensor_idx]
            src = node_to_idx[sensor_nodes[sensor_idx]]
            dst = node_to_idx[f"{class_name}_Class"]
            _add_edge(edge_store, src, dst, w)
            _add_edge(edge_store, dst, src, w * reverse_edge_scale)
            kept += 1
            if kept >= top_k_sensor_per_class:
                break

    # Sensor-Sensor edges from strong absolute Pearson correlation.
    corr = np.corrcoef(x_z, rowvar=False)
    pair_candidates = []
    for i in range(len(sensor_names)):
        for j in range(i + 1, len(sensor_names)):
            c = float(abs(corr[i, j]))
            if c >= min_sensor_correlation:
                pair_candidates.append((c, i, j))
    pair_candidates.sort(reverse=True)
    for c, i, j in pair_candidates[:max_sensor_sensor_edges]:
        w = 0.35 + 0.6 * c
        ni = node_to_idx[sensor_nodes[i]]
        nj = node_to_idx[sensor_nodes[j]]
        _add_edge(edge_store, ni, nj, w)
        _add_edge(edge_store, nj, ni, w)

    # Class-Class edges from class prototype cosine similarity.
    class_proto = []
    for class_name in class_names:
        mask = y_use == class_name
        if mask.sum() == 0:
            class_proto.append(np.zeros(x_z.shape[1], dtype=np.float64))
            continue
        class_proto.append(x_z[mask].mean(axis=0))
    class_proto = np.stack(class_proto, axis=0)

    proto_norm = np.linalg.norm(class_proto, axis=1, keepdims=True) + 1e-8
    class_proto_unit = class_proto / proto_norm
    class_sim = class_proto_unit @ class_proto_unit.T

    for i, class_name in enumerate(class_names):
        scores = []
        for j in range(len(class_names)):
            if i == j:
                continue
            sim = float(class_sim[i, j])
            if sim >= min_class_similarity:
                scores.append((sim, j))
        scores.sort(reverse=True)
        for sim, j in scores[:top_k_class_neighbors]:
            src = node_to_idx[f"{class_name}_Class"]
            dst = node_to_idx[f"{class_names[j]}_Class"]
            w = 0.3 + 0.6 * sim
            _add_edge(edge_store, src, dst, w)

    detection_node = node_to_idx["Detection_Capability"]
    classification_node = node_to_idx["Classification_Capability"]
    corr_node = node_to_idx["Sensor_Correlation_Pattern"]

    # Sensor -> Detection and Sensor -> Correlation concept edges.
    sensor_global_strength = abs_effects.mean(axis=0)
    sensor_global_strength_norm = _normalize_positive(sensor_global_strength)
    for sensor_idx, sensor_name in enumerate(sensor_nodes):
        strength = float(sensor_global_strength_norm[sensor_idx])
        s_id = node_to_idx[sensor_name]
        det_w = 0.4 + 0.5 * strength
        corr_w = 0.35 + 0.45 * strength
        _add_edge(edge_store, s_id, detection_node, det_w)
        _add_edge(edge_store, detection_node, s_id, det_w * reverse_edge_scale)
        _add_edge(edge_store, s_id, corr_node, corr_w)
        _add_edge(edge_store, corr_node, s_id, corr_w * reverse_edge_scale)

    for class_name in class_names:
        c_id = node_to_idx[f"{class_name}_Class"]
        _add_edge(edge_store, c_id, classification_node, 0.9)
        _add_edge(edge_store, classification_node, c_id, 0.72)

    with output_nodes_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["node_id", "node_name"])
        for idx, node_name in enumerate(all_nodes):
            writer.writerow([idx, node_name])

    with output_edges_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["src", "dst", "weight"])
        for (src, dst), weight in sorted(edge_store.items(), key=lambda item: (item[0][0], item[0][1])):
            writer.writerow([src, dst, f"{weight:.6f}"])

    summary = {
        "rows_used": int(x_use.shape[0]),
        "num_nodes": len(all_nodes),
        "num_edges": len(edge_store),
        "sensor_nodes": len(sensor_nodes),
        "class_nodes": len(class_nodes),
        "concept_nodes": len(concept_nodes),
        "nodes_csv": str(output_nodes_path),
        "edges_csv": str(output_edges_path),
    }
    return summary
