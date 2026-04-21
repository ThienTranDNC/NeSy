#!/usr/bin/env python
"""
Helper script to compare model architectures (ResNet50 vs CNN).
Usage: python compare_models.py
"""

import json
import sys
from pathlib import Path
from models import PNPNet, ImageOnlyBaseline, SensorOnlyBaseline
import csv

def load_config(config_path):
    return json.loads(Path(config_path).read_text(encoding='utf-8'))

def count_params(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_dataset_dims():
    """Get dataset dimensions from config."""
    root = Path('.')
    cfg = load_config('config.json')
    num_classes = len(cfg['dataset']['gas_classes'])
    clinical_dim = len(cfg['dataset']['sensor_feature_names'])
    num_nodes = sum(
        1 for _ in csv.DictReader(
            (root / cfg['dataset']['data_dir'] / cfg['dataset']['kg_nodes_csv']).open(
                'r', encoding='utf-8', newline=''
            )
        )
    )
    return num_classes, clinical_dim, num_nodes

def compare_architecture(config_path_or_type):
    """
    Compare model architecture.
    
    Args:
        config_path_or_type: path to config JSON or model type ("resnet50" or "cnn")
    """
    if config_path_or_type in ("resnet50", "cnn"):
        cfg = load_config('config.json')
        cfg['model']['image_encoder_type'] = config_path_or_type
    else:
        cfg = load_config(config_path_or_type)
    
    model_cfg = cfg['model']
    num_classes, clinical_dim, num_nodes = get_dataset_dims()
    
    encoder_type = model_cfg.get('image_encoder_type', 'resnet50')
    print(f"\n{'='*70}")
    print(f"Architecture Comparison: {encoder_type.upper()}")
    print(f"{'='*70}")
    
    m_img_only = ImageOnlyBaseline(
        num_classes=num_classes, freeze_vision=True, model_config=model_cfg
    )
    m_sensor_only = SensorOnlyBaseline(
        clinical_dim=clinical_dim, num_classes=num_classes, model_config=model_cfg
    )
    m_fusion_no_kg = PNPNet(
        num_kg_nodes=num_nodes, clinical_dim=clinical_dim, num_classes=num_classes,
        freeze_vision=True, use_kg=False, model_config=model_cfg
    )
    m_nesy_kg = PNPNet(
        num_kg_nodes=num_nodes, clinical_dim=clinical_dim, num_classes=num_classes,
        freeze_vision=True, use_kg=True, model_config=model_cfg
    )
    
    results = {
        'Image-only Baseline': count_params(m_img_only),
        'Sensor-only Baseline': count_params(m_sensor_only),
        'Fusion Baseline (No MKG)': count_params(m_fusion_no_kg),
        'NeSy (MKG)': count_params(m_nesy_kg),
    }
    
    print(f"\n{'Model':<35} {'Trainable Params':>20}")
    print(f"{'-'*55}")
    for name, params in results.items():
        print(f"{name:<35} {params:>20,}")
    
    total = sum(results.values())
    print(f"{'-'*55}")
    print(f"{'Total':<35} {total:>20,}")
    
    print(f"\nConfig keys:")
    print(f"  image_encoder_type: {model_cfg.get('image_encoder_type', 'resnet50')}")
    print(f"  embed_dim: {model_cfg.get('embed_dim', 512)}")
    print(f"  cnn_base_filter: {model_cfg.get('cnn_base_filter', 32)}")
    print(f"  freeze_vision: True")
    
    return results

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.lower() in ("compare", "both"):
            print("\n" + "="*70)
            print("COMPARISON: ResNet50 vs CNN")
            print("="*70)
            r1 = compare_architecture('resnet50')
            r2 = compare_architecture('cnn')
            
            print(f"\n{'='*70}")
            print(f"Summary Comparison")
            print(f"{'='*70}")
            print(f"{'Model':<35} {'ResNet50':>15} {'CNN':>15}")
            print(f"{'-'*65}")
            models = [
                'Image-only Baseline',
                'Sensor-only Baseline',
                'Fusion Baseline (No MKG)',
                'NeSy (MKG)',
            ]
            for model in models:
                r1_val = r1[model]
                r2_val = r2[model]
                ratio = r2_val / r1_val if r1_val > 0 else 0
                print(f"{model:<35} {r1_val:>15,} {r2_val:>15,}  (×{ratio:.1f})")
        else:
            compare_architecture(arg)
    else:
        print(f"Usage: python compare_models.py [resnet50 | cnn | config.json | compare]")
        print(f"\nExamples:")
        print(f"  python compare_models.py resnet50          # Compare with ResNet50")
        print(f"  python compare_models.py cnn               # Compare with CNN")
        print(f"  python compare_models.py config_cnn.json   # Compare with custom config")
        print(f"  python compare_models.py compare           # Show side-by-side comparison")
