import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torchvision import models

class SelfAttentionModule(nn.Module):
    """Self-attention module for fusion (from GasDetectionbyAttentionFusion project)."""

    def __init__(self, embed_dim):
        super(SelfAttentionModule, self).__init__()
        self.embed_dim = embed_dim
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, y):
        """
        Args:
            x: query feature (batch_size, 1, embed_dim) or (batch_size, embed_dim)
            y: key/value feature (batch_size, 1, embed_dim) or (batch_size, embed_dim)
        Returns:
            output: attended feature (batch_size, embed_dim)
            attention_weights: attention weights
        """
        # Handle both 2D and 3D inputs
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if y.dim() == 2:
            y = y.unsqueeze(1)

        Q = self.query(x)  # (batch_size, 1, embed_dim)
        K = self.key(y)    # (batch_size, 1, embed_dim)
        V = self.value(y)  # (batch_size, 1, embed_dim)

        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.embed_dim ** 0.5)
        attention_weights = self.softmax(attention_scores)
        output = torch.matmul(attention_weights, V).squeeze(1)
        return output, attention_weights


# ============================================================================
# Original Models (EfficientNet-based)
# ============================================================================

class ImageEncoder(nn.Module):
    """Image encoder using transfer learning from a pretrained EfficientNet-B3."""

    def __init__(self, embed_dim=512, projection_dropout=0.1, freeze_backbone=False):
        super(ImageEncoder, self).__init__()
        self.backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.projection = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Dropout(projection_dropout),
        )
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(x)
        else:
            features = self.backbone(x)
        return self.projection(features)


class ClinicalEncoder(nn.Module):
    """Encoder for tabular sensor data."""

    def __init__(self, input_dim, embed_dim=512, hidden_dim=256, dropout=0.1):
        super(ClinicalEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class KnowledgeGraphEncoder(nn.Module):
    """Encodes the weighted knowledge graph using GAT layers."""

    def __init__(self, num_entities, in_channels, out_channels=512, hidden_channels=256, heads_layer1=4):
        super(KnowledgeGraphEncoder, self).__init__()
        self.entity_embeddings = nn.Embedding(num_entities, in_channels)
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads_layer1, concat=True, edge_dim=1)
        self.gat2 = GATConv(hidden_channels * heads_layer1, out_channels, heads=1, concat=False, edge_dim=1)

    def forward(self, edge_index, edge_weight):
        x = self.entity_embeddings.weight
        x = F.elu(self.gat1(x, edge_index, edge_attr=edge_weight))
        x = self.gat2(x, edge_index, edge_attr=edge_weight)
        return x


class CrossModalReasoning(nn.Module):
    """Cross-attention module for injecting KG context into patient features."""

    def __init__(self, embed_dim=512, n_heads=8, gate_hidden_dim=None):
        super(CrossModalReasoning, self).__init__()
        gate_hidden_dim = embed_dim if gate_hidden_dim is None else gate_hidden_dim
        self.multihead_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        # Start gate nearly closed so KG contribution grows only as it proves useful
        nn.init.constant_(self.gate[-1].bias, -3.0)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, patient_features, kg_embeddings):
        batch_size = patient_features.size(0)
        kg_expanded = kg_embeddings.unsqueeze(0).repeat(batch_size, 1, 1)

        if patient_features.is_cuda and hasattr(torch.backends.cuda, "sdp_kernel"):
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=True):
                attn_output, attn_weights = self.multihead_attn(
                    query=patient_features.unsqueeze(1),
                    key=kg_expanded,
                    value=kg_expanded,
                )
        else:
            attn_output, attn_weights = self.multihead_attn(
                query=patient_features.unsqueeze(1),
                key=kg_expanded,
                value=kg_expanded,
            )

        kg_context = attn_output.squeeze(1)
        gate_value = torch.sigmoid(self.gate(torch.cat([patient_features, kg_context], dim=-1)))
        output = self.norm(patient_features + gate_value * kg_context)
        return output, attn_weights


class PNPNet(nn.Module):
    def __init__(self, num_kg_nodes, clinical_dim, num_classes, freeze_vision=False, use_kg=True,
                 model_config=None):
        super(PNPNet, self).__init__()
        cfg = model_config or {}
        embed_dim = int(cfg.get("embed_dim", 512))
        image_projection_dropout = float(cfg.get("image_projection_dropout", 0.1))
        clinical_hidden_dim = int(cfg.get("clinical_hidden_dim", 256))
        clinical_dropout = float(cfg.get("clinical_dropout", 0.1))
        fusion_heads = int(cfg.get("fusion_heads", 8))
        fusion_ffn_multiplier = float(cfg.get("fusion_ffn_multiplier", 2.0))
        kg_in_channels = int(cfg.get("kg_in_channels", 128))
        kg_hidden_channels = int(cfg.get("kg_hidden_channels", 256))
        kg_heads_layer1 = int(cfg.get("kg_heads_layer1", 4))
        reasoning_heads = int(cfg.get("reasoning_heads", 8))
        patient_dim = embed_dim * 2
        reasoning_gate_hidden_dim = int(cfg.get("reasoning_gate_hidden_dim", patient_dim))
        classifier_hidden_dim = int(cfg.get("classifier_hidden_dim", 128))

        self.use_kg = use_kg
        self.vision_enc = ImageEncoder(
            embed_dim=embed_dim,
            projection_dropout=image_projection_dropout,
            freeze_backbone=freeze_vision,
        )
        self.clinical_enc = ClinicalEncoder(
            clinical_dim,
            embed_dim=embed_dim,
            hidden_dim=clinical_hidden_dim,
            dropout=clinical_dropout,
        )

        if use_kg:
            self.kg_enc = KnowledgeGraphEncoder(
                num_kg_nodes,
                in_channels=kg_in_channels,
                out_channels=patient_dim,
                hidden_channels=kg_hidden_channels,
                heads_layer1=kg_heads_layer1,
            )
            self.reasoning_core = CrossModalReasoning(
                embed_dim=patient_dim,
                n_heads=reasoning_heads,
                gate_hidden_dim=reasoning_gate_hidden_dim,
            )

        self.classifier = nn.Sequential(
            nn.Linear(patient_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def forward(self, cxr_images, clinical_data, kg_edge_index=None, kg_edge_weight=None):
        f_vision = self.vision_enc(cxr_images)
        f_clinical = self.clinical_enc(clinical_data)
        f_patient = torch.cat([f_vision, f_clinical], dim=1)

        if self.use_kg:
            kg_embeddings = self.kg_enc(kg_edge_index, kg_edge_weight)
            z_reasoned, attention_maps = self.reasoning_core(f_patient, kg_embeddings)
        else:
            z_reasoned = f_patient
            attention_maps = None

        logits = self.classifier(z_reasoned)
        return logits, attention_maps


class ImageOnlyBaseline(nn.Module):
    """Baseline that uses only image features."""

    def __init__(self, num_classes, freeze_vision=False, model_config=None):
        super(ImageOnlyBaseline, self).__init__()
        cfg = model_config or {}
        embed_dim = int(cfg.get("embed_dim", 512))
        image_projection_dropout = float(cfg.get("image_projection_dropout", 0.1))
        classifier_hidden_dim = int(cfg.get("classifier_hidden_dim", 128))

        self.vision_enc = ImageEncoder(
            embed_dim=embed_dim,
            projection_dropout=image_projection_dropout,
            freeze_backbone=freeze_vision,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def forward(self, cxr_images, clinical_data=None, kg_edge_index=None, kg_edge_weight=None):
        features = self.vision_enc(cxr_images)
        logits = self.classifier(features)
        return logits, None


class SensorOnlyBaseline(nn.Module):
    """Baseline that uses only tabular sensor features."""

    def __init__(self, clinical_dim, num_classes, model_config=None):
        super(SensorOnlyBaseline, self).__init__()
        cfg = model_config or {}
        embed_dim = int(cfg.get("embed_dim", 512))
        clinical_hidden_dim = int(cfg.get("clinical_hidden_dim", 256))
        clinical_dropout = float(cfg.get("clinical_dropout", 0.1))
        classifier_hidden_dim = int(cfg.get("classifier_hidden_dim", 128))

        self.clinical_enc = ClinicalEncoder(
            clinical_dim,
            embed_dim=embed_dim,
            hidden_dim=clinical_hidden_dim,
            dropout=clinical_dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def forward(self, cxr_images=None, clinical_data=None, kg_edge_index=None, kg_edge_weight=None):
        features = self.clinical_enc(clinical_data)
        logits = self.classifier(features)
        return logits, None

