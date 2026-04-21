import math

import torch
import torch.nn.functional as F


def knowledge_guided_loss(
    logits,
    targets,
    attn_weights,
    edge_index=None,
    edge_weight=None,
    class_weights=None,
    label_smoothing=0.05,
    enable_entropy=True,
    entropy_weight=0.005,
    enable_graph_coherence=True,
    graph_coherence_weight=0.01,
):
    """General KG-aware loss without class-specific rules.

    L_total = CE + alpha * entropy(attn) + beta * graph_coherence(attn, KG)
    """
    ce_loss = F.cross_entropy(logits, targets, weight=class_weights, label_smoothing=label_smoothing)
    if attn_weights is None:
        return ce_loss

    if attn_weights.dim() == 3:
        attn_prob = attn_weights.squeeze(1)
    else:
        attn_prob = attn_weights

    eps = 1e-8
    num_nodes = max(attn_prob.size(-1), 1)
    entropy = ce_loss.new_zeros(())
    if enable_entropy:
        normalizer = max(math.log(num_nodes), 1.0)
        entropy = -(attn_prob * attn_prob.clamp_min(eps).log()).sum(dim=-1).mean() / normalizer

    graph_coherence = ce_loss.new_zeros(())
    if enable_graph_coherence and edge_index is not None and edge_weight is not None:
        src = edge_index[0]
        dst = edge_index[1]
        weights = edge_weight.view(-1).to(attn_prob.dtype)
        if weights.numel() == src.numel() and src.numel() > 0:
            num_graph_nodes = attn_prob.size(-1)
            degree = torch.zeros(num_graph_nodes, device=attn_prob.device, dtype=attn_prob.dtype)
            degree.index_add_(0, src, weights.abs())
            norm_weights = weights / degree[src].clamp_min(eps)

            adj = torch.sparse_coo_tensor(
                torch.stack([src, dst], dim=0),
                norm_weights,
                size=(num_graph_nodes, num_graph_nodes),
                device=attn_prob.device,
            ).coalesce()
            neighbor_mass = torch.sparse.mm(adj, attn_prob.transpose(0, 1)).transpose(0, 1)
            graph_coherence = F.mse_loss(attn_prob, neighbor_mass)

    return ce_loss + entropy_weight * entropy + graph_coherence_weight * graph_coherence
