import torch
import torch.nn.functional as F


def adaptive_fusion(
    z_list,
    anchors,
    tau_f: float = 0.1,
    fusion_mode: str = "anchor_wta",
    return_weights: bool = False,
):
    """Fuse view-specific representations with reference-vector-guided or mean fusion."""
    if fusion_mode == "mean":
        z_fused = torch.stack(z_list, dim=0).mean(dim=0)
        z_fused = F.normalize(z_fused, p=2, dim=1)
        if not return_weights:
            return z_fused
        n_views = len(z_list)
        batch_size = z_list[0].shape[0]
        weights = torch.full(
            (n_views, batch_size, 1),
            fill_value=1.0 / max(1, n_views),
            device=z_fused.device,
            dtype=z_fused.dtype,
        )
        return z_fused, weights

    if fusion_mode != "anchor_wta":
        raise ValueError(f"Unsupported fusion mode: {fusion_mode}")

    z_stack = torch.stack(z_list, dim=0)  # (V, B, d)
    logits = torch.matmul(z_stack, anchors)  # (V, B, K)
    base_weights = torch.max(logits, dim=-1, keepdim=True)[0]  # (V, B, 1)
    weights = F.softmax(base_weights / tau_f, dim=0)
    z_fused = (z_stack * weights).sum(dim=0)
    z_fused = F.normalize(z_fused, p=2, dim=1)
    if return_weights:
        return z_fused, weights
    return z_fused
