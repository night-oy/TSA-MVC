import torch
import torch.nn.functional as F


def build_balanced_targets(
    p: torch.Tensor,
    temperature: float = 0.5,
    use_sinkhorn_style: bool = True,
    sinkhorn_iterations: int = 1,
) -> torch.Tensor:
    """Sharpen topology-guided assignments and apply capacity reweighting."""
    with torch.no_grad():
        q = p.pow(1.0 / temperature)
        if use_sinkhorn_style and sinkhorn_iterations > 0:
            q = q / q.sum().clamp_min(1e-8)
            num_samples, num_classes = q.shape
            row_target = torch.ones(num_samples, 1, device=q.device, dtype=q.dtype) / num_samples
            col_target = torch.ones(1, num_classes, device=q.device, dtype=q.dtype) / num_classes

            for _ in range(sinkhorn_iterations):
                q = q * (col_target / q.sum(dim=0, keepdim=True).clamp_min(1e-8))
                q = q * (row_target / q.sum(dim=1, keepdim=True).clamp_min(1e-8))

        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return q


def collaborative_collapse_loss(
    Z: torch.Tensor,
    M: torch.Tensor,
    p: torch.Tensor,
    weights: torch.Tensor,
    tau2: float = 0.1,
    use_sinkhorn_style: bool = True,
    sinkhorn_iterations: int = 1,
    sharpen_temperature: float = 0.5,
) -> torch.Tensor:
    """Compute collaborative collapse loss weighted by sample reliability."""
    p_target = build_balanced_targets(
        p,
        temperature=sharpen_temperature,
        use_sinkhorn_style=use_sinkhorn_style,
        sinkhorn_iterations=sinkhorn_iterations,
    )
    logits_target = Z @ M / tau2
    log_target_dist = F.log_softmax(logits_target, dim=1)
    kl = F.kl_div(log_target_dist, p_target, reduction="none").sum(dim=1)
    return (weights * kl).sum() / (weights.sum() + 1e-8)
