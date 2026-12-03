import torch
import torch.nn as nn


def construct_etf(num_classes: int, feature_dim: int) -> torch.Tensor:
    """Construct simplex ETF reference vectors with shape (d, K)."""
    if feature_dim < num_classes:
        raise ValueError(
            f"ETF requires feature_dim >= num_classes, got {feature_dim} < {num_classes}."
        )

    basis = torch.randn(feature_dim, num_classes)
    basis, _ = torch.linalg.qr(basis)

    eye = torch.eye(num_classes)
    centering = torch.ones(num_classes, num_classes) / num_classes
    scale = torch.sqrt(torch.tensor(num_classes / (num_classes - 1), dtype=torch.float32))
    return scale * basis @ (eye - centering)


def construct_random_anchors(
    num_classes: int,
    feature_dim: int,
    seed: int | None = None,
) -> torch.Tensor:
    """Construct normalized random reference vectors without ETF geometry."""
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    anchors = torch.randn(feature_dim, num_classes, generator=generator)
    anchors = anchors / anchors.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return anchors


class ETFPerturbation(nn.Module):
    """Construct the fixed reference vector bank used by TSA-MVC."""

    def __init__(
        self,
        K: int,
        d: int,
        epsilon: float = 0.05,
        use_perturbation: bool = True,
        seed: int | None = None,
        mode: str = "etf",
    ) -> None:
        super().__init__()
        self.K = K
        self.d = d
        self.epsilon = epsilon
        self.use_perturbation = use_perturbation
        self.seed = seed
        self.mode = mode

        if mode == "etf":
            base = construct_etf(K, d)
        elif mode == "random":
            base = construct_random_anchors(K, d, seed=seed)
        else:
            raise ValueError(f"Unsupported anchor mode: {mode}")

        anchors = base
        if use_perturbation:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=base.device)
                generator.manual_seed(seed)
            delta = torch.randn(base.shape, generator=generator, device=base.device, dtype=base.dtype)
            delta = delta / delta.norm().clamp_min(1e-8) * base.norm().clamp_min(1e-8)
            self.register_buffer("delta", delta)
            anchors = base + epsilon * delta

        if mode == "random":
            anchors = anchors / anchors.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.register_buffer("M", anchors)

    def forward(self) -> torch.Tensor:
        return self.M

    def get_individual_anchors(self) -> list[torch.Tensor]:
        return [self.M[:, idx] for idx in range(self.K)]

    def extra_repr(self) -> str:
        return (
            f"K={self.K}, d={self.d}, epsilon={self.epsilon}, "
            f"use_perturbation={self.use_perturbation}, seed={self.seed}, mode={self.mode}"
        )
