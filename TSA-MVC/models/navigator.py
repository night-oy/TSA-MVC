import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologicalNavigator(nn.Module):
    """Compute topology-guided soft assignments."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tau1 = config.tau1
        self.alpha = config.alpha

    def forward(self, Z, M, S_norm):
        """
        Args:
            Z: fused representations, shape (N, d)
            M: perturbed ETF reference vector bank, shape (d, K)
            S_norm: row-normalized topology graph, shape (N, N)
        Returns:
            p: topology-guided soft assignments, shape (N, K)
            q: individual assignment distributions, shape (N, K)
        """
        logits = Z @ M / self.tau1
        q = F.softmax(logits, dim=1)

        if getattr(self.config, "use_topology_smoothing", True):
            neighbor_q = S_norm @ q
            p = self.alpha * q + (1 - self.alpha) * neighbor_q
        else:
            p = q

        return p, q

    def compute_js_divergence(self, p, q):
        """Compute Jensen-Shannon divergence for each sample."""
        m = 0.5 * (p + q)
        kl_pm = F.kl_div(torch.log(m + 1e-10), p, reduction="none").sum(dim=1)
        kl_qm = F.kl_div(torch.log(m + 1e-10), q, reduction="none").sum(dim=1)
        js = 0.5 * (kl_pm + kl_qm)
        return js

    def compute_sample_weights(self, p, q, xi_t):
        """Compute sample reliability weights."""
        js = self.compute_js_divergence(p, q)
        consistency = 1.0 - js

        max_p, _ = p.max(dim=1)
        confidence = torch.min(torch.ones_like(max_p), max_p / xi_t)
        confidence = confidence ** self.config.beta

        weights = consistency * confidence
        return weights
