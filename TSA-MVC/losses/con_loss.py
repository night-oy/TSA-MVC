import torch
import torch.nn.functional as F

def contrastive_neighbor_loss(Z, S, tau_c=0.2):
    """Compute graph-weighted contrastive loss over a mini-batch."""
    sim = (Z @ Z.T) / tau_c
    # Normalize each sample's similarities across the mini-batch.
    log_prob = F.log_softmax(sim, dim=1)
    loss = - (S * log_prob).sum() / (S.sum() + 1e-8)
    return loss
