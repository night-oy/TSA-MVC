import torch

def balance_loss(P):
    """Return the negative entropy of the batch-mean assignments."""
    mean_p = P.mean(dim=0)
    # Minimizing negative entropy encourages balanced assignment mass.
    entropy = - (mean_p * torch.log(mean_p + 1e-8)).sum()
    return -entropy
