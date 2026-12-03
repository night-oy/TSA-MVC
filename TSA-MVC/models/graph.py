import torch
import torch.nn.functional as F

class WCGManager:
    """Maintain the topology graph used during training."""
    def __init__(self, N, K, config):
        """
        Args:
            N: Number of samples.
            K: Number of clusters.
            config: Training configuration.
        """
        self.N = N
        self.K = K
        self.config = config
        
        self.S = None
        self.A_raw = None
        self.device = config.device
        
    def build_initial_graph(self, Z_list):
            Z_list = [Z.to(self.device) for Z in Z_list]
            N = Z_list[0].size(0)
            A_bar = torch.zeros(N, N, device=self.device)
            
            # Average pairwise similarities across views.
            for Z in Z_list:
                A_bar += Z @ Z.T  
            A_bar /= len(Z_list)
            
            # Retain nonnegative affinities.
            A_bar = torch.clamp(A_bar, min=0.0)
            
            # Use the row-wise k-th largest affinity as the threshold.
            k = min(self.config.k_graph, N-1)
            threshold = torch.topk(A_bar, k, dim=1)[0][:, -1].unsqueeze(1)
            
            # Retain entries strictly larger than the threshold.
            S = torch.where(A_bar > threshold, A_bar, torch.zeros_like(A_bar))
            
            # Average the two directed affinities.
            S = (S + S.T) / 2
            
            self.A_raw = A_bar.clone()
            self.S = S
            return S
        
    def update_by_momentum(self, P):
        """Update the graph by momentum using assignment similarity."""
        with torch.no_grad():
            PTP = P @ P.T

            # Retain the top-k assignment similarities per row.
            k = min(self.config.k_graph, self.N-1)
            topk_vals, topk_idx = torch.topk(PTP, k, dim=1)
            PTP_sparse = torch.zeros_like(PTP)
            PTP_sparse.scatter_(1, topk_idx, topk_vals)
            
            # Blend the current graph with the new sparse graph.
            self.S = self.config.eta * self.S + (1 - self.config.eta) * PTP_sparse
    
    def reset_partial(self):
        """Blend the current graph with the raw affinity matrix."""
        with torch.no_grad():
            self.S = 0.8 * self.S + 0.2 * self.A_raw
    
    def get_normalized(self):
        """Return the row-normalized topology graph."""
        row_sum = self.S.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return self.S / row_sum
    
    def get_laplacian(self):
        """Return the unnormalized graph Laplacian."""
        D = torch.diag(self.S.sum(dim=1))
        return D - self.S
