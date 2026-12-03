import torch
import torch.nn as nn
import torch.nn.functional as F

class ViewEncoder(nn.Module):
    """Encode one view into a normalized representation."""
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, p=2, dim=1)

class MultiViewEncoder(nn.Module):
    """Container for view-specific encoders."""
    def __init__(self, view_dims, hidden_dims, output_dim):
        super().__init__()
        self.encoders = nn.ModuleList()
        for dim in view_dims:
            # Use compact hidden layers for low-dimensional inputs.
            if dim < 64:
                current_hidden = [64, 64]
            else:
                current_hidden = hidden_dims
            self.encoders.append(ViewEncoder(dim, current_hidden, output_dim))
        self.output_dim = output_dim    
    
    def forward(self, views):
        """
        Args:
            views: List of Tensors, each shape (N, d_v)
        Returns:
            Z_list: List of normalized view-specific representations.
        """
        return [encoder(v) for v, encoder in zip(views, self.encoders)]
