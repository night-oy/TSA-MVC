import numpy as np

class DynamicScheduler:
    def __init__(self, config):
        self.config = config
        
    def get_lambda1(self, epoch):
        """Exponentially decay the contrastive-loss coefficient."""
        decay = self.config.lambda1_decay ** (epoch / self.config.T_decay)
        return self.config.lambda1_init * decay
    
    def get_xi(self, epoch):
        """Linearly increase the confidence threshold."""
        ratio = min(1.0, epoch / self.config.epochs)
        return self.config.xi_min + (self.config.xi_max - self.config.xi_min) * ratio
