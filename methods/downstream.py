import torch
from torch import nn

from .supervised import Supervised


class FrozenClassifier(Supervised):
    def __init__(self, backbone, stage, num_classes, head=None,
                 head_hidden_dim=None, head_activation="relu", head_norm="none",
                 feature_pool="flatten"):
        
        layers = []
        if hasattr(backbone, "stem"):
            layers.append(backbone.stem)
        layers.append(backbone.stages[:stage])

        if stage == len(backbone.stages) and hasattr(backbone, "bn"):
            layers.extend([backbone.bn, backbone.relu])
        if feature_pool == "gap":
            layers.append(nn.AdaptiveAvgPool2d(1))
        elif feature_pool != "flatten":
            raise ValueError(f"Unknown feature pooling: {feature_pool}")
        layers.append(nn.Flatten(1))
        encoder = nn.Sequential(*layers)
        encoder.requires_grad_(False)
        encoder.eval()

        device = next(encoder.parameters()).device
        with torch.no_grad():
            feature_dim = encoder(torch.zeros(1, 3, 32, 32, device=device)).size(1)

        super().__init__(encoder, feature_dim, num_classes, head,
                         head_hidden_dim, head_activation, head_norm)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self
