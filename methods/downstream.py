import torch
from torch import nn
from torch.nn import functional as F

from .supervised import Supervised


class FeatureExtractor(nn.Module):
    def __init__(self, backbone, stage=None, feature_pool="flatten", input_size=32):
        super().__init__()
        if feature_pool not in ("flatten", "gap"):
            raise ValueError(f"Unknown feature pooling: {feature_pool}")
        self.backbone = backbone
        self.stage = stage
        self.feature_pool = feature_pool
        self.input_size = (input_size, input_size)

    def forward(self, images):
        if images.shape[-2:] != self.input_size:
            images = F.interpolate(images, size=self.input_size, mode="bilinear",
                                   align_corners=False, antialias=True)
        features = self.backbone.forward_features(images, stage=self.stage)
        if self.feature_pool == "gap":
            if features.ndim == 4:
                return features.mean(dim=(2, 3))
            if features.ndim == 3:
                return features.mean(dim=1)
        return features.flatten(1)


class FrozenClassifier(Supervised):
    def __init__(self, backbone, stage, num_classes,
                 head_hidden_dim=None, head_activation="relu", head_norm="none",
                 feature_pool="flatten", input_size=32):
        encoder = FeatureExtractor(backbone, stage, feature_pool, input_size)
        encoder.requires_grad_(False)
        encoder.eval()

        parameter = next(encoder.parameters())
        with torch.no_grad():
            sample = parameter.new_zeros((1, 3, input_size, input_size))
            feature_dim = encoder(sample).size(1)

        super().__init__(encoder, feature_dim, num_classes,
                         head_hidden_dim, head_activation, head_norm)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self
