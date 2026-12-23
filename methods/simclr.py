import torch
import torch.nn.functional as F
from torch import nn
from .heads import build_head


class SimCLR(nn.Module):
    def __init__(
        self,
        backbone,
        feature_dim,
        num_classes,
        head=None,
        head_hidden_dim=None,
        head_activation="relu",
        head_norm="none",
        temp=1.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.projection_head = build_head(feature_dim, 4, head, head_hidden_dim,
                               head_activation, head_norm)
    
    def forward(self, images):
        return self.projection_head(self.backbone(images))

    def auto_augmentation(self, image):
        pass

    def training_step(self, batch):
        images, _ = batch
        

    def evaluation_step(self, batch):
        pass
