import torch.nn.functional as F
from torch import nn
from .heads import build_head


class Supervised(nn.Module):
    def __init__(
        self,
        backbone,
        feature_dim,
        num_classes,
        head=None,
        head_hidden_dim=None,
        head_activation="relu",
        head_norm="none",
    ):
        super().__init__()
        self.backbone = backbone
        self.head = build_head(feature_dim, num_classes, head, head_hidden_dim,
                               head_activation, head_norm)

    def forward(self, images):
        return self.head(self.backbone(images))

    def training_step(self, batch):
        images, labels = batch
        logits = self(images)
        loss = F.cross_entropy(logits, labels)

        accuracy = (logits.argmax(dim=1) == labels).float().mean()

        return {
            "loss": loss,
            "batch_size": images.size(0),
            "metrics": {
                "accuracy": accuracy.detach()
            }
        }

    def evaluation_step(self, batch):
        return self.training_step(batch)
