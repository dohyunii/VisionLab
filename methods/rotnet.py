import torch
import torch.nn.functional as F
from torch import nn
from .heads import build_head


class RotNet(nn.Module):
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
        self.head = build_head(feature_dim, 4, head, head_hidden_dim,
                               head_activation, head_norm)
    
    def forward(self, images):
        return self.head(self.backbone(images))

    def training_step(self, batch):
        images, _ = batch
        batch_size = images.size(0)
        images = torch.cat((images, torch.rot90(images, 1, [2, 3])), 0)
        images = torch.cat((images, torch.rot90(images, 2, [2, 3])), 0)

        rot_labels = torch.arange(4, device=images.device).repeat_interleave(batch_size)
        logits = self(images)
        loss = F.cross_entropy(logits, rot_labels)

        accuracy = (logits.argmax(dim=1) == rot_labels).float().mean()

        return {
            "loss": loss,
            "batch_size": 4 * batch_size,
            "metrics": {
                "accuracy": accuracy.detach()
            }
        }

    def evaluation_step(self, batch):
        return self.training_step(batch)
