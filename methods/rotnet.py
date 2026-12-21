import torch
import torch.nn.functional as F
from torch import nn


class RotNet(nn.Module):
    def __init__(
        self,
        backbone,
        feature_dim,
        num_classes,
        head="linear",
        head_hidden_dim=None,
        head_activation="relu"
    ):
        super().__init__()
        self.backbone = backbone
        if head == "linear":
            self.head = nn.Linear(feature_dim, 4)
        elif head == "mlp":
            hidden_dim = feature_dim if head_hidden_dim is None else head_hidden_dim
            activations = {"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}
            if head_activation not in activations:
                raise ValueError(f"Unknown head activation: {head_activation}")
            self.head = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                activations[head_activation](),
                nn.Linear(hidden_dim, 4),
            )
        else:
            raise ValueError(f"Unknown head: {head}")
    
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