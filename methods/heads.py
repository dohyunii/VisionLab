from torch import nn
from torch.nn import functional as F


class HeadBatchNorm(nn.BatchNorm1d):
    def forward(self, features):
        if self.training and features.size(0) == 1:
            # Use running statistics when a final batch has only one sample.
            return F.batch_norm(features, self.running_mean, self.running_var,
                                self.weight, self.bias, training=False, eps=self.eps)
        return super().forward(features)


def build_head(feature_dim, num_classes, head=None, head_hidden_dim=None,
               head_activation="relu", head_norm="none"):
    if head not in (None, "linear", "mlp"):
        raise ValueError(f"Unknown head: {head}")
    if head == "linear" or (head is None and head_hidden_dim is None):
        return nn.Linear(feature_dim, num_classes)

    if head_hidden_dim is None:
        hidden_dims = [feature_dim]
    elif isinstance(head_hidden_dim, int):
        hidden_dims = [head_hidden_dim]
    else:
        hidden_dims = list(head_hidden_dim)

    if any(dim <= 0 for dim in hidden_dims):
        raise ValueError("Head hidden dimensions must be positive")
    activations = {"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}
    if head_activation not in activations:
        raise ValueError(f"Unknown head activation: {head_activation}")
    normalizations = {"none": None, "batch": HeadBatchNorm, "layer": nn.LayerNorm}
    if head_norm not in normalizations:
        raise ValueError(f"Unknown head normalization: {head_norm}")
    normalization = normalizations[head_norm]

    layers = []
    in_dim = feature_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, hidden_dim))
        if normalization is not None:
            layers.append(normalization(hidden_dim))
        layers.append(activations[head_activation]())
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, num_classes))
    return nn.Sequential(*layers)
