import torch
import torch.nn as nn

class DenseLayer(nn.Sequential):
    def __init__(self, in_channels, growth_rate, bottleneck):
        if bottleneck:
            expansion = growth_rate * 4
            super().__init__(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, expansion, kernel_size=1, padding=0, bias=False),

                nn.BatchNorm2d(expansion),
                nn.ReLU(inplace=True),
                nn.Conv2d(expansion, growth_rate, kernel_size=3, padding=1, bias=False)
            )
        else:
            super().__init__(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)
            )

class DenseBlock(nn.Module):
    def __init__(self, in_channels: int, n_layers: int, growth_rate: int = 16, bottleneck=True):
        super().__init__()

        self.layers = nn.ModuleList([DenseLayer(in_channels + i * growth_rate, growth_rate, bottleneck) for i in range(n_layers)])

    def forward(self, x):
        h = [x]
        for layer in self.layers:
            h.append(layer(torch.cat(h, dim=1)))
        return torch.cat(h, dim=1)

class DenseNet(nn.Sequential):
  def __init__(self, layers: list, growth_rate: int = 16,
               stem_channels=32, stem_kernel=7, stem_stride=2, max_pool=True,
               bottleneck=True, compression_factor: float = 1.0):
    super().__init__()

    self.in_channels = stem_channels

    if max_pool:
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, kernel_size=stem_kernel, stride=stem_stride, padding=(stem_kernel - 1) // 2, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
    else:
        self.stem = nn.Conv2d(3, stem_channels, kernel_size=stem_kernel, stride=stem_stride, padding=(stem_kernel - 1) // 2, bias=False)

    self.stages = nn.Sequential()
    for idx, n_blocks in enumerate(layers):
        self.stages.append(DenseBlock(self.in_channels, n_blocks, growth_rate, bottleneck=bottleneck))
        self.in_channels += n_blocks * growth_rate
        if idx != len(layers) - 1: # transition layer
            out_channels = int(compression_factor * self.in_channels)
            self.stages.append(nn.Sequential(
                nn.BatchNorm2d(self.in_channels),
                nn.ReLU(inplace=True), # ???
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, bias=False),
                nn.AvgPool2d(kernel_size=2, stride=2)
            ))
            self.in_channels = out_channels

    self.features = nn.Sequential(
        nn.BatchNorm2d(self.in_channels),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(1),
    )
    self.feature_dim = self.in_channels

  def forward_features(self, x, stage=None):
    if stage is None:
        return self(x)
    num_blocks = (len(self.stages) + 1) // 2
    if not 1 <= stage <= num_blocks:
        raise ValueError("stage must be between 1 and the number of dense blocks")
    x = self.stages[:2 * stage - 1](self.stem(x))
    if stage == num_blocks:
        x = self.features[:2](x)
    return x


def densenet121():
    return DenseNet(
        layers=[6, 12, 24, 16],
        growth_rate=32,
        stem_channels=64,
        stem_kernel=3,
        stem_stride=1,
        max_pool=False,
        bottleneck=True,
        compression_factor=0.5,
    )
