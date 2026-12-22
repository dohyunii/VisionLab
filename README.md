# Modular Computer Vision Experiment Framework

This is a **small, educational starter project**.


```bash
python -m pip install -r requirements.txt
python main.py --dataset cifar10 --arch resnet50 --method supervised --epochs 10 --batch_size 128
python main.py --help
```

## Optimizers

Select `--optimizer sgd` (the default) or `--optimizer adamw`.
Both use `--lr` and `--weight_decay`; `--momentum` applies only to SGD.
AdamW uses PyTorch's default betas `(0.9, 0.999)` and epsilon `1e-8`.
The default learning rate is still `0.1`, so set it explicitly for AdamW:

```bash
python main.py --arch mlpmixerS4 --optimizer adamw --lr 0.0003 --weight_decay 0.01
```

Optimizer selection is saved in `config.json`.
The existing milestone learning-rate schedule applies to either optimizer.

## Classification heads

By default, the classifier is linear. Specify one or more hidden widths to
construct an MLP, with the selected activation after each hidden layer.

```bash
python main.py --arch resnet18 --head_hidden_dim 200 200 --head_norm batch
```

Use `--head_norm batch` or `--head_norm layer` to add BatchNorm or LayerNorm
before each hidden-layer activation. The default is `none`.
The same head options apply to
supervised, rotation prediction, and downstream classification.

## Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dohyunii/VisionLab/blob/main/colab.ipynb)

```python
!git clone https://github.com/dohyunii/VisionLab
%cd /content/VisionLab
!pip install -r requirements.txt
```

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!python main.py --dataset cifar10 --arch resnet18 --method supervised \
    --epochs 10 --batch_size 128 \
    --save_dir /content/drive/MyDrive/cv-runs
```

## RotNet downstream classification

Train RotNet and save the best validation backbone for downstream classification.

```bash
python main.py --arch resnet18 --method rotnet --save_weights
```

The backbone is saved as
`<dataset>_<arch>_<method>_backbone.pt` within the run folder.
To evaluate the second residual stage from that saved backbone, run:

```bash
python main.py --arch resnet18 --method rotnet --pretrained_weights runs/<run>/cifar10_resnet18_rotnet_backbone.pt --epochs 50 --lr 0.01 --head_hidden_dim 200 200 --head_norm batch
```

For ResNet and PreActResNet, the downstream classifier
uses flattened feature maps by default. Use `--feature_pool gap` for global
average pooling. It freezes the encoder including batch
normalization, and trains with the original CIFAR class labels. The standard
`--epochs`, `--lr`, head options, and optimizer arguments configure downstream
training when `--pretrained_weights` is supplied. The best validation classifier
is evaluated on the test set. Keep the dataset, seed, and validation fraction
consistent with pretraining.

Downstream metrics and plots are written in the run's `downstream/` folder.

## Saved outputs

By default, datasets are downloaded once into a shared `data/` folder inside
`--save_dir`. Experiments reuse this folder instead of keeping a copy per run.
An explicit `--data_dir` overrides this location; use `--data_dir ./data` to reuse
datasets downloaded with the previous default.

```text
runs/
├── data/                       # Shared CIFAR files
└── <dataset>_<arch>_<method>_<timestamp>/
    ├── config.json             # Arguments, including the resolved dataset path
    ├── history.csv             # One row per completed epoch
    ├── training_curves.png     # Training and validation curves with final test points
    ├── test_metrics.json       # Final test loss and accuracy
    ├── <dataset>_<arch>_<method>_backbone.pt  # Optional best pretrained backbone
    └── downstream/            # Optional classification history, plot and test metrics
```

By default, the CIFAR training set is split into 45,000 training images and
5,000 validation images using `--seed`. Use `--val_fraction` to change the
validation proportion. Training images use the method's augmentations, while
validation and the official 10,000-image test set use normalization only
after conversion to tensors.

`history.csv` records `epoch`, `train_loss`, `train_accuracy`, `val_loss`,
`val_accuracy`, and the `learning_rate` used during that epoch. History and plots
are updated after each epoch. After training, the model from the epoch with the
highest validation accuracy is evaluated once on the official test set. Ties
are resolved in favor of the first such epoch. The selected epoch, validation
accuracy, test loss, and test accuracy are written to `test_metrics.json`.
The test loss and accuracy are also plotted as individual points at the selected epoch.
The selected model weights are retained in CPU memory during training.
Accuracy is stored as a fraction from 0 to 1 and displayed as a percentage in
the console and plots.

The Colab command above stores both the shared dataset and experiment outputs
in Google Drive. Unless `--save_weights` is used, model weights are kept in
memory and discarded when the program exits. Optimizer state is kept in memory.
