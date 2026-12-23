from copy import copy
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.491, 0.482, 0.447), (0.247, 0.244, 0.262)),
    "cifar100": ((0.507, 0.487, 0.441), (0.268, 0.257, 0.276)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
DATASETS = {
    "cifar10": datasets.CIFAR10,
    "cifar100": datasets.CIFAR100,
}


class TwoViewTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


def load_dataset(
    name, batch_size, method, data_dir="./data", num_workers=2,
    pin_memory=False, val_fraction=0.1, seed=42, s=1.0,
):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    mean, std = STATS[name]
    operations = []
    if method == "supervised":
        operations.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    elif method == "simclr":
        operations.extend([
            transforms.RandomResizedCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(
                    brightness=0.8 * s,
                    contrast=0.8 * s,
                    saturation=0.8 * s,
                    hue=0.2 * s,
                )
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
        ])
        if name != "cifar10":
            operations.append(
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3)
                ], p=0.5)
            )
    
    evaluation_operations = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    train_transform = transforms.Compose(operations + evaluation_operations)
    eval_transform = transforms.Compose(evaluation_operations)
    if method == "simclr":
        train_transform = TwoViewTransform(train_transform)
        eval_transform = train_transform

    dataset = DATASETS[name](root=str(Path(data_dir)), train=True, download=True, transform=train_transform)
    val_size = int(len(dataset) * val_fraction)
    if not 0 < val_size < len(dataset):
        raise ValueError("Validation split must leave at least one image in each split")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()

    # Share the CIFAR data in memory while applying different transforms.
    val_dataset = copy(dataset)
    val_dataset.transform = eval_transform
    train_dataset = Subset(dataset, indices[val_size:])
    val_dataset = Subset(val_dataset, indices[:val_size])
    test_dataset = DATASETS[name](root=str(Path(data_dir)), train=False, download=True, transform=eval_transform)

    loader_options = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    return train_loader, val_loader, test_loader, len(dataset.classes)
