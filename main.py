import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import torch
from architectures import ARCHITECTURES, load_arch
from datasets import DATASETS, load_dataset
from methods import METHODS, load_method
from methods.downstream import FrozenClassifier
from utils import move_to_device, save_training_curves, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Modular computer-vision training")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="cifar10")
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), required=True)
    parser.add_argument("--method", choices=sorted(METHODS), default="supervised")
    parser.add_argument("--head_hidden_dim", type=int, nargs="+", default=None,
                        help="MLP hidden widths; omit for a linear head")
    parser.add_argument("--head_activation", choices=["tanh", "gelu", "relu"], default="relu")
    parser.add_argument("--head_norm", choices=["none", "batch", "layer"], default="none",
                        help="Normalization for each hidden layer")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_fraction", type=float, default=0.1,
                        help="Fraction of training images used for validation")
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Dataset directory (default: a shared data/ folder inside --save_dir)",
    )
    parser.add_argument("--save_dir", type=str, default="./runs")
    parser.add_argument("--save_weights", action="store_true", help="Save the best pretrained backbone")
    parser.add_argument("--pretrained_weights", type=str, default=None,
                        help="Load a saved backbone and run downstream training only")
    parser.add_argument("--feature_pool", choices=["flatten", "gap"], default="flatten",
                        help="Downstream feature aggregation")
    parser.add_argument("--feature_stage", type=int, default=None,
                        help="Downstream stage or block (1-based); omit for final features")
    args = parser.parse_args()
    if args.head_hidden_dim is not None and any(dim <= 0 for dim in args.head_hidden_dim):
        parser.error("--head_hidden_dim values must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not 0 < args.val_fraction < 1:
        parser.error("--val_fraction must be between 0 and 1")
    if args.feature_stage is not None and args.feature_stage < 1:
        parser.error("--feature_stage must be at least 1")
    return args


def run_epoch(method, loader, device, optimizer=None):
    training = optimizer is not None
    method.train(training)
    step = method.training_step if training else method.evaluation_step
    total_loss = 0.0
    total_samples = 0
    metric_sums = defaultdict(float)
    metric_counts = defaultdict(int)

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = move_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            result = step(batch)
            loss = result["loss"]
            size = result["batch_size"]

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * size
            total_samples += size
            for name, value in result["metrics"].items():
                metric_sums[name] += float(value) * size
                metric_counts[name] += size

    if total_samples == 0:
        raise ValueError("Dataset split contains no samples")
    metrics = {"loss": total_loss / total_samples}
    metrics.update({name: value / metric_counts[name] for name, value in metric_sums.items()})
    return metrics


def format_metrics(metrics):
    return " ".join(
        f"{name}={value:.2%}" if name.endswith("_accuracy") else f"{name}={value:.4f}"
        for name, value in metrics.items()
    )


def get_loaders(args, device, method):
    train_loader, val_loader, test_loader, num_classes = load_dataset(
        name=args.dataset,
        batch_size=args.batch_size,
        method=method,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"Dataset sizes: train={len(train_loader.dataset)}, "
          f"validation={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def fit_and_test(method, loaders, device, args, run_dir, epochs, lr, plot_title):
    train_loader, val_loader, test_loader = loaders
    parameters = [parameter for parameter in method.parameters() if parameter.requires_grad]
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=sorted({int(epochs * fraction) for fraction in (0.5, 0.75)} - {0}),
        gamma=0.1
    )

    history = []
    history_path = run_dir / "history.csv"
    history_fields = ["epoch", "train_loss", "learning_rate"]
    best_val_accuracy = float("-inf")
    best_epoch = None
    best_state = None

    for epoch in range(1, epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(method, train_loader, device, optimizer)
        val_metrics = run_epoch(method, val_loader, device)
        scheduler.step()

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch
            # Copy parameters and buffers to CPU memory independently of the live model.
            best_state = method.state_dict()
            for name, value in best_state.items():
                best_state[name] = value.to("cpu", copy=True)

        metrics = {f"train_{name}": value for name, value in train_metrics.items()}
        metrics.update({f"val_{name}": value for name, value in val_metrics.items()})
        epoch_metrics = {
            "epoch": epoch,
            **metrics,
            "learning_rate": learning_rate,
        }
        history.append(epoch_metrics)
        new_fields = [name for name in epoch_metrics if name not in history_fields]
        if epoch == 1 or new_fields:
            history_fields[-1:-1] = new_fields
            with history_path.open("w", newline="", encoding="utf-8") as history_file:
                writer = csv.DictWriter(history_file, fieldnames=history_fields)
                writer.writeheader()
                writer.writerows(history)
        else:
            with history_path.open("a", newline="", encoding="utf-8") as history_file:
                csv.DictWriter(history_file, fieldnames=history_fields).writerow(epoch_metrics)
        save_training_curves(
            history, run_dir / "training_curves.png",
            title=plot_title,
        )
        print(f"Epoch {epoch}/{epochs}: {format_metrics(metrics)} lr={learning_rate:g}")

    if best_state is None:
        raise RuntimeError("No model was selected by validation accuracy")
    method.load_state_dict(best_state)
    print(f"Best validation accuracy: {best_val_accuracy:.2%} (epoch {best_epoch})")
    test_metrics = run_epoch(method, test_loader, device)
    test_metrics = {f"test_{name}": value for name, value in test_metrics.items()}
    test_results = {"epoch": best_epoch, "best_val_accuracy": best_val_accuracy, **test_metrics}
    (run_dir / "test_metrics.json").write_text(
        json.dumps(test_results, indent=2), encoding="utf-8",
    )
    save_training_curves(history, run_dir / "training_curves.png", title=plot_title, test_metrics=test_results)
    print(f"Final test: {format_metrics(test_metrics)}")

    print(f"Saved history, test metrics, and plots to: {run_dir}")


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data_dir = Path(args.data_dir) if args.data_dir is not None else Path(args.save_dir) / "data"
    args.data_dir = str(data_dir.resolve())
    print(f"Shared dataset directory: {args.data_dir}")

    backbone, feature_dim = load_arch(args.arch)
    if args.pretrained_weights:
        checkpoint = torch.load(args.pretrained_weights, map_location="cpu", weights_only=True)
        if checkpoint["arch"] != args.arch:
            raise ValueError(f"Checkpoint architecture is {checkpoint['arch']}, expected {args.arch}")
        backbone.load_state_dict(checkpoint["backbone_state_dict"])
        print(f"Loaded pretrained backbone: {args.pretrained_weights}")
        del checkpoint

    run_name = (
        f"{args.dataset}_{args.arch}_{args.method}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir = Path(args.save_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    if not args.pretrained_weights:
        *loaders, num_classes = get_loaders(args, device, args.method)
        method = load_method(
            name=args.method,
            backbone=backbone,
            feature_dim=feature_dim,
            num_classes=num_classes,
            head_hidden_dim=args.head_hidden_dim,
            head_activation=args.head_activation,
            head_norm=args.head_norm,
        ).to(device)
        plot_title = f"{args.arch} · {args.dataset.upper()} · {args.method.capitalize()}"
        fit_and_test(method, loaders, device, args, run_dir, args.epochs, args.lr, plot_title)
        del loaders, method

    if args.save_weights:
        weights_path = run_dir / f"{args.dataset}_{args.arch}_{args.method}_backbone.pt"
        torch.save({
            "arch": args.arch,
            "dataset": args.dataset,
            "backbone_state_dict": {name: value.cpu() for name, value in backbone.state_dict().items()},
        }, weights_path)
        print(f"Saved pretrained backbone: {weights_path}")

    if args.pretrained_weights:
        set_seed(args.seed)
        *loaders, num_classes = get_loaders(args, device, "supervised")
        input_size = 224 if args.arch in ("vitB16", "vitL32", "mlpmixerB16", "mlpmixerL32") else 32
        classifier = FrozenClassifier(
            backbone, args.feature_stage, num_classes,
            args.head_hidden_dim, args.head_activation, args.head_norm,
            feature_pool=args.feature_pool, input_size=input_size,
        ).to(device)
        downstream_dir = run_dir / "downstream"
        downstream_dir.mkdir()
        feature_level = "final features" if args.feature_stage is None else f"stage {args.feature_stage}"
        plot_title = f"{args.arch} · {args.dataset.upper()} · Downstream {feature_level} ({args.feature_pool})"
        print(f"Downstream classification using frozen {feature_level} ({args.feature_pool})")
        fit_and_test(classifier, loaders, device, args, downstream_dir,
                     args.epochs, args.lr, plot_title)

if __name__ == "__main__":
    main(parse_args())
