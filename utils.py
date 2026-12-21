import random
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history, path, title=None):
    """Save training and validation curves without requiring a display."""
    has_accuracy = any("train_accuracy" in row or "val_accuracy" in row for row in history)
    figure = Figure(figsize=(10 if has_accuracy else 5, 4))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2 if has_accuracy else 1, squeeze=False)[0]
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Loss")
    if has_accuracy:
        axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy", ylim=(0, 100))

    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split, label in (("train", "Training"), ("val", "Validation")):
            key = f"{split}_{metric}"
            rows = [row for row in history if key in row]
            if not rows:
                continue
            epochs = [row["epoch"] for row in rows]
            scale = 100 if metric == "accuracy" else 1
            values = [scale * row[key] for row in rows]
            axis.plot(epochs, values, label=label, linewidth=1.5, marker="." if len(rows) == 1 else "")
    # History records the LR used in each epoch. A transition in epoch N means
    # the scheduler changed the LR at the end of the preceding recorded epoch.
    lr_changes = [
        previous["epoch"]
        for previous, current in zip(history, history[1:])
        if previous.get("learning_rate") is not None
        and current.get("learning_rate") is not None
        and previous["learning_rate"] != current["learning_rate"]
    ]
    for axis in axes:
        axis.grid(alpha=0.3)
        for index, epoch in enumerate(lr_changes):
            axis.axvline(
                epoch, color="0.45", linestyle="--", linewidth=1,
                label="LR change (end of epoch)" if index == 0 else "_nolegend_",
            )
        axis.legend(fontsize=8)
    if title:
        figure.suptitle(title, fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.93) if title else (0, 0, 1, 1))
    figure.savefig(path, dpi=150)
    figure.clear()


def move_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)

    if isinstance(batch, (list, tuple)):
        return type(batch)(
            move_to_device(x, device) for x in batch
        )

    if isinstance(batch, dict):
        return {
            k: move_to_device(v, device)
            for k, v in batch.items()
        }

    return batch
