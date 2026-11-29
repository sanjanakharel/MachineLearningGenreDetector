"""Train and evaluate ResNet18 on FMA mel spectrograms."""

import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from . import config

RESULTS_DIR = config.RESULTS_DIR / "resnet"
from .data import get_labels, get_split_ids, load_tracks
from .evaluate import evaluate, plot_loss_curves
from .make_spectrograms import SPEC_DIR


def spec_augment(spec, max_freq=16, max_time=40):
    """Mask random frequency and time bands during training."""
    spec = spec.copy()

    for axis, maximum in ((0, max_freq), (1, max_time)):
        size = spec.shape[axis]
        width = np.random.randint(0, min(maximum, size) + 1)

        if width == 0:
            continue

        start = np.random.randint(0, size - width + 1)

        if axis == 0:
            spec[start:start + width, :] = 0
        else:
            spec[:, start:start + width] = 0

    return spec


class SpectrogramDataset(Dataset):
    def __init__(self, track_ids, labels, augment=False):
        self.track_ids = list(track_ids)
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.track_ids)

    def __getitem__(self, index):
        tid = self.track_ids[index]

        spec = np.load(
            SPEC_DIR / f"{tid}.npy",
            allow_pickle=False,
        ).astype(np.float32)

        # Normalize each clip independently.
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)

        if self.augment:
            spec = spec_augment(spec)

        # ResNet18 takes three input channels.
        x = torch.from_numpy(spec).unsqueeze(0).repeat(3, 1, 1)
        y = torch.tensor(self.labels[tid], dtype=torch.long)

        return x, y


def build_model(n_classes, pretrained=False, dropout=0.3):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, n_classes),
    )

    return model


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    predictions = []
    targets = []

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            predictions.append(logits.argmax(dim=1).detach().cpu())
            targets.append(y.detach().cpu())

    predictions = torch.cat(predictions).numpy()
    targets = torch.cat(targets).numpy()

    mean_loss = total_loss / len(loader.dataset)
    accuracy = float((predictions == targets).mean())

    return mean_loss, accuracy, predictions, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience; 0 runs all requested epochs",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--name", default="resnet18")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.patience < 0 or args.num_workers < 0:
        parser.error("--patience and --num-workers cannot be negative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be between 0 and 1, excluding 1")

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(config.RANDOM_SEED)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    tracks = load_tracks()
    available = {
        int(path.stem)
        for path in SPEC_DIR.glob("*.npy")
        if path.stem.isdigit()
    }

    if not available:
        raise RuntimeError(
            "No spectrograms found. Run python -m src.make_spectrograms first."
        )

    original_count = len(tracks)
    tracks = tracks[tracks.index.isin(available)].copy()
    print(f"Using {len(tracks)} of {original_count} metadata tracks.")

    train_ids, val_ids, test_ids = get_split_ids(tracks)

    for name, ids in (
        ("training", train_ids),
        ("validation", val_ids),
        ("test", test_ids),
    ):
        if len(ids) == 0:
            raise RuntimeError(
                f"The {name} split is empty. Generate more spectrograms."
            )

    if len(train_ids) < 2:
        raise RuntimeError("Training requires at least two tracks.")

    genres = get_labels(tracks)

    # Establish the output classes using training labels.
    encoder = LabelEncoder().fit(genres.loc[train_ids])
    class_names = list(encoder.classes_)

    unknown = set(genres.unique()) - set(class_names)
    if unknown:
        raise RuntimeError(
            f"Genres missing from training data: {sorted(unknown)}. "
            "Generate spectrograms for the full dataset."
        )

    labels = dict(zip(genres.index, encoder.transform(genres)))

    def make_loader(ids, augment=False, shuffle=False):
        # BatchNorm cannot train on a batch containing only one sample
        # after the final spatial downsampling.
        batch_size = max(2, args.batch_size) if shuffle else args.batch_size

        return DataLoader(
            SpectrogramDataset(ids, labels, augment),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=shuffle and len(ids) % batch_size == 1,
        )

    train_loader = make_loader(train_ids, args.augment, True)
    val_loader = make_loader(val_ids)
    test_loader = make_loader(test_ids)

    print(
        f"Train: {len(train_ids)} | "
        f"Validation: {len(val_ids)} | "
        f"Test: {len(test_ids)} | "
        f"Genres: {len(class_names)}"
    )

    model = build_model(
        len(class_names),
        pretrained=args.pretrained,
        dropout=args.dropout,
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = config.MODELS_DIR / f"{args.name}.pt"
    history_path = RESULTS_DIR / f"{args.name}_history.csv"

    best_val_loss = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]

        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )

        val_loss, val_acc, _, _ = run_epoch(
            model, val_loader, loss_fn, device
        )

        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError("Non-finite loss encountered during training.")

        scheduler.step()

        history.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        pd.DataFrame(history).to_csv(history_path, index=False)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_acc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch,
                "val_loss": val_loss,
                "arguments": vars(args),
                "sample_rate": config.SAMPLE_RATE,
                "clip_seconds": config.CLIP_SECONDS,
                "n_mels": config.N_MELS,
            }, checkpoint_path)

        else:
            bad_epochs += 1

            if args.patience and bad_epochs >= args.patience:
                print("Early stopping.")
                break

    plot_loss_curves(
        [row["train_loss"] for row in history],
        [row["val_loss"] for row in history],
        args.name,
        output_dir=RESULTS_DIR,
    )

    # Evaluate the checkpoint selected by validation loss.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_pred, test_true = run_epoch(
        model, test_loader, loss_fn, device
    )

    print(f"\nBest checkpoint: epoch {checkpoint['epoch']}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    evaluate(
        test_true,
        test_pred,
        class_names,
        f"{args.name}_test",
        output_dir=RESULTS_DIR,
    )

    print(f"\nSaved model: {checkpoint_path}")
    print(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()