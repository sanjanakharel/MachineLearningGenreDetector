"""Train an LSTM on saved mel spectrograms: python -m src.train_lstm"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import config

RESULTS_DIR = config.RESULTS_DIR / "lstm"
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
    def __init__(self, track_ids, labels, augment=False, time_pool=4):
        self.track_ids = list(track_ids)
        self.labels = labels
        self.augment = augment
        self.time_pool = time_pool

    def __len__(self):
        return len(self.track_ids)

    def __getitem__(self, index):
        tid = self.track_ids[index]

        spec = np.load(
            SPEC_DIR / f"{tid}.npy",
            allow_pickle=False,
        ).astype(np.float32)

        if (spec.ndim != 2 or spec.shape[0] != config.N_MELS
                or spec.shape[1] == 0 or not np.isfinite(spec).all()):
            raise ValueError(f"Invalid spectrogram for track {tid}: {spec.shape}")
        # Normalize each clip independently.
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)

        if self.augment:
            spec = spec_augment(spec)

        # Average adjacent time frames, including the final partial group.
        # time_pool=1 preserves the original resolution.
        starts = np.arange(0, spec.shape[1], self.time_pool)
        counts = np.minimum(self.time_pool, spec.shape[1] - starts)
        spec = np.add.reduceat(spec, starts, axis=1) / counts[None, :]
        # LSTM input: (time steps, mel bins); loader adds batch dimension.
        x = torch.from_numpy(np.ascontiguousarray(spec.T, dtype=np.float32))
        y = torch.tensor(self.labels[tid], dtype=torch.long)

        return x, y


class GenreLSTM(nn.Module):
    def __init__(self, n_mels, n_classes, hidden_size=128, num_layers=1,
                 dropout=0.3, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(
            n_mels, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * (2 if bidirectional else 1), n_classes),
        )

    def forward(self, x):
        sequence, _ = self.lstm(x)
        # Summarize evidence across all time steps, then produce class logits.
        return self.classifier(sequence.mean(dim=1))


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    predictions = []
    targets = []

    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc="Train" if training else "Evaluate", leave=False):
            x = x.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = loss_fn(logits, y)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience; 0 runs all requested epochs",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--time-pool", type=int, default=4,
                        help="Average adjacent frames; 1 preserves original resolution")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--name", default="lstm")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.patience < 0 or args.num_workers < 0:
        parser.error("--patience and --num-workers cannot be negative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be between 0 and 1, excluding 1")

    if min(args.hidden_size, args.num_layers, args.time_pool) < 1:
        parser.error("Hidden size, layer count and time pooling must be positive")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive and finite")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Weight decay must be nonnegative and finite")
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.name):
        parser.error("Run name must contain only letters, digits, underscores or hyphens")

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
        return DataLoader(
            SpectrogramDataset(ids, labels, augment, args.time_pool),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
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

    model = GenreLSTM(
        config.N_MELS, len(class_names), args.hidden_size, args.num_layers,
        args.dropout, args.bidirectional,
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = config.MODELS_DIR / f"{args.name}.pt"
    history_path = RESULTS_DIR / f"{args.name}_history.csv"

    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError("Run name exists. Choose a different --name to preserve results.")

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
                "class_names": [str(c) for c in class_names],
                "subset": config.SUBSET,
                "split_ids": {"train": [int(i) for i in train_ids],
                              "validation": [int(i) for i in val_ids],
                              "test": [int(i) for i in test_ids]},
                "normalization": "per-clip mean/std before time pooling",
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

