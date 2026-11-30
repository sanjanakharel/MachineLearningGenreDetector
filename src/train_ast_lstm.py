"""Train a pretrained AST -> temporal BiLSTM -> music genre classifier.

Run from the repository root:
    python -m src.train_ast_lstm --epochs 50 --name ast_lstm_small_50

The pretrained transformer provides contextual patch features. Frequency
patches are averaged at each time position; the remaining chronological
sequence is passed through a newly trained bidirectional LSTM.
"""
import argparse
import json
import math
import random
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    ASTConfig, ASTFeatureExtractor, ASTModel,
    get_cosine_schedule_with_warmup,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from . import config
from .data import get_labels, get_split_ids, load_tracks
from .evaluate import evaluate, plot_loss_curves

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
CROP = 10 * SR


def patches_to_time_sequence(patches, n_frequency, n_time):
    """Restore AST's frequency-major patch grid, then pool frequency only."""
    if patches.ndim != 3 or patches.shape[1] != n_frequency * n_time:
        raise ValueError(f"Unexpected AST patch shape: {tuple(patches.shape)}")
    return patches.reshape(
        patches.shape[0], n_frequency, n_time, patches.shape[-1]
    ).mean(dim=1)


class ASTLSTM(nn.Module):
    def __init__(self, backbone, hidden_size=128, num_layers=1, dropout=0.3):
        super().__init__()
        self.audio_spectrogram_transformer = backbone
        self.config = backbone.config
        self.head_config = dict(hidden_size=hidden_size, num_layers=num_layers,
                                dropout=dropout)
        cfg = self.config
        self.n_frequency = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
        self.n_time = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        self.input_norm = nn.LayerNorm(cfg.hidden_size)
        self.lstm = nn.LSTM(
            input_size=cfg.hidden_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2), nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, cfg.num_labels),
        )

    def forward(self, input_values):
        outputs = self.audio_spectrogram_transformer(input_values=input_values)
        # Remove CLS and distillation tokens; do not treat them as time steps.
        patches = outputs.last_hidden_state[:, 2:, :]
        sequence = patches_to_time_sequence(patches, self.n_frequency, self.n_time)
        sequence, _ = self.lstm(self.input_norm(sequence))
        return SequenceClassifierOutput(logits=self.classifier(sequence.mean(dim=1)))

    def save_pretrained(self, directory):
        directory = Path(directory)
        self.audio_spectrogram_transformer.save_pretrained(directory)
        (directory / "hybrid_head_config.json").write_text(json.dumps(self.head_config, indent=2))
        # Include every newly trained component, in addition to the backbone.
        torch.save({
            "input_norm": self.input_norm.state_dict(),
            "lstm": self.lstm.state_dict(),
            "classifier": self.classifier.state_dict(),
        }, directory / "hybrid_head.pt")

    @classmethod
    def from_saved(cls, directory):
        directory = Path(directory)
        backbone = ASTModel.from_pretrained(directory, attn_implementation="sdpa")
        settings = json.loads((directory / "hybrid_head_config.json").read_text())
        model = cls(backbone, **settings)
        state = torch.load(directory / "hybrid_head.pt", map_location="cpu", weights_only=True)
        model.input_norm.load_state_dict(state["input_norm"])
        model.lstm.load_state_dict(state["lstm"])
        model.classifier.load_state_dict(state["classifier"])
        return model


def make_optimizer(model, backbone_lr, head_lr):
    backbone_parameters = [p for p in model.audio_spectrogram_transformer.parameters()
                           if p.requires_grad]
    head_parameters = [p for name, p in model.named_parameters()
                       if not name.startswith("audio_spectrogram_transformer.") and p.requires_grad]
    groups = [{"params": head_parameters, "lr": head_lr}]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=0.01)


class MusicDataset(Dataset):
    def __init__(self, ids, labels, audio_dir, extractor, training=False):
        self.ids = list(ids)
        self.labels = labels
        self.audio_dir = audio_dir
        self.extractor = extractor
        self.training = training

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        tid = self.ids[index]
        name = f"{tid:06d}"
        path = self.audio_dir / name[:3] / f"{name}.mp3"
        y, _ = librosa.load(path, sr=SR, mono=True, duration=30)
        if not y.size or not np.isfinite(y).all():
            raise ValueError(f"Invalid audio: {path}")
        y = librosa.util.fix_length(y, size=30 * SR)
        # Crops stay in the parent song's split.
        starts = ([random.randint(0, len(y) - CROP)] if self.training
                  else [0, CROP, 2 * CROP])
        crops = [y[start:start + CROP] for start in starts]
        x = self.extractor(crops, sampling_rate=SR,
                           return_tensors="pt")["input_values"]
        if self.training:
            # Small frequency and time masks on normalized AST features.
            x = x.clone()
            for axis, maximum in ((1, 40), (2, 12)):
                width = random.randint(0, min(maximum, x.shape[axis]))
                start = random.randint(0, x.shape[axis] - width)
                if axis == 1:
                    x[:, start:start + width, :] = 0
                else:
                    x[:, :, start:start + width] = 0
        return x, int(self.labels[tid])


def run_epoch(model, loader, device, optimizer=None, scheduler=None, accum=8):
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    truth, prediction = [], []
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(tqdm(loader, leave=False)):
            x, y = x.to(device), y.to(device)
            # Process evaluation crops sequentially to limit GPU memory.
            log_probs = [model(input_values=x[:, v]).logits.log_softmax(-1)
                         for v in range(x.shape[1])]
            log_probs = torch.logsumexp(torch.stack(log_probs), dim=0)
            log_probs = log_probs - math.log(x.shape[1])
            loss = F.nll_loss(log_probs, y)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss encountered")
            if training:
                window_start = (step // accum) * accum
                window_end = min(window_start + accum, len(loader))
                # Weight by actual sample count, including a final short batch.
                window_samples = min(window_end * loader.batch_size,
                                     len(loader.dataset)) - window_start * loader.batch_size
                (loss * y.size(0) / window_samples).backward()
                if step + 1 == window_end:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * y.size(0)
            truth.extend(y.detach().cpu().tolist())
            prediction.extend(log_probs.argmax(-1).detach().cpu().tolist())
    accuracy = float(np.mean(np.array(truth) == np.array(prediction)))
    macro_f1 = f1_score(truth, prediction,
                       labels=list(range(model.config.num_labels)),
                       average="macro", zero_division=0)
    return loss_sum / len(truth), accuracy, macro_f1, truth, prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--unfreeze-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--audio-dir", type=Path,
                        default=config.AUDIO_DIR)
    parser.add_argument("--name", default="ast_lstm_small_50")
    parser.add_argument("--split-info", type=Path,
                        help="Optional original LSTM .pt checkpoint to reuse its exact split IDs")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accum_steps, args.hidden_size, args.num_layers) < 1:
        parser.error("Epochs, batch size, accumulation, hidden size, and layers must be positive")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if not 0 <= args.unfreeze_layers <= 12:
        parser.error("--unfreeze-layers must be between 0 and 12")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.head_lr)):
        parser.error("Learning rates must be positive and finite")
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.name):
        parser.error("Use letters, digits, underscores, or hyphens in --name")
    if config.SUBSET != "small":
        parser.error('Set SUBSET = "small" in src/config.py')
    if not args.audio_dir.is_dir():
        parser.error(f"Missing audio folder: {args.audio_dir}")

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    run_dir = config.MODELS_DIR / args.name
    history_path = config.RESULTS_DIR / f"{args.name}_history.csv"
    if run_dir.exists() or history_path.exists():
        raise FileExistsError("Choose a new --name to preserve previous results")

    tracks = load_tracks()
    available = {int(p.stem) for p in
                 (config.DATA_PROCESSED / "spectrograms").glob("*.npy")
                 if p.stem.isdigit()}
    # Match the LSTM's eligible tracks; AST does NOT read these .npy arrays.
    if args.split_info:
        original = torch.load(args.split_info, map_location="cpu", weights_only=True)
        if original.get("subset") != "small":
            raise ValueError("The original checkpoint must use the small subset")
        saved = original["split_ids"]
        splits = tuple([int(tid) for tid in saved[k]] for k in ("train", "validation", "test"))
        flattened = [tid for ids in splits for tid in ids]
        if len(set(flattened)) != len(flattened):
            raise ValueError("Original checkpoint contains overlapping or duplicate split IDs")
        if not set(flattened).issubset(set(tracks.index)):
            raise ValueError("Checkpoint IDs do not match the current small-subset metadata")
        official = get_split_ids(tracks)
        if any(not set(ids).issubset(set(expected)) for ids, expected in zip(splits, official)):
            raise ValueError("Checkpoint IDs disagree with the official FMA split")
        tracks = tracks.loc[flattened].copy()
        del original
    else:
        tracks = tracks[tracks.index.isin(available)].copy()
        splits = get_split_ids(tracks)
    if any(len(ids) == 0 for ids in splits):
        raise RuntimeError("Empty split. Generate the LSTM spectrograms first.")
    genres = get_labels(tracks)
    encoder = LabelEncoder().fit(genres.loc[splits[0]])
    class_names = [str(c) for c in encoder.classes_]
    labels = dict(zip(genres.index, encoder.transform(genres)))
    for tid in tracks.index:
        name = f"{tid:06d}"
        if not (args.audio_dir / name[:3] / f"{name}.mp3").is_file():
            raise FileNotFoundError(f"Missing raw audio for track {tid}")
    print(f"Train: {len(splits[0])} | Validation: {len(splits[1])} | "
          f"Test: {len(splits[2])} | Genres: {len(class_names)}", flush=True)

    extractor = ASTFeatureExtractor.from_pretrained(MODEL_ID)
    ast_config = ASTConfig.from_pretrained(
        MODEL_ID, num_labels=len(class_names),
        id2label=dict(enumerate(class_names)),
        label2id={c: i for i, c in enumerate(class_names)},
    )
    backbone = ASTModel.from_pretrained(MODEL_ID, config=ast_config,
                                        attn_implementation="sdpa")
    model = ASTLSTM(backbone, args.hidden_size, args.num_layers, args.dropout)
    backbone = model.audio_spectrogram_transformer
    backbone.requires_grad_(False)
    if args.unfreeze_layers:
        for layer in backbone.encoder.layer[-args.unfreeze_layers:]:
            layer.requires_grad_(True)
        backbone.layernorm.requires_grad_(True)
    model.to(device)
    print(f"Architecture: pretrained AST -> {model.n_time} temporal steps -> "
          f"BiLSTM({args.hidden_size}) -> {len(class_names)} genres", flush=True)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    optimizer = make_optimizer(model, args.lr, args.head_lr)
    loaders = [DataLoader(
        MusicDataset(ids, labels, args.audio_dir, extractor, training=i == 0),
        batch_size=args.batch_size, shuffle=i == 0, num_workers=0,
    ) for i, ids in enumerate(splits)]
    total_steps = math.ceil(len(loaders[0]) / args.accum_steps) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * total_steps),
        num_training_steps=total_steps,
    )
    run_dir.mkdir(parents=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    extractor.save_pretrained(run_dir)
    metadata = {
        "pretrained_model": MODEL_ID, "subset": config.SUBSET,
        "architecture": "AST frequency-pooled patch sequence -> BiLSTM -> mean pooling -> classifier",
        "lstm_initialization": "newly initialized; original LSTM weights are not loaded",
        "class_names": class_names,
        "split_ids": {k: [int(i) for i in ids] for k, ids in
                      zip(("train", "validation", "test"), splits)},
        "arguments": {k: str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
        "train_crops": "random 10 seconds", "evaluation": "three 10-second crops; mean probabilities",
    }
    history, best_loss = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders[0], device, optimizer, scheduler,
                          args.accum_steps)
        val = run_epoch(model, loaders[1], device)
        history.append(dict(epoch=epoch, train_loss=train[0], train_accuracy=train[1],
                            val_loss=val[0], val_accuracy=val[1], val_macro_f1=val[2]))
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"Epoch {epoch:02d}/{args.epochs} | Train accuracy: {train[1]:.4f} | "
              f"Val loss: {val[0]:.4f} | Val accuracy: {val[1]:.4f} | "
              f"Val macro-F1: {val[2]:.4f}", flush=True)
        if val[0] < best_loss:
            best_loss = val[0]
            model.save_pretrained(run_dir)
            metadata.update(best_epoch=epoch, best_val_loss=best_loss)
            (run_dir / "training_info.json").write_text(json.dumps(metadata, indent=2))

    plot_loss_curves([h["train_loss"] for h in history],
                     [h["val_loss"] for h in history], args.name)
    del optimizer, scheduler, backbone, model
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    model = ASTLSTM.from_saved(run_dir).to(device)
    test = run_epoch(model, loaders[2], device)
    evaluate(test[3], test[4], class_names, f"{args.name}_test")
    print(f"Test loss: {test[0]:.4f} | Test macro-F1: {test[2]:.4f}")
    print(f"Best model saved in: {run_dir}")


if __name__ == "__main__":
    main()
