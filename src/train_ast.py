"""Frozen AudioSet AST embeddings + a supervised FMA genre classifier.

python -m src.train_ast extract --limit 10
python -m src.train_ast extract
python -m src.train_ast train --name ast_v1
python -m src.train_ast evaluate --name ast_v1

Only the classifier learns from FMA. Test evaluation is a separate command.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from . import config
from .data import audio_path, get_labels, get_split_ids, load_tracks
from .evaluate import evaluate, plot_loss_curves

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
CACHE = config.DATA_PROCESSED / "ast_embeddings"
RESULTS = config.RESULTS_DIR / "transformer"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def device_for(choice):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or install CUDA-enabled PyTorch.")
    return torch.device(choice)


def windows(y, sr):
    """Three nonoverlapping ten-second windows, zero-padding short clips."""
    length = sr * 30
    y = np.pad(y[:length], (0, max(0, length - len(y))))
    return [y[i * sr:(i + 10) * sr] for i in (0, 10, 20)]


def read_vector(path, size):
    value = np.load(path, allow_pickle=False)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Invalid embedding: {path}")
    return value.astype(np.float32)


def extract(args):
    # Lazy import: training cached embeddings does not require Transformers.
    try:
        from transformers import ASTFeatureExtractor, ASTModel
    except ImportError as exc:
        raise RuntimeError('Install AST dependencies: python -m pip install "transformers>=4.40,<5" safetensors') from exc
    import librosa

    cache = args.cache_dir
    manifest_path = cache / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if not previous and cache.exists() and any(cache.glob("*.npy")):
        raise RuntimeError("Cache has embeddings without a manifest; use a new --cache-dir.")
    if previous and previous.get("model_id") != MODEL_ID:
        raise RuntimeError("Cache belongs to a different model.")
    revision = previous["revision"] if previous else "main"
    processor = ASTFeatureExtractor.from_pretrained(MODEL_ID, revision=revision)
    model = ASTModel.from_pretrained(MODEL_ID, revision=revision, use_safetensors=True)
    resolved = getattr(model.config, "_commit_hash", None)
    if not resolved:
        raise RuntimeError("Unable to identify checkpoint revision for reproducible caching.")
    manifest = {
        "format_version": 1, "model_id": MODEL_ID, "revision": resolved,
        "sample_rate": int(processor.sampling_rate), "window_seconds": 10,
        "window_starts": [0, 10, 20], "clip_seconds": 30,
        "pooling": "mean of three AST pooler_output embeddings",
        "embedding_size": int(model.config.hidden_size),
        "preprocessor": processor.to_dict(),
    }
    if previous and previous != manifest:
        raise RuntimeError("Cache preprocessing differs; use a new --cache-dir.")
    save_json(manifest_path, manifest)
    device = device_for(args.device)
    model.to(device).eval().requires_grad_(False)
    print(f"Frozen AST on {device}; cache: {cache}", flush=True)
    tracks = load_tracks()
    ids = tracks.index[:args.limit]
    failures = {}
    created = skipped = 0
    for tid in tqdm(ids, desc="Extract AST embeddings"):
        output = cache / f"{tid}.npy"
        if output.exists():
            read_vector(output, manifest["embedding_size"])
            skipped += 1
            continue
        try:
            y, sr = librosa.load(audio_path(tid), sr=processor.sampling_rate,
                                 mono=True, duration=30)
            if len(y) == 0 or not np.isfinite(y).all():
                raise ValueError("Empty or non-finite audio")
        except Exception as exc:
            failures[str(tid)] = str(exc)
            save_json(cache / "extraction_report.json", {"failures": failures,
                      "created": created, "skipped": skipped, "requested": len(ids)})
            continue
        embeddings = []
        # Batch size one keeps GPU memory modest. Model failures are not hidden.
        with torch.inference_mode():
            for window in windows(y, sr):
                inputs = processor(window, sampling_rate=sr, return_tensors="pt")
                vector = model(input_values=inputs["input_values"].to(device)).pooler_output
                embeddings.append(vector.squeeze(0).cpu().numpy())
        vector = np.mean(embeddings, axis=0).astype(np.float32)
        if not np.isfinite(vector).all():
            raise RuntimeError(f"Non-finite AST output for {tid}")
        temporary = output.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.save(handle, vector, allow_pickle=False)
        temporary.replace(output)
        created += 1
    save_json(cache / "extraction_report.json", {"created": created, "skipped": skipped,
              "requested": len(ids), "failures": failures})
    print(f"Created {created}, reused {skipped}, failed {len(failures)}.")
    if not created + skipped:
        raise RuntimeError("No embeddings extracted; inspect extraction_report.json.")


def make_head(size, classes, dropout):
    # Linear probe: deliberately small to limit overfitting on FMA Small.
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(size, classes))


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite classifier loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            targets.extend(y.cpu().tolist())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
    accuracy = float(np.mean(np.array(targets) == predictions))
    return total / len(targets), accuracy, targets, predictions


def matrix(ids, cache, size):
    return np.stack([read_vector(cache / f"{tid}.npy", size) for tid in ids])


def train(args):
    manifest_path = args.cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Run the extract command first.")
    manifest = json.loads(manifest_path.read_text())
    tracks = load_tracks()
    missing = [int(tid) for tid in tracks.index if not (args.cache_dir / f"{tid}.npy").exists()]
    # Require complete extraction, except explicitly reported audio failures.
    report_path = args.cache_dir / "extraction_report.json"
    failures = json.loads(report_path.read_text()).get("failures", {}) if report_path.exists() else {}
    unexplained = [tid for tid in missing if str(tid) not in failures]
    if unexplained:
        raise RuntimeError(f"{len(unexplained)} tracks still need extraction. Run extract without --limit.")
    tracks = tracks.drop(index=missing)
    train_ids, val_ids, test_ids = get_split_ids(tracks)
    if any(len(ids) == 0 for ids in (train_ids, val_ids, test_ids)):
        raise RuntimeError("An official split is empty.")
    labels = get_labels(tracks)
    classes = sorted(labels.loc[train_ids].unique().tolist())
    if set(classes) != set(labels.unique()):
        raise RuntimeError("A genre has no training examples.")
    encoding = {name: i for i, name in enumerate(classes)}
    size = manifest["embedding_size"]
    X = matrix(train_ids, args.cache_dir, size)
    # Fit normalization using training examples only.
    mean, scale = X.mean(0), X.std(0)
    scale[scale < 1e-6] = 1.0

    def loader(ids, values, shuffle=False):
        x = torch.from_numpy(((values - mean) / scale).astype(np.float32))
        y = torch.tensor([encoding[labels.loc[tid]] for tid in ids], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=shuffle)

    train_loader = loader(train_ids, X, True)
    val_loader = loader(val_ids, matrix(val_ids, args.cache_dir, size))
    path = config.MODELS_DIR / f"{args.name}.pt"
    history_path = RESULTS / f"{args.name}_history.csv"
    if path.exists() or list(RESULTS.glob(f"{args.name}_*")):
        raise FileExistsError("Run name exists; choose a new --name.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    model = make_head(size, len(classes), args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, bad = [], float("inf"), 0
    print(f"Train {len(train_ids)}, validation {len(val_ids)}, test {len(test_ids)}; excluded {len(missing)} audio failures")
    for epoch in range(1, args.epochs + 1):
        tl, ta, _, _ = run_epoch(model, train_loader, device, optimizer)
        vl, va, _, _ = run_epoch(model, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=tl, train_accuracy=ta,
                            val_loss=vl, val_accuracy=va))
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"Epoch {epoch}: train loss {tl:.4f}, val loss {vl:.4f}, val accuracy {va:.2%}", flush=True)
        if vl < best:
            best, bad = vl, 0
            checkpoint = dict(model_state_dict=model.state_dict(), class_names=classes,
                              mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                              epoch=epoch, val_loss=vl, val_accuracy=va,
                              arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                              manifest=manifest, subset=config.SUBSET,
                              split_ids={k: [int(i) for i in ids] for k, ids in
                                         zip(("train", "validation", "test"), (train_ids, val_ids, test_ids))},
                              excluded_ids=missing)
            temporary = path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                break
    plot_loss_curves([h["train_loss"] for h in history], [h["val_loss"] for h in history], args.name, output_dir=RESULTS)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, _, true, pred = run_epoch(model, val_loader, device)
    evaluate(true, pred, classes, f"{args.name}_val", output_dir=RESULTS)
    print(f"Saved {path}; selected epoch {checkpoint['epoch']}. Test set not evaluated.")


def test(args):
    checkpoint = torch.load(config.MODELS_DIR / f"{args.name}.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((args.cache_dir / "manifest.json").read_text())
    if manifest != checkpoint["manifest"] or config.SUBSET != checkpoint["subset"]:
        raise RuntimeError("Cache or configured subset differs from the trained model.")
    ids = checkpoint["split_ids"]["test"]
    labels = get_labels(load_tracks())
    classes = checkpoint["class_names"]
    x = torch.from_numpy(matrix(ids, args.cache_dir, manifest["embedding_size"]))
    x = (x - checkpoint["mean"]) / checkpoint["scale"]
    y = torch.tensor([classes.index(labels.loc[tid]) for tid in ids], dtype=torch.long)
    device = device_for(args.device)
    model = make_head(x.shape[1], len(classes), checkpoint["arguments"]["dropout"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loss, accuracy, true, pred = run_epoch(model, DataLoader(TensorDataset(x, y), batch_size=args.batch_size), device)
    evaluate(true, pred, classes, f"{args.name}_test", output_dir=RESULTS)
    print(f"Test loss {loss:.4f}, accuracy {accuracy:.2%}; selected epoch {checkpoint['epoch']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["extract", "train", "evaluate"])
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit", type=int, help="Extraction smoke test only; omit for a full extraction")
    parser.add_argument("--name", default="ast_v1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use letters, numbers, underscores or hyphens in --name")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 0:
        parser.error("Epochs and batch size must be positive; patience must be nonnegative")
    if not 0 <= args.dropout < 1 or not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Invalid dropout, learning rate or weight decay")
    if args.limit is not None and (args.limit < 1 or args.stage != "extract"):
        parser.error("--limit must be positive and is only available for extract")
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    {"extract": extract, "train": train, "evaluate": test}[args.stage](args)


if __name__ == "__main__":
    main()
