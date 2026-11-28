"""Convert FMA audio clips into log-mel spectrograms."""

import argparse
import json

import librosa
import numpy as np
from tqdm import tqdm

from . import config
from .data import audio_path, load_tracks

SPEC_DIR = config.DATA_PROCESSED / "spectrograms"


def mel_spectrogram(y, sr):
    # Make every clip exactly 30 seconds through padding or trimming.
    y = librosa.util.fix_length(
        y,
        size=int(sr * config.CLIP_SECONDS),
    )

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=config.N_MELS,
        power=2.0,
    )

    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    metadata_path = config.METADATA_DIR / "tracks.csv"

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing metadata: {metadata_path}"
        )

    if not config.AUDIO_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing audio folder: {config.AUDIO_DIR}"
        )

    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tracks = load_tracks()
    track_ids = tracks.index[:args.limit]

    created = 0
    skipped = 0
    failures = []

    for tid in tqdm(track_ids, desc="Creating mel spectrograms"):
        output_path = SPEC_DIR / f"{tid}.npy"

        if output_path.exists():
            skipped += 1
            continue

        try:
            y, sr = librosa.load(
                audio_path(tid),
                sr=config.SAMPLE_RATE,
                duration=config.CLIP_SECONDS,
                mono=True,
            )

            if y.size == 0 or not np.isfinite(y).all():
                raise ValueError("Audio is empty or contains invalid values")

            spec = mel_spectrogram(y, sr)

            if not np.isfinite(spec).all():
                raise ValueError("Spectrogram contains invalid values")

            np.save(output_path, spec)
            created += 1

        except Exception as exc:
            failures.append({
                "track_id": int(tid),
                "error": str(exc),
            })

    report = {
        "requested": len(track_ids),
        "created": created,
        "already_available": skipped,
        "failed": len(failures),
        "failures": failures,
    }

    report_path = config.RESULTS_DIR / "spectrogram_generation.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\nCreated: {created}")
    print(f"Already available: {skipped}")
    print(f"Failed: {len(failures)}")
    print(f"Spectrograms: {SPEC_DIR}")

    if created + skipped == 0:
        raise RuntimeError(
            "No spectrograms are available. Check the audio paths "
            "and spectrogram_generation.json."
        )


if __name__ == "__main__":
    main()
