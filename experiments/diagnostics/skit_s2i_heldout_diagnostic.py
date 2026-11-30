#!/usr/bin/env python3
"""
Skit-S2I speaker-identity and channel diagnosis on a held-out split of the real training data.

  analysis split  = 10% of the official real train split, stratified by intent, seed 42 (1,045
                    utterances). Never trained on; never used for checkpoint selection by either
                    condition.
  synth condition = trained on the voice-cloned synthetic corpus; checkpoint chosen on the
                    synthetic held-out split output_v2/test.csv (no real labels involved).
  real condition  = trained on the remaining real pool minus a further selection split (10% of the
                    pool, stratified, seed 42) that is used for checkpoint selection, so the
                    analysis split stays untouched.

Otherwise: Whisper tiny.en encoder + linear head, Adam lr 1e-4, batch 16, 10 epochs, checkpoint by
lowest dev loss, seeds 42-46. Per-utterance predictions are stored with speaker_id:

  for s in 42 43 44 45 46; do
    python experiments/diagnostics/skit_s2i_heldout_diagnostic.py --train synth_only --seed $s \
        --out results/diagnostics/skit_s2i_heldout/diag_voice_synth_s$s.json
    python experiments/diagnostics/skit_s2i_heldout_diagnostic.py --train real_only --seed $s \
        --out results/diagnostics/skit_s2i_heldout/diag_realonly_s$s.json
  done
  python experiments/diagnostics/skit_s2i_identity_vs_channel.py
"""

import argparse
import csv
import json
import os

import torch
from sklearn.model_selection import train_test_split

from slu_gap import paths
from slu_gap.dev_selection import train_select_evaluate

REAL_DIR = "data/skit_s2i_real_audio"
SYNTH_BASE = "data/skit_s2i_synthesis_pipeline"
SYNTH_TRAIN_CSV = f"{SYNTH_BASE}/output_v2/train.csv"
SYNTH_DEV_CSV = f"{SYNTH_BASE}/output_v2/test.csv"
N_INTENTS = 14
DEV_SPLIT_SEED = 42
DEV_FRACTION = 0.10


def load_real():
    rows = list(csv.DictReader(open(os.path.join(REAL_DIR, "metadata.csv"), encoding="utf-8")))
    train, test = [], []
    for r in rows:
        item = {"path": os.path.join(REAL_DIR, r["audio_path"].replace("\\", "/")),
                "label": int(r["intent_class"]), "speaker_id": int(r["speaker_id"]),
                "audio_path": r["audio_path"]}
        (train if r["split"] == "train" else test if r["split"] == "test" else []).append(item)
    return train, test


def split_real_dev(real_train):
    idx = list(range(len(real_train)))
    pool_idx, dev_idx = train_test_split(idx, test_size=DEV_FRACTION,
                                         stratify=[it["label"] for it in real_train],
                                         random_state=DEV_SPLIT_SEED)
    return [real_train[i] for i in sorted(pool_idx)], [real_train[i] for i in sorted(dev_idx)]


def load_synth(csv_path, audio_subdir):
    items, missing = [], 0
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        parts = r["audio_path"].replace("\\", "/").split("/", 1)
        rel = f"{audio_subdir}/{parts[1]}" if len(parts) == 2 else parts[0]
        path = os.path.join(SYNTH_BASE, rel)
        if not os.path.exists(path):
            missing += 1
            continue
        items.append({"path": path, "label": int(r["intent_class"]), "audio_path": rel})
    if missing:
        raise FileNotFoundError(f"{missing} synthetic files missing under {audio_subdir} for {csv_path}")
    return items


def carve(items, fraction, seed):
    """Stratified split by intent: returns (remainder, held_out)."""
    idx = list(range(len(items)))
    keep, held = train_test_split(idx, test_size=fraction,
                                  stratify=[it["label"] for it in items], random_state=seed)
    return [items[i] for i in sorted(keep)], [items[i] for i in sorted(held)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["synth_only", "real_only"], required=True)
    ap.add_argument("--synth-audio-dir", default="generated_audio",
                    help="voice-cloned corpus (the condition the paper's diagnosis was run on)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--backbone", default="tiny.en")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--download-root", default=str(paths.WHISPER_CACHE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_train, _real_test = load_real()
    pool, diag = split_real_dev(real_train)          # diag = the analysis split (untouched everywhere)

    if args.train == "synth_only":
        train = load_synth(SYNTH_TRAIN_CSV, args.synth_audio_dir)
        dev = load_synth(SYNTH_DEV_CSV, args.synth_audio_dir)
        dev_source, real_labels = "synthetic_heldout", 0
    else:
        train, dev = carve(pool, DEV_FRACTION, DEV_SPLIT_SEED)
        dev_source, real_labels = "real_selection_split", len(train) + len(dev)

    if args.smoke:
        train, dev, diag = train[:64], dev[:32], diag[:64]
        args.epochs = 1

    print(f"{args.train}/seed{args.seed}: train={len(train)} dev={len(dev)} [{dev_source}] "
          f"analysis_split={len(diag)}", flush=True)
    res = train_select_evaluate([(it["path"], it["label"]) for it in train],
                                [(it["path"], it["label"]) for it in dev],
                                [(it["path"], it["label"]) for it in diag], N_INTENTS, device,
                                backbone=args.backbone, epochs=args.epochs, lr=args.lr,
                                batch_size=args.batch_size, seed=args.seed,
                                download_root=args.download_root)
    payload = {
        "config": vars(args),
        "protocol": "diagnosis on a held-out dev split; primary=min dev loss; the analysis split is "
                    "never trained on and never used for checkpoint selection",
        "sizes": {"train": len(train), "dev": len(dev), "dev_source": dev_source,
                  "analysis_split": len(diag), "real_labels_used": real_labels},
        "curves": res["curves"], "train_secs": res["train_secs"],
        # named test_items/selections so skit_s2i_identity_vs_channel.py can read these directly
        "test_items": [{"audio_path": it["audio_path"], "speaker_id": it["speaker_id"], "gold": it["label"]}
                       for it in diag],
        "selections": res["selections"],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(args.out + ".tmp", args.out)
    print(f"Saved {args.out}  acc_on_analysis_split="
          f"{res['selections']['primary_min_dev_loss']['test_acc']:.4f}")


if __name__ == "__main__":
    main()
