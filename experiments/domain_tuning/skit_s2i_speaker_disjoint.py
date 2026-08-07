#!/usr/bin/env python3
"""
Speaker-disjoint transfer on SKIT-S2I.

Question: does F5 voice cloning generalize to speakers UNSEEN at training time,
or does the synthetic-only gain require cloning the exact test speakers?

The Skit-S2I split shares all 11 speakers between train and test, and the F5
synthetic corpus is cloned 1:1 from those same 11 real speakers (the `speaker_id`
column of output_v2/train.csv records which voice each utterance was cloned in).
That lets us run the speaker-disjoint test by FILTERING the existing corpus ---
no re-cloning:

  disjoint          : train synth-only on the (11 - k) NON-held-out voices,
                      evaluate on the real test utterances of the held-out speakers.
  matched_subsample : train synth-only on ALL 11 voices, randomly subsampled to
                      the SAME number of utterances as `disjoint`, evaluate on the
                      same held-out speakers.

`matched_subsample - disjoint` isolates the value of having the test speakers'
own voice in training, with training-set SIZE held constant. If the two are
close, cloning generalizes to unseen same-population speakers (the +22 is
distribution matching, not "cloned the test speakers"); if disjoint collapses
toward the generic baseline, the exact test speakers were needed.

--loo runs leave-one-speaker-out over all 11 speakers (one clean per-speaker
number per run). Reuses the model and training loop from
skit_s2i_domain_tuning.py so results stay comparable to the main sweep
(tiny.en, lr 1e-4, 10 epochs, seed 42).

Outputs: results/domain_tuning/skit_s2i_speaker_disjoint.json
"""

import argparse
import csv
import gc
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import skit_s2i_domain_tuning as dt  # noqa: E402

SYNTH_BASE = "data/skit_s2i_synthesis_pipeline"
REAL_DIR = "data/skit_s2i_real_audio"


def load_synth_with_speaker(csv_path=os.path.join(SYNTH_BASE, "output_v2", "train.csv")):
    items = []
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        items.append({
            "audio_path": r["audio_path"].replace("\\", "/"),
            "intent_class": int(r["intent_class"]),
            "speaker_id": int(r["speaker_id"]),
        })
    return items


def load_real_test_with_speaker(real_dir=REAL_DIR):
    test = []
    for r in csv.DictReader(open(os.path.join(real_dir, "metadata.csv"), encoding="utf-8")):
        if r["split"] != "test":
            continue
        test.append({
            "audio_path": r["audio_path"].replace("\\", "/"),
            "intent_class": int(r["intent_class"]),
            "speaker_id": int(r["speaker_id"]),
        })
    return test


def run_condition(train_items, test_items, args, device, tag):
    """Train synth-only on `train_items`, evaluate on `test_items`."""
    train_tagged = [{**it, "_base": SYNTH_BASE, "_synth": True} for it in train_items]
    random.Random(args.seed).shuffle(train_tagged)
    t0 = time.time()
    acc = dt.train_one_run(train_tagged, test_items, REAL_DIR, SYNTH_BASE, device,
                           args.epochs, args.batch_size, args.lr, args.backbone,
                           args.download_root)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "tag": tag, "n_train": len(train_items), "n_test": len(test_items),
        "test_intent_acc": float(acc), "train_secs": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-speakers", type=str, default="3,6,10",
                    help="comma-separated speaker ids to hold out (excluded from "
                         "training voices; evaluated on). Ignored when --loo is set.")
    ap.add_argument("--loo", action="store_true",
                    help="leave-one-speaker-out over all 11 speakers")
    ap.add_argument("--matched-control", action="store_true",
                    help="also run the matched-subsample control (all voices, same "
                         "train size) for each held-out set")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone", type=str, default="tiny.en")
    ap.add_argument("--out-dir", type=str, default="results/domain_tuning")
    ap.add_argument("--download-root", type=str,
                    default="e:/test/automotive-slu/.hf_cache/whisper")
    ap.add_argument("--out-name", type=str, default="skit_s2i_speaker_disjoint.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the holdout splits and exit without training")
    ap.add_argument("--resume", action="store_true",
                    help="skip (holdout, condition) pairs already present in the "
                         "output JSON (safe restart for the long LOO run)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.download_root, exist_ok=True)

    synth = load_synth_with_speaker()
    real_test = load_real_test_with_speaker()
    all_spk = sorted({it["speaker_id"] for it in real_test})
    print(f"synth={len(synth)}  real_test={len(real_test)}  speakers={all_spk}")

    holdout_sets = [[s] for s in all_spk] if args.loo else \
        [[int(x) for x in args.holdout_speakers.split(",") if x.strip()]]

    if args.dry_run:
        print("\nDRY RUN --- holdout splits:")
        for hs in holdout_sets:
            hs_set = set(hs)
            n_tr = sum(1 for it in synth if it["speaker_id"] not in hs_set)
            n_te = sum(1 for it in real_test if it["speaker_id"] in hs_set)
            print(f"  holdout={hs}: train_voices={sorted(set(all_spk) - hs_set)}"
                  f"  n_train={n_tr}  n_test={n_te}")
        return

    out_path = os.path.join(args.out_dir, args.out_name)
    results = []
    done = set()
    if args.resume and os.path.exists(out_path):
        prior = json.load(open(out_path, encoding="utf-8"))
        results = prior.get("results", [])
        done = {(tuple(r["holdout"]), r["condition"]) for r in results}
        print(f"Resume: {len(results)} prior record(s); completed={sorted(done)}")

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "config": vars(args)}, f, indent=2)

    for hs in holdout_sets:
        hs_set = set(hs)
        test_h = [it for it in real_test if it["speaker_id"] in hs_set]
        train_disjoint = [it for it in synth if it["speaker_id"] not in hs_set]
        print(f"\n=== holdout={hs}  train_voices={sorted(set(all_spk) - hs_set)}  "
              f"n_train={len(train_disjoint)}  n_test={len(test_h)} ===", flush=True)

        if (tuple(hs), "disjoint") not in done:
            r = run_condition(train_disjoint, test_h, args, device,
                              tag="disjoint_" + "_".join(map(str, hs)))
            r["holdout"] = hs
            r["condition"] = "disjoint"
            results.append(r)
            save()
            print(f"  disjoint acc={r['test_intent_acc']:.4f}", flush=True)
        else:
            print("  disjoint SKIPPED (resume)", flush=True)

        if args.matched_control and (tuple(hs), "matched_subsample") not in done:
            frac = len(train_disjoint) / len(synth)
            matched_sub = dt.stratified_subsample(synth, frac, args.seed)
            r = run_condition(matched_sub, test_h, args, device,
                              tag="matched_sub_" + "_".join(map(str, hs)))
            r["holdout"] = hs
            r["condition"] = "matched_subsample"
            results.append(r)
            save()
            print(f"  matched_sub acc={r['test_intent_acc']:.4f}", flush=True)
        elif args.matched_control:
            print("  matched_sub SKIPPED (resume)", flush=True)

    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
