#!/usr/bin/env python3
"""
Speaker-identity vs recording-channel effects on held-out real Skit-S2I utterances.

Reads the per-utterance predictions written by skit_s2i_heldout_diagnostic.py and computes, for the
synth-trained and real-trained models, on the same scale and with the same kind of contrast (an
interquartile contrast in accuracy, percentage points):

  speaker effect  = accuracy at the 75th vs 25th percentile of the per-speaker accuracy distribution
  channel effect  = accuracy in the top vs bottom SNR quartile within speaker (averaged over speakers)
  synth-specific  = the same contrast for the synth-trained model minus the real-trained model

Uncertainty: nonparametric bootstrap resampling speakers (the unit that generalises) and, within each
resampled speaker, its utterances; predictions are averaged over the available seeds first.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import soundfile as sf

RES = "results/diagnostics/skit_s2i_heldout"
REAL_DIR = "data/skit_s2i_real_audio"
OUT = "results/diagnostics/skit_s2i_identity_vs_channel.json"
B = 2000


def acoustic_features(path):
    """SNR (dB) with the same definition as the original diagnostic: 100 ms window RMS, p90 over p10."""
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    win = int(0.1 * sr)
    if win > 0 and len(audio) >= 2 * win:
        nw = len(audio) // win
        wr = np.sqrt(np.mean(audio[:nw * win].reshape(nw, win) ** 2, axis=1) + 1e-12)
        return float(20 * np.log10((np.percentile(wr, 90) + 1e-9) / (np.percentile(wr, 10) + 1e-9)))
    return 0.0


def load_condition(cond):
    """-> (speaker ids, correctness averaged over seeds, snr) aligned per test utterance."""
    files = sorted(glob.glob(os.path.join(RES, f"{cond}_s*.json")))
    if not files:
        raise SystemExit(f"no runs for {cond}")
    correct, items = [], None
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        items = d["test_items"]
        preds = d["selections"]["primary_min_dev_loss"]["preds"]
        correct.append([int(p == t["gold"]) for p, t in zip(preds, items)])
    acc = np.array(correct).mean(axis=0)
    spk = np.array([t["speaker_id"] for t in items])
    snr_cache = os.path.join(RES, "..", "snr_cache_heldout.json")
    snr_map = json.load(open(snr_cache, encoding="utf-8")) if os.path.exists(snr_cache) else {}
    missing = [t["audio_path"] for t in items if t["audio_path"] not in snr_map]
    if missing:                      # dev-split runs bring paths the test-set cache never saw
        for path in missing:
            snr_map[path] = acoustic_features(os.path.join(REAL_DIR, path.replace("\\", "/")))
        json.dump(snr_map, open(snr_cache, "w", encoding="utf-8"))
        print(f"  measured SNR for {len(missing)} new clips")
    snr = np.array([snr_map[t["audio_path"]] for t in items])
    return spk, acc, snr, len(files)


def effects(spk, acc, snr):
    """(speaker IQR contrast, within-speaker SNR quartile contrast) in percentage points."""
    speakers = np.unique(spk)
    per_spk = np.array([acc[spk == s].mean() for s in speakers])
    speaker_effect = (np.percentile(per_spk, 75) - np.percentile(per_spk, 25)) * 100
    contrasts = []
    for s in speakers:
        m = spk == s
        a, q = acc[m], snr[m]
        lo, hi = np.percentile(q, 25), np.percentile(q, 75)
        bottom, top = a[q <= lo], a[q >= hi]
        if len(bottom) and len(top):
            contrasts.append(top.mean() - bottom.mean())
    return speaker_effect, float(np.mean(contrasts) * 100)


def bootstrap(spk, acc, snr, rng):
    speakers = np.unique(spk)
    idx_by_spk = {s: np.where(spk == s)[0] for s in speakers}
    out = []
    for _ in range(B):
        drawn = rng.choice(speakers, size=len(speakers), replace=True)
        pieces = [rng.choice(idx_by_spk[s], size=len(idx_by_spk[s]), replace=True) for s in drawn]
        idx = np.concatenate(pieces)
        # relabel resampled speakers so duplicates are treated as distinct draws
        rel = np.concatenate([np.full(len(p), i) for i, p in enumerate(pieces)])
        out.append(effects(rel, acc[idx], snr[idx]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="diag_voice_synth")
    ap.add_argument("--real", default="diag_realonly")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    res = {}
    boots = {}
    for tag, cond in (("synth_trained", args.synth), ("real_trained", args.real)):
        spk, acc, snr, n = load_condition(cond)
        sp, ch = effects(spk, acc, snr)
        boots[tag] = bootstrap(spk, acc, snr, rng)
        res[tag] = {"condition": cond, "n_seeds": n, "overall_acc": float(acc.mean() * 100),
                    "speaker_effect_pp": sp, "channel_effect_pp": ch,
                    "speaker_ci": [float(x) for x in np.percentile(boots[tag][:, 0], [2.5, 97.5])],
                    "channel_ci": [float(x) for x in np.percentile(boots[tag][:, 1], [2.5, 97.5])]}
        print(f"{tag:13s} ({cond}, {n} seeds): acc {acc.mean()*100:5.2f}%  "
              f"speaker IQR {sp:5.2f}pp {res[tag]['speaker_ci']}  "
              f"within-speaker SNR IQR {ch:5.2f}pp {res[tag]['channel_ci']}")
    d_spk = boots["synth_trained"][:, 0] - boots["real_trained"][:, 0]
    d_ch = boots["synth_trained"][:, 1] - boots["real_trained"][:, 1]
    ratio = d_spk / np.where(np.abs(d_ch) < 1e-9, np.nan, d_ch)
    res["synth_specific"] = {
        "speaker_pp": float(res["synth_trained"]["speaker_effect_pp"] - res["real_trained"]["speaker_effect_pp"]),
        "speaker_ci": [float(x) for x in np.percentile(d_spk, [2.5, 97.5])],
        "channel_pp": float(res["synth_trained"]["channel_effect_pp"] - res["real_trained"]["channel_effect_pp"]),
        "channel_ci": [float(x) for x in np.percentile(d_ch, [2.5, 97.5])],
        "ratio_median": float(np.nanmedian(ratio)),
        "ratio_ci": [float(x) for x in np.nanpercentile(ratio, [2.5, 97.5])],
        "note": "both effects are interquartile accuracy contrasts in pp; the ratio is reported with its CI "
                "because it is unstable whenever the channel effect is near zero",
    }
    s = res["synth_specific"]
    print(f"\nsynth-specific speaker {s['speaker_pp']:+.2f}pp {s['speaker_ci']}   "
          f"channel {s['channel_pp']:+.2f}pp {s['channel_ci']}")
    print(f"ratio median {s['ratio_median']:.1f} CI {s['ratio_ci']}")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
