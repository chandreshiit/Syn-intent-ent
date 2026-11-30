#!/usr/bin/env python3
"""
Register-family ablation analysis on the 1,412-utterance development pool.

Selection rule, fixed in advance: a family is selected if the 95% paired bootstrap CI of its
intent-accuracy gain over v2-clean is entirely above 0. The bootstrap resamples development
utterances (paired: the same resample for both conditions), with per-utterance correctness averaged
over the 5 engine seeds first. B = 10,000, random_state 42.

Input:  results/register_refinement/ablation/<set>_s<seed>.json, written by
        snipsnlu_run.py --train synth_only --eval pool
Output: results/register_refinement/ablation_summary.json and a table on stdout.
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np

RES = "results/register_refinement/ablation"
OUT = "results/register_refinement/ablation_summary.json"
BASELINE = "v2_clean"
B = 10000


def load():
    """family -> {real_index: mean correctness over seeds}"""
    per_family = defaultdict(lambda: defaultdict(list))
    seeds = defaultdict(set)
    for path in sorted(glob.glob(os.path.join(RES, "*_s*.json"))):
        name = os.path.basename(path)[:-5]
        family, seed = name.rsplit("_s", 1)
        d = json.load(open(path, encoding="utf-8"))
        seeds[family].add(int(seed))
        for r in d["per_utt"]:
            per_family[family][r["real_index"]].append(int(r["gold_intent"] == r["pred_intent"]))
    return {f: {i: float(np.mean(v)) for i, v in d.items()} for f, d in per_family.items()}, \
           {f: sorted(s) for f, s in seeds.items()}


def main():
    data, seeds = load()
    base = data[BASELINE]
    idx = np.array(sorted(base))
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(idx), size=(B, len(idx)))
    b_vec = np.array([base[i] for i in idx])
    rows = {}
    print(f"{'family':14s} {'seeds':>5} {'acc%':>7} {'gain':>7} {'95% CI':>18}  selected")
    print(f"{BASELINE:14s} {len(seeds[BASELINE]):5d} {100*b_vec.mean():7.2f}")
    for family in sorted(data):
        if family == BASELINE:
            continue
        f_vec = np.array([data[family][i] for i in idx])
        diff = f_vec - b_vec
        boot = diff[boot_idx].mean(axis=1) * 100
        lo, hi = np.percentile(boot, [2.5, 97.5])
        gain = diff.mean() * 100
        selected = bool(lo > 0)
        rows[family] = {"n_seeds": len(seeds[family]), "acc": float(f_vec.mean() * 100), "gain_pp": float(gain),
                        "ci95": [float(lo), float(hi)], "selected": selected}
        print(f"{family:14s} {len(seeds[family]):5d} {100*f_vec.mean():7.2f} {gain:+7.2f} "
              f"[{lo:+6.2f}, {hi:+6.2f}]  {'YES' if selected else 'no'}")
    payload = {"baseline": {"family": BASELINE, "acc": float(b_vec.mean() * 100), "n_seeds": len(seeds[BASELINE])},
               "n_dev_utterances": len(idx), "bootstrap_B": B, "families": rows,
               "selected": [f for f, r in rows.items() if r["selected"]]}
    json.dump(payload, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nselected:", ", ".join(payload["selected"]) or "(none)")


if __name__ == "__main__":
    main()
