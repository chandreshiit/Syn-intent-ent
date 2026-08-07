#!/usr/bin/env python3
"""Aggregate SNIPS register-family ablation runs into the Table 10 view.

Reads results/ablations/<prefix><family>[_seed<s>].json (each a snips-nlu
domain-tuning output whose per_ratio[0] is the synth-only, ratio=0.0 row),
groups by family, and reports mean +/- std intent accuracy across seeds with
the gain over the v2_baseline family. Reads JSON only, so it runs in the main
venv (no snips-nlu / WSL needed).

Usage:
  python experiments/ablations/aggregate_family_ablation.py --prefix family_dev_   # dev-scored
  python experiments/ablations/aggregate_family_ablation.py --prefix family_       # original test-scored
"""
import argparse
import glob
import json
import os
import re
import statistics as st

FAM_ORDER = ["v2_baseline", "first_person", "explanatory", "colloquial",
             "indirect", "imperative"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/ablations")
    ap.add_argument("--prefix", default="family_dev_")
    args = ap.parse_args()

    by_fam = {}
    for path in sorted(glob.glob(os.path.join(args.results_dir, args.prefix + "*.json"))):
        rest = os.path.basename(path)[len(args.prefix):-5]  # strip prefix + ".json"
        m = re.match(r"(.+?)(?:_seed\d+)?$", rest)
        fam = m.group(1)
        d = json.load(open(path, encoding="utf-8"))
        rows = d.get("per_ratio") or d.get("results") or []
        r0 = next((r for r in rows if abs(float(r.get("ratio", 1)) - 0.0) < 1e-9), None)
        if r0 is None:
            continue
        rec = by_fam.setdefault(fam, {"intent": [], "slot": [], "split": r0.get("eval_split", "?")})
        rec["intent"].append(r0["intent_accuracy"] * 100)
        rec["slot"].append(r0.get("slot_micro_f1", 0.0) * 100)

    if not by_fam:
        print(f"No files match {args.prefix}*.json in {args.results_dir}")
        return

    base = st.mean(by_fam["v2_baseline"]["intent"]) if "v2_baseline" in by_fam else None
    print(f"{'family':14} {'n':>2} {'intent (mean+/-std)':>20} {'gain':>7} {'slot F1':>8}  eval")
    print("-" * 66)
    ordered = FAM_ORDER + [f for f in by_fam if f not in FAM_ORDER]
    for fam in ordered:
        if fam not in by_fam:
            continue
        v = by_fam[fam]
        ints = v["intent"]
        mean = st.mean(ints)
        sd = st.stdev(ints) if len(ints) > 1 else 0.0
        gain = (mean - base) if base is not None else float("nan")
        print(f"{fam:14} {len(ints):>2} {mean:11.2f} +/- {sd:5.2f} {gain:+7.2f} "
              f"{st.mean(v['slot']):8.2f}  {v['split']}")


if __name__ == "__main__":
    main()
