#!/usr/bin/env python3
"""Aggregate seed-variance runs (results/domain_tuning/skit_seedvar_*.json) into
mean +/- std per condition and evaluation point. Reads JSON only (main venv).

Filenames are skit_seedvar_<condition>_s<seed>.json; each is a domain-tuning output
with per_ratio rows (and optionally real_only_baseline). We group every data
point by (condition, point) and report the seed mean/std.

Usage:  python experiments/domain_tuning/aggregate_seed_variance.py
"""
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict


def main():
    rows = defaultdict(list)  # (condition, point) -> [acc%, ...]
    n_files = 0
    for p in sorted(glob.glob("results/domain_tuning/skit_seedvar_*.json")):
        m = re.match(r"skit_seedvar_(.+)_s(\d+)\.json", os.path.basename(p))
        if not m:
            continue
        n_files += 1
        cond = m.group(1)
        d = json.load(open(p, encoding="utf-8"))
        for r in d.get("per_ratio", []):
            rows[(cond, f"ratio_{r['ratio']}")].append(r["test_intent_acc"] * 100)
        ro = d.get("real_only_baseline")
        if ro:
            rows[(cond, "real_only")].append(ro["test_intent_acc"] * 100)

    if not rows:
        print("No skit_seedvar_*.json found in results/domain_tuning/. Run run_seed_variance.sh first.")
        return

    print(f"Aggregated {n_files} run file(s).\n")
    print(f"{'condition':16} {'point':>11} {'n':>2} {'mean':>7} {'std':>6}  seeds")
    print("-" * 60)
    for (cond, pt), accs in sorted(rows.items()):
        mean = st.mean(accs)
        sd = st.stdev(accs) if len(accs) > 1 else 0.0
        vals = " ".join(f"{a:.2f}" for a in accs)
        print(f"{cond:16} {pt:>11} {len(accs):>2} {mean:7.2f} {sd:6.2f}  [{vals}]")


if __name__ == "__main__":
    main()
