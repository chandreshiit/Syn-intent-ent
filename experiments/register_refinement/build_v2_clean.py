#!/usr/bin/env python3
"""
v2-clean: the cleanup in experiments/ablations/snips_synth_v2_cleanup.py with room statistics taken
from the real training pool only.

  * missing room names and copy counts K come from the 1,412-utterance real train pool (stratified
    80/20 split, random_state=42, the split every SNIPS text run uses); no test data is read for them.
Step 1 (demote the synthetic room="room" mislabels) is intrinsic to the synthetic data.
Same SEED, K bounds and exclusion rule as the original cleanup.

Output: data/snips_register_refinement/v2_clean/dataset.json + CLEANUP_NOTES.md
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict

from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ablations"))
from snips_synth_v2_cleanup import (  # noqa: E402
    SEED, UTTS_PER_ROOM_MAX, UTTS_PER_ROOM_MIN, substitute_room, unmark_room_slot,
    utt_room_index, utt_room_slot,
)

REAL = "data/snips_real_close/dataset.json"
SYNTH_V1 = "data/snips_synth_for_snipsnlu/dataset.json"
OUT_DIR = "data/snips_register_refinement/v2_clean"
EXCLUDE = {"room", "room.", "flat room", "house room", "cella room"}  # same rule as the original


def real_train_pool(real):
    flat, labels = [], []
    for intent, block in real["intents"].items():
        for u in block["utterances"]:
            flat.append((intent, u))
            labels.append(intent)
    pool, _ = train_test_split(flat, test_size=0.20, stratify=labels, random_state=42)
    return pool


def main():
    rng = random.Random(SEED)
    synth = json.load(open(SYNTH_V1, encoding="utf-8"))
    real = json.load(open(REAL, encoding="utf-8"))
    pool = real_train_pool(real)
    intents = list(synth["intents"].keys())
    orig_counts = {i: len(synth["intents"][i]["utterances"]) for i in intents}
    notes = ["# SNIPS synth v2-clean notes\n",
             f"Source: `{SYNTH_V1}`; room statistics from the real train pool only (n={len(pool)}).\n"]

    fixed = 0
    for intent in intents:
        for u in synth["intents"][intent]["utterances"]:
            if utt_room_slot(u) == "room":
                u["data"] = unmark_room_slot(u)["data"]
                fixed += 1
    notes.append(f"\n## Step 1: unmark bogus room='room' slots\nFixed {fixed} synth utterances.\n")

    pool_rooms = Counter()
    for _, u in pool:
        for c in u["data"]:
            if c.get("slot_name") == "room":
                v = c.get("text", "").strip().lower()
                if v:
                    pool_rooms[v] += 1
    synth_rooms = Counter()
    for intent in intents:
        for u in synth["intents"][intent]["utterances"]:
            for c in u["data"]:
                if c.get("slot_name") == "room":
                    v = c.get("text", "").strip().lower()
                    if v:
                        synth_rooms[v] += 1
    missing = {r: n for r, n in pool_rooms.items() if r not in synth_rooms and r not in EXCLUDE}
    notes.append(f"\n## Step 2: expand for room values seen in the train pool but not in synth\n"
                 f"Missing (after exclusion rule): {len(missing)}\n")
    for r, n in sorted(missing.items(), key=lambda x: -x[1]):
        notes.append(f"- `{r}`: pool n={n}\n")

    room_utts = defaultdict(list)
    for intent in intents:
        for i, u in enumerate(synth["intents"][intent]["utterances"]):
            if utt_room_index(u) is not None:
                room_utts[intent].append(i)
    max_n = max(missing.values()) if missing else 1
    added = defaultdict(int)
    for room, n in sorted(missing.items(), key=lambda x: -x[1]):
        k = max(UTTS_PER_ROOM_MIN, min(UTTS_PER_ROOM_MAX, int(round(n / max_n * UTTS_PER_ROOM_MAX))))
        for _ in range(k):
            intent = rng.choice(list(room_utts.keys()))
            src = synth["intents"][intent]["utterances"][rng.choice(room_utts[intent])]
            synth["intents"][intent]["utterances"].append(substitute_room(src, room))
            added[intent] += 1

    os.makedirs(OUT_DIR, exist_ok=True)
    new_counts = {i: len(synth["intents"][i]["utterances"]) for i in intents}
    notes.append("\n## Final counts\n| Intent | before | after |\n|---|---:|---:|\n")
    for i in intents:
        notes.append(f"| {i} | {orig_counts[i]} | {new_counts[i]} |\n")
    notes.append(f"| **TOTAL** | **{sum(orig_counts.values())}** | **{sum(new_counts.values())}** |\n")
    with open(os.path.join(OUT_DIR, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(synth, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "CLEANUP_NOTES.md"), "w", encoding="utf-8") as f:
        f.write("".join(notes))
    print(f"missing rooms from pool: {len(missing)}  added: {sum(added.values())}  "
          f"total: {sum(orig_counts.values())} -> {sum(new_counts.values())}")


if __name__ == "__main__":
    main()
