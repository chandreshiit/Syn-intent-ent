#!/usr/bin/env python3
"""
Instantiate the register templates (register_templates.py) and build:
  * ablation datasets  : v2-clean + 60 utterances of ONE family (45 with room / 15 without,
                         balanced across the 6 intents)          -> data/snips_register_refinement/ablation/<family>/
  * v3-clean           : v2-clean + 249 utterances split equally across the SELECTED families,
                         superset of that family's ablation additions  (--v3 fam1 fam2 ...)

Every instantiated utterance is dropped if it is an exact (normalised) or token-Jaccard >= 0.8 match of
any of the 1,765 real SNIPS utterances, or a duplicate of an utterance already added. Slot values come
from the ontology taxonomy only. Nothing here reads the real test split.

Run from the repository root after build_v2_clean.py:
  python experiments/register_refinement/build_family_datasets.py                 # ablation sets
  python experiments/register_refinement/build_family_datasets.py --v3 first_person explanatory \
      indirect imperative colloquial                                             # v3-clean

Reports (data/snips_register_refinement/template_instantiation_report.json): per family the number instantiated,
dropped as near-duplicates of real, and the maximum Jaccard against real among those kept.
"""

import argparse
import copy
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from register_templates import TEMPLATES  # noqa: E402

TAXONOMY = "pipelines/snips/config/snips_slot_taxonomy.json"
REAL = "data/snips_real_close/dataset.json"
V2_CLEAN = "data/snips_register_refinement/v2_clean/dataset.json"
ROOT = "data/snips_register_refinement"
ENTITY = {"room": "house_room_unique", "color": "color", "brightness": "snips/number"}
TOKEN = re.compile(r"[a-z0-9']+")
INTENTS = ["DecreaseBrightness", "IncreaseBrightness", "SetLightBrightness", "SetLightColor",
           "SwitchLightOff", "SwitchLightOn"]
ABLATION_BUDGET = {"with_room": 45, "no_room": 15}
V3_TOTAL = 249
V3_ROOM_SHARE = 0.75
JACCARD_MAX = 0.8


def ontology():
    tax = json.load(open(TAXONOMY, encoding="utf-8"))
    rooms = [r for r in tax["slot_types"]["room"]["values"] if r != "room"]
    colors = list(tax["slot_types"]["color"]["values"])
    for syns in tax["slot_types"]["color"].get("synonyms", {}).values():
        colors.extend(syns)
    b = tax["slot_types"]["brightness"]
    return rooms, colors, list(b["word_values"]) + list(b["digit_values"])


def tokens(s):
    return TOKEN.findall(s.lower())


def instantiate(template, rng, rooms, colors, brightness):
    values = {}
    text = template
    for name, pool in (("room", rooms), ("color", colors), ("brightness", brightness)):
        token = "{" + name + "}"
        if token in text:
            values[name] = rng.choice(pool)
            text = text.replace(token, values[name])
    spans = []
    for name, val in values.items():
        m = re.search(r"(?<![a-z0-9'])" + re.escape(val) + r"(?![a-z0-9'])", text)
        if not m:
            return None
        spans.append((m.start(), name, val))
    spans.sort()
    data, cur = [], 0
    for start, name, val in spans:
        if start > cur:
            data.append({"text": text[cur:start]})
        data.append({"text": val, "slot_name": name, "entity": ENTITY[name]})
        cur = start + len(val)
    if cur < len(text):
        data.append({"text": text[cur:]})
    return {"data": data}, text


def candidate_pool(family, rooms, colors, brightness, real_norm, real_sets, seed=42, tries=60):
    """{(intent, variant): [ (utterance, text, max_jaccard) ]} of unique, non-near-duplicate utterances."""
    rng = random.Random(seed)
    pool, stats = {}, {"instantiated": 0, "dropped_near_real": 0, "dropped_dup": 0}
    seen = set()
    for intent in INTENTS:
        for variant in ("with_room", "no_room"):
            out = []
            for template in TEMPLATES[family][intent][variant]:
                for _ in range(tries):
                    made = instantiate(template, rng, rooms, colors, brightness)
                    if not made:
                        continue
                    utt, text = made
                    stats["instantiated"] += 1
                    norm = " ".join(tokens(text))
                    if norm in seen:
                        stats["dropped_dup"] += 1
                        continue
                    tset = set(tokens(text))
                    jac = max(len(tset & r) / max(1, len(tset | r)) for r in real_sets)
                    if norm in real_norm or jac >= JACCARD_MAX:
                        stats["dropped_near_real"] += 1
                        continue
                    seen.add(norm)
                    out.append((utt, text, jac))
            pool[(intent, variant)] = out
    return pool, stats


def take(pool, budget_with, budget_no, rng, exclude=()):
    """Balanced across intents: returns list of (intent, utterance, text)."""
    chosen, used = [], set(exclude)
    for variant, budget in (("with_room", budget_with), ("no_room", budget_no)):
        per = [budget // len(INTENTS) + (1 if i < budget % len(INTENTS) else 0) for i in range(len(INTENTS))]
        for intent, k in zip(INTENTS, per):
            avail = [c for c in pool[(intent, variant)] if c[1] not in used]
            rng.shuffle(avail)
            for utt, text, _ in avail[:k]:
                used.add(text)
                chosen.append((intent, utt, text))
    return chosen


def write_dataset(v2, added, out_dir):
    ds = copy.deepcopy(v2)
    for intent, utt, _ in added:
        ds["intents"][intent]["utterances"].append(utt)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(ds, open(os.path.join(out_dir, "dataset.json"), "w", encoding="utf-8"), indent=1)
    json.dump([{"intent": i, "text": t} for i, _, t in added],
              open(os.path.join(out_dir, "added.json"), "w", encoding="utf-8"), indent=1)
    return sum(len(b["utterances"]) for b in ds["intents"].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", nargs="*", default=None, help="Selected families; build v3-clean from them")
    ap.add_argument("--tag", default="v3_clean")
    args = ap.parse_args()
    rooms, colors, brightness = ontology()
    real = json.load(open(REAL, encoding="utf-8"))
    real_texts = ["".join(c["text"] for c in u["data"]).strip() for b in real["intents"].values() for u in b["utterances"]]
    real_norm = {" ".join(tokens(t)) for t in real_texts}
    real_sets = [set(tokens(t)) for t in real_texts]
    v2 = json.load(open(V2_CLEAN, encoding="utf-8"))

    pools, report = {}, {}
    for family in TEMPLATES:
        pools[family], report[family] = candidate_pool(family, rooms, colors, brightness, real_norm, real_sets)
        report[family]["unique_candidates"] = sum(len(v) for v in pools[family].values())
        report[family]["max_jaccard_kept"] = max((c[2] for v in pools[family].values() for c in v), default=0)

    if args.v3 is None:
        write_dataset(v2, [], os.path.join(ROOT, "ablation", "v2_clean"))
        for family in TEMPLATES:
            added = take(pools[family], ABLATION_BUDGET["with_room"], ABLATION_BUDGET["no_room"], random.Random(42))
            total = write_dataset(v2, added, os.path.join(ROOT, "ablation", family))
            report[family]["ablation_added"] = len(added)
            print(f"{family:13s} candidates={report[family]['unique_candidates']:4d} "
                  f"dropped_near_real={report[family]['dropped_near_real']:3d} "
                  f"added={len(added):3d} total={total}")
    else:
        fams = args.v3
        per_family = [V3_TOTAL // len(fams) + (1 if i < V3_TOTAL % len(fams) else 0) for i in range(len(fams))]
        added = []
        for family, n in zip(fams, per_family):
            n_with = int(round(n * V3_ROOM_SHARE))
            added.extend(take(pools[family], n_with, n - n_with, random.Random(7)))
        total = write_dataset(v2, added, os.path.join(ROOT, args.tag))
        print(f"{args.tag}: +{len(added)} utterances over v2-clean -> {total} (families: {', '.join(fams)})")
        report["v3"] = {"families": fams, "added": len(added), "total": total}

    json.dump(report, open(os.path.join(ROOT, "template_instantiation_report.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
