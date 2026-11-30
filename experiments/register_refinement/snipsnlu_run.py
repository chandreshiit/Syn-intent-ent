#!/usr/bin/env python3
"""
Snips NLU (CRF) run for the rebuilt SNIPS text results, one condition per process.
Runs in the Snips NLU environment (Python 3.8, requirements/snipsnlu.txt); keep this file
Python 3.8 compatible.

  * the real 80/20 split is fixed (random_state=42) for every run; --seed sets only the
    Snips NLU engine random_state;
  * entity gazetteers come only from the training data of the run:
      synth_only -> the synthetic dataset's entity block,
      real_only  -> values of the real training utterances,
      mix        -> synthetic block + values of the real training utterances;
  * per-utterance predictions are stored for paired tests.

Eval sets: --eval test (353 real test utterances) | pool (1,412 real train pool; synth_only only) |
           slice (the real slice drawn with --ratio/--draw; synth_only only).

Usage:
  python experiments/register_refinement/snipsnlu_run.py --train mix \
      --synth data/snips_register_refinement/v2_clean/dataset.json \
      --ratio 0.1 --draw 3 --seed 45 --eval test --out results/register_refinement/sweep/<name>.json
"""
import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict

REAL_DATASET = "data/snips_real_close/dataset.json"
SPLIT_SEED = 42
CUSTOM_ENTITY = {"automatically_extensible": False, "entity_type": "custom", "use_synonyms": True}


def flatten(ds):
    return [(intent, u) for intent, block in ds["intents"].items() for u in block["utterances"]]


def utt_text(u):
    return "".join(c.get("text", "") for c in u.get("data", [])).strip()


def stratified_subsample(items, fraction, seed):
    """items: list of (flat_index, intent, utt). Same rule as the original sweeps."""
    if fraction >= 1.0:
        return list(items)
    if fraction <= 0.0:
        return []
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    rng = random.Random(seed)
    out = []
    for intent in sorted(by):
        group = by[intent]
        n = max(1, int(round(len(group) * fraction)))
        out.extend(rng.sample(group, min(n, len(group))))
    rng.shuffle(out)
    return out


def entities_from_utterances(utts, base=None):
    """Entity block with values taken from `utts` (list of utterance dicts), merged into `base`."""
    ents = copy.deepcopy(base) if base else {}
    for u in utts:
        for c in u.get("data", []):
            ent = c.get("entity")
            if not ent:
                continue
            if ent.startswith("snips/"):
                ents.setdefault(ent, {"entity_type": "builtin"})
                continue
            block = ents.setdefault(ent, dict(copy.deepcopy(CUSTOM_ENTITY), data=[]))
            seen = {d["value"].lower() for d in block["data"]}
            value = c.get("text", "").strip()
            if value and value.lower() not in seen:
                block["data"].append({"value": value, "synonyms": []})
    return ents


def slots(u):
    return [(c["slot_name"], c.get("text", "").strip().lower()) for c in u.get("data", []) if c.get("slot_name")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["synth_only", "real_only", "mix"], required=True)
    ap.add_argument("--synth", default=None)
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--draw", type=int, default=0, help="Real-slice draw id (slice seed = 1000*draw + ratio*1000)")
    ap.add_argument("--seed", type=int, default=42, help="Snips NLU engine random_state")
    ap.add_argument("--eval", choices=["test", "pool", "slice"], default="test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.train != "real_only" and not args.synth:
        ap.error("--synth is required for synth_only and mix")
    if args.eval != "test" and args.train != "synth_only":
        ap.error("--eval pool/slice overlaps real training data; only valid for synth_only")

    from sklearn.model_selection import train_test_split
    from snips_nlu import SnipsNLUEngine
    from snips_nlu.default_configs import CONFIG_EN

    real = json.load(open(REAL_DATASET, encoding="utf-8"))
    rflat = [(i, intent, u) for i, (intent, u) in enumerate(flatten(real))]
    pool, test = train_test_split(rflat, test_size=0.20, stratify=[x[1] for x in rflat],
                                  random_state=SPLIT_SEED)
    slice_seed = 1000 * args.draw + int(round(args.ratio * 1000))
    real_slice = stratified_subsample(sorted(pool, key=lambda x: x[0]), args.ratio, slice_seed)

    synth = json.load(open(args.synth, encoding="utf-8")) if args.synth else None
    train_utts = defaultdict(list)
    if synth and args.train in ("synth_only", "mix"):
        for intent, u in flatten(synth):
            train_utts[intent].append(u)
    if args.train in ("real_only", "mix"):
        for _, intent, u in real_slice:
            train_utts[intent].append(u)

    base_entities = copy.deepcopy(synth["entities"]) if (synth and args.train != "real_only") else None
    real_train_utts = [u for _, _, u in real_slice] if args.train != "synth_only" else []
    entities = entities_from_utterances(real_train_utts, base_entities) if args.train != "synth_only" \
        else copy.deepcopy(synth["entities"])
    intents = list(real["intents"].keys())
    train_ds = {"language": real.get("language", "en"),
                "intents": {i: {"utterances": train_utts.get(i, [])} for i in intents},
                "entities": entities}

    eval_items = {"test": test, "pool": pool, "slice": real_slice}[args.eval]
    t0 = time.time()
    engine = SnipsNLUEngine(config=CONFIG_EN, random_state=args.seed)
    engine.fit(train_ds)
    fit_secs = time.time() - t0

    per_utt = []
    n = intent_ok = s_tp = s_fp = s_fn = 0
    for idx, gold_intent, u in sorted(eval_items, key=lambda x: x[0]):
        text = utt_text(u)
        if not text:
            continue
        pred = engine.parse(text)
        pred_intent = (pred.get("intent") or {}).get("intentName")
        gold_s = slots(u)
        pred_s = [(s.get("slotName"), s.get("rawValue", "").strip().lower()) for s in pred.get("slots", [])] \
            if pred_intent == gold_intent else []
        used = [False] * len(gold_s)
        tp = fp = 0
        for ps in pred_s:
            hit = next((j for j, gs in enumerate(gold_s) if not used[j] and gs == ps), None)
            if hit is None:
                fp += 1
            else:
                used[hit] = True
                tp += 1
        fn = used.count(False)
        n += 1
        intent_ok += int(pred_intent == gold_intent)
        s_tp += tp
        s_fp += fp
        s_fn += fn
        per_utt.append({"real_index": idx, "text": text, "gold_intent": gold_intent, "pred_intent": pred_intent,
                        "slot_tp": tp, "slot_fp": fp, "slot_fn": fn})
    p = s_tp / (s_tp + s_fp) if s_tp + s_fp else 0.0
    r = s_tp / (s_tp + s_fn) if s_tp + s_fn else 0.0
    payload = {
        "config": vars(args),
        "sizes": {"train_synth": sum(len(v) for v in train_utts.values()) - len(real_train_utts),
                  "train_real": len(real_train_utts), "eval": n,
                  "real_labels_used_for_fitting": len(real_train_utts)},
        "entity_values": {k: len(v.get("data", [])) for k, v in entities.items()},
        "metrics": {"intent_accuracy": intent_ok / n if n else 0.0, "slot_micro_p": p, "slot_micro_r": r,
                    "slot_micro_f1": 2 * p * r / (p + r) if p + r else 0.0},
        "fit_secs": fit_secs,
        "real_slice_indices": sorted(x[0] for x in real_slice) if args.train != "synth_only" or args.eval == "slice" else [],
        "per_utt": per_utt,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(args.out + ".tmp", args.out)
    m = payload["metrics"]
    print("saved %s  intent=%.4f slot_f1=%.4f  (fit %.1fs)" % (args.out, m["intent_accuracy"], m["slot_micro_f1"], fit_secs))


if __name__ == "__main__":
    main()
