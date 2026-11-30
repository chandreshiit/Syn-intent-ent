#!/usr/bin/env python3
"""
Development-pool register diagnosis: tag every utterance of the 1,412-utterance real train pool with
its register family using TAGGING_PROMPT (Llama-3.2 via Ollama, temperature 0).

Also writes a blind human-check sheet: 100 random pool utterances (random.Random(42)) without the
model labels. The test split is never used.

Outputs:
  results/register_refinement/register_tags_pool.json
  results/register_refinement/human_check_sheet.csv   (utterance_id, utterance, family = to fill in)
"""

import csv
import json
import os
import random
import re
import sys

from ollama import chat
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from register_prompts import TAGGING_PROMPT  # noqa: E402

REAL = "data/snips_real_close/dataset.json"
OUT = "results/register_refinement/register_tags_pool.json"
SHEET = "results/register_refinement/human_check_sheet.csv"
LABELS = ["first_person", "explanatory", "indirect", "colloquial", "imperative", "other"]


def pool_utterances():
    real = json.load(open(REAL, encoding="utf-8"))
    flat = [(i, intent, "".join(c["text"] for c in u["data"]).strip())
            for i, (intent, u) in enumerate((it, u) for it, b in real["intents"].items() for u in b["utterances"])]
    pool, _ = train_test_split(flat, test_size=0.20, stratify=[x[1] for x in flat], random_state=42)
    return sorted(pool, key=lambda x: x[0])


def tag(utterance, retries=3):
    for _ in range(retries):
        resp = chat(model="llama3.2", messages=[{"role": "user", "content": TAGGING_PROMPT.format(utterance=utterance)}],
                    options={"temperature": 0})
        m = re.search(r"\{.*?\}", resp.message.content, re.S)
        if m:
            try:
                fam = json.loads(m.group(0)).get("family", "").strip().lower()
                if fam in LABELS:
                    return fam, resp.message.content
            except json.JSONDecodeError:
                pass
    return "unparsed", resp.message.content


def main():
    pool = pool_utterances()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = {}
    if os.path.exists(OUT):
        done = {r["real_index"]: r for r in json.load(open(OUT, encoding="utf-8"))["tags"]}
    rows = list(done.values())
    for idx, intent, text in tqdm(pool, desc="tagging"):
        if idx in done:
            continue
        fam, raw = tag(text)
        rows.append({"real_index": idx, "intent": intent, "text": text, "family": fam, "raw": raw})
        if len(rows) % 100 == 0:
            json.dump({"model": "llama3.2", "temperature": 0, "tags": rows}, open(OUT, "w", encoding="utf-8"), indent=1)
    rows.sort(key=lambda r: r["real_index"])
    json.dump({"model": "llama3.2", "temperature": 0, "tags": rows}, open(OUT, "w", encoding="utf-8"), indent=1)

    sample = random.Random(42).sample(pool, 100)
    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utterance_id", "utterance", "family (one of: " + ", ".join(LABELS) + ")"])
        for idx, _, text in sample:
            w.writerow([idx, text, ""])
    counts = {}
    for r in rows:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
