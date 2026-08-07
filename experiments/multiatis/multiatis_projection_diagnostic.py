#!/usr/bin/env python3
"""Diagnostic for the MultiATIS++ slot-F1 degradation.

Question: is the per-language slot-F1 drop (worst on Japanese and Turkish) a
phrasing effect, or a cross-lingual slot-projection artifact of Stage 2?

Phrasing is a property of the shared English source and is therefore held
constant across all nine languages; it cannot by itself produce a per-language
slot gradient. So we test whether the gradient tracks the success rate of the
value-based slot projection instead.

For every language we recompute, from the saved BIO output, the fraction of
original English slots that Stage 2 managed to relocate in the translated
sentence (a B- tag was emitted). We then correlate that projection success rate
with the synthetic-only slot F1 (from multiatis_multilingual_baselines.json) and
compare the size of the slot drop against the intent drop.

Reads only JSON (main venv). Writes results/multiatis/multiatis_projection_diagnostic.json.
"""
import json
import os
from collections import defaultdict

try:
    from scipy import stats
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

BIO = "data/multiatis_multilingual_pipeline/multiatis_bio_all_languages_fixed.json"

# Synthetic-only BERT results (multiatis_multilingual_baselines.json), percent.
SLOT_F1 = {"English": 90.53, "Spanish": 82.21, "Portuguese": 84.42,
           "German": 86.20, "French": 81.60, "Chinese": 80.33,
           "Japanese": 62.21, "Hindi": 69.13, "Turkish": 57.35}
INTENT = {"English": 100.00, "Spanish": 99.55, "Portuguese": 99.44,
          "German": 98.65, "French": 99.33, "Chinese": 97.87,
          "Japanese": 95.74, "Hindi": 94.13, "Turkish": 88.81}
ORDER = ["English", "Spanish", "Portuguese", "German", "French",
         "Chinese", "Japanese", "Hindi", "Turkish"]


def main():
    data = json.load(open(BIO, encoding="utf-8"))
    exp = defaultdict(int)      # slots that should be projected (from source)
    found = defaultdict(int)    # slots actually relocated (B- tag emitted)
    nutt = defaultdict(int)     # utterances per language
    utt_miss = defaultdict(int)  # utterances losing >= 1 slot to projection

    for it in data:
        lang = it.get("language", "?")
        e = len(it.get("slots", []) or [])
        f = sum(1 for t in it.get("bio_tags", "").split() if t.startswith("B-"))
        exp[lang] += e
        found[lang] += min(f, e)
        nutt[lang] += 1
        if e > 0 and f < e:
            utt_miss[lang] += 1

    rows = []
    for L in ORDER:
        pr = found[L] / exp[L] * 100 if exp[L] else 0.0
        rows.append({
            "language": L,
            "slots_expected": exp[L],
            "slots_projected": found[L],
            "projection_rate": round(pr, 1),
            "utts_losing_a_slot_pct": round(utt_miss[L] / nutt[L] * 100, 1),
            "slot_f1": SLOT_F1[L],
            "intent_acc": INTENT[L],
        })

    # correlations over the eight translated languages (English is the source
    # and projects trivially at 100%, so it is excluded from the correlation).
    tr = [r for r in rows if r["language"] != "English"]
    pr = [r["projection_rate"] for r in tr]
    sf = [r["slot_f1"] for r in tr]
    it_ = [r["intent_acc"] for r in tr]
    corr = {}
    if HAVE_SCIPY:
        r_s, p_s = stats.pearsonr(pr, sf)
        rho, prho = stats.spearmanr(pr, sf)
        r_i, p_i = stats.pearsonr(pr, it_)
        corr = {
            "pearson_proj_slotf1": {"r": round(r_s, 3), "p": round(p_s, 4),
                                    "r2": round(r_s ** 2, 3)},
            "spearman_proj_slotf1": {"rho": round(rho, 3), "p": round(prho, 4)},
            "pearson_proj_intent": {"r": round(r_i, 3), "p": round(p_i, 4)},
        }

    out = {"per_language": rows, "correlations_8_translated_langs": corr,
           "note": "Projection rate = fraction of source slots relocated in the "
                   "translated sentence (Stage 2). English excluded from "
                   "correlations (source language, trivial projection)."}
    os.makedirs("results/multiatis", exist_ok=True)
    op = "results/multiatis/multiatis_projection_diagnostic.json"
    json.dump(out, open(op, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    hdr = f"{'lang':11}{'proj%':>7}{'miss%':>7}{'slotF1':>8}{'intent':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['language']:11}{r['projection_rate']:7.1f}"
              f"{r['utts_losing_a_slot_pct']:7.1f}{r['slot_f1']:8.2f}"
              f"{r['intent_acc']:8.2f}")
    if corr:
        c = corr["pearson_proj_slotf1"]
        print(f"\nprojection vs slot F1 : r={c['r']} p={c['p']} r^2={c['r2']}")
        print(f"projection vs intent  : r={corr['pearson_proj_intent']['r']} "
              f"p={corr['pearson_proj_intent']['p']}")
    print("\nSaved:", op)


if __name__ == "__main__":
    main()
