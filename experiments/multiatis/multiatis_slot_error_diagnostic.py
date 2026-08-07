#!/usr/bin/env python3
"""Slot-error stratification for MultiATIS++.

Mechanistic test of the projection hypothesis from
multiatis_projection_diagnostic.py. If the per-language slot gap is a
cross-lingual PROJECTION artifact (source slots that Stage 2 could not relocate
were left tagged O in the training data), then the synthetic-only model should
fail on the real test set by MISSING spans (recall failure), not by mislabeling
them --- and the recall failure should track each language's training-time
projection rate. Phrasing failure would instead show up as boundary/type errors,
not wholesale missed spans.

For each language we retrain the synthetic-only BERT (reusing bert_alone, seed
42, 20 epochs, exactly as multiatis_multilingual_baselines.py), evaluate on the
real test split, then parse the CoNLL prediction dump into a span-level error
taxonomy:

  missed      : a gold span with NO overlapping predicted span (model said O) ->
                the projection-failure signature (pure recall loss).
  boundary    : a predicted span overlaps the gold span, same type, wrong extent.
  type        : a predicted span matches the gold extent, wrong slot type.
  spurious    : a predicted span with no gold overlap (false positive).

Outputs results/multiatis/multiatis_slot_error_diagnostic.json with per-language
precision / recall / missed-rate, and the correlation of recall (and missed
rate) with the training projection rate.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

# Make the sibling experiment module importable when run as a script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from slu_gap import paths  # noqa: E402

# Keep heavy caches / tmp off the boot drive.
_ETMP = str(paths.scratch("multiatis_err"))
os.environ.setdefault("TMPDIR", _ETMP)
os.environ.setdefault("TEMP", _ETMP)
os.environ.setdefault("TMP", _ETMP)

# bert_alone reads sys.argv[1] as a seed at import time; shield it, and import
# everything heavy under the shield so the sibling module's imports are safe too.
_saved_argv = sys.argv
sys.argv = [sys.argv[0], "42"]
from slu_gap.models import bert_alone  # noqa: E402
from slu_gap.models.conlleval import evaluate_conll  # noqa: E402
from multiatis_multilingual_baselines import load_bio_split, write_tsv  # noqa: E402
sys.argv = _saved_argv

# Training-time projection rate per language (multiatis_projection_diagnostic.py).
PROJ_RATE = {"en": 100.0, "es": 89.5, "pt": 91.9, "de": 88.6, "fr": 91.0,
             "zh": 74.2, "ja": 71.3, "hi": 81.2, "tr": 69.3}
LANG_NAME = {"en": "English", "es": "Spanish", "pt": "Portuguese",
             "de": "German", "fr": "French", "zh": "Chinese",
             "ja": "Japanese", "hi": "Hindi", "tr": "Turkish"}


def spans_from_bio(tags):
    """Yield (start, end_exclusive, type) spans from a BIO tag list."""
    spans = []
    i = 0
    n = len(tags)
    while i < n:
        t = tags[i]
        if t.startswith("B-"):
            typ = t[2:]
            j = i + 1
            while j < n and tags[j] == f"I-{typ}":
                j += 1
            spans.append((i, j, typ))
            i = j
        else:
            i += 1
    return spans


def predict_word_level(model, eval_input, tokenizer, intent2idx, label2idx):
    """Word-level aligned (gold, pred) BIO sequences from the model.

    Replicates the prediction loop of bert_alone.evaluate so the gold and pred
    columns share the same subword-to-word alignment. (The conll.pred dump that
    evaluate writes to disk re-reads gold from the TSV and misaligns it against
    the merged predictions, so it cannot be used for span metrics.)
    """
    model.eval()
    idx2label = {v: k for k, v in label2idx.items()}
    ds = bert_alone.ICSlDataset(eval_input, tokenizer, label2idx, intent2idx)
    pad_label_id = label2idx[bert_alone.PAD]
    loader = DataLoader(ds, batch_size=16, shuffle=False,
                        collate_fn=lambda b: bert_alone.collate_fn(
                            b, tokenizer.pad_token_id, pad_label_id))
    gold_seqs, pred_seqs = [], []
    with torch.no_grad():
        for batch in loader:
            token_ids = batch["token_ids"].to(bert_alone.device)
            label_ids = batch["label_ids"].to(bert_alone.device)
            attn = (token_ids != tokenizer.pad_token_id).float()
            _, slot_logits = model(token_ids, attn)
            slot_preds = slot_logits.argmax(dim=-1).cpu().numpy()
            slot_labels_np = label_ids[:, 1:].cpu().numpy()  # skip [CLS]
            for pred, label, length, alignment in zip(
                    slot_preds, slot_labels_np, batch["valid_lengths"],
                    batch["alignments"]):
                length = length.item() - 2  # exclude [CLS], [SEP]
                pl = [idx2label.get(p, "O") for p in pred[:length]]
                gl = [idx2label.get(l, "O") for l in label[:length]]
                if alignment:
                    pl = bert_alone.merge_slots(pl, alignment)
                    gl = bert_alone.merge_slots(gl, alignment)
                gold_seqs.append(gl)
                pred_seqs.append(pl)
    return gold_seqs, pred_seqs


def error_taxonomy(blocks):
    tp = fn_missed = fn_boundary = fn_type = spurious = 0
    n_gold = n_pred = 0
    for gold, pred in blocks:
        gspans = spans_from_bio(gold)
        pspans = spans_from_bio(pred)
        n_gold += len(gspans)
        n_pred += len(pspans)
        pset = set(pspans)
        # index predicted spans by covered positions for overlap checks
        for (gs, ge, gt) in gspans:
            if (gs, ge, gt) in pset:
                tp += 1
                continue
            gpos = set(range(gs, ge))
            overlap = [(ps, pe, pt) for (ps, pe, pt) in pspans
                       if set(range(ps, pe)) & gpos]
            if not overlap:
                fn_missed += 1
            elif any(ps == gs and pe == ge for (ps, pe, pt) in overlap):
                fn_type += 1          # right extent, wrong type
            else:
                fn_boundary += 1      # overlaps but wrong extent
        # spurious = predicted spans not exactly matching any gold
        gset = set(gspans)
        for ps in pspans:
            if ps not in gset:
                gpos_any = any(set(range(ps[0], ps[1])) & set(range(gs, ge))
                               for (gs, ge, gt) in gspans)
                if not gpos_any:
                    spurious += 1
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n_gold_spans": n_gold, "n_pred_spans": n_pred, "tp": tp,
        "precision": round(precision * 100, 2), "recall": round(recall * 100, 2),
        "span_f1": round(f1 * 100, 2),
        "missed": fn_missed, "boundary": fn_boundary, "type": fn_type,
        "spurious": spurious,
        "missed_rate": round(fn_missed / n_gold * 100, 2) if n_gold else 0.0,
        "missed_share_of_errors": round(
            fn_missed / (fn_missed + fn_boundary + fn_type) * 100, 2)
        if (fn_missed + fn_boundary + fn_type) else 0.0,
    }


def run_lang(lang, tmp_root, epochs):
    print(f"\n{'='*60}\n{lang} ({LANG_NAME[lang]})\n{'='*60}", flush=True)
    ldir = os.path.join(tmp_root, lang)
    os.makedirs(ldir, exist_ok=True)
    paths = {}
    for split in ("train", "dev", "test"):
        utts, bio, intents = load_bio_split(lang, split)
        p = os.path.join(ldir, f"{split}.tsv")
        write_tsv(p, utts, bio, intents)
        paths[split] = p
    intent2idx, label2idx = bert_alone.get_label_indices(paths["train"])
    bert_alone.model_dir = os.path.join(ldir, "ckpt")
    os.makedirs(bert_alone.model_dir, exist_ok=True)

    t0 = time.time()
    model = bert_alone.train(f"bert_{lang}", paths["train"], paths["dev"],
                             intent2idx, label2idx, epochs=epochs)
    tokenizer = bert_alone.BertTokenizer.from_pretrained("bert-base-multilingual-uncased")
    intent_acc, slot_f1 = bert_alone.evaluate(
        model, paths["test"], tokenizer, intent2idx, label2idx,
        model_path=os.path.join(bert_alone.model_dir, f"bert_{lang}.pt"))
    # Recompute aligned word-level sequences for the span-level taxonomy.
    gold_seqs, pred_seqs = predict_word_level(
        model, paths["test"], tokenizer, intent2idx, label2idx)
    secs = time.time() - t0

    tax = error_taxonomy(list(zip(gold_seqs, pred_seqs)))
    # Sanity: my span F1 should match bert_alone's reported slot F1.
    chk = evaluate_conll(gold_seqs, pred_seqs)
    tax["conll_check_f1"] = round(chk["f1"] * 100, 2)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(ldir, ignore_errors=True)

    tax.update({"lang": lang, "language": LANG_NAME[lang],
                "projection_rate": PROJ_RATE[lang],
                "intent_acc": round(intent_acc * 100, 2),
                "slot_f1": round(slot_f1 * 100, 2),
                "train_secs": round(secs, 1)})
    print(f"  slotF1={tax['slot_f1']} (span-check {tax['conll_check_f1']})  "
          f"P={tax['precision']} R={tax['recall']}  "
          f"missed_rate={tax['missed_rate']} "
          f"missed_share={tax['missed_share_of_errors']}%", flush=True)
    return tax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--languages", nargs="+",
                    default=["en", "es", "pt", "de", "fr", "zh", "ja", "hi", "tr"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/multiatis/multiatis_slot_error_diagnostic.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tmp_root = tempfile.mkdtemp(prefix="mati_err_", dir=_ETMP)
    results = []
    for lang in args.languages:
        try:
            results.append(run_lang(lang, tmp_root, args.epochs))
        except Exception as e:
            import traceback
            traceback.print_exc()
            results.append({"lang": lang, "error": str(e)})
        json.dump({"per_language": results}, open(args.out, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)

    # Correlations over translated languages (exclude English source).
    ok = [r for r in results if "recall" in r and r["lang"] != "en"]
    corr = {}
    if len(ok) >= 3:
        try:
            from scipy import stats
            pr = [r["projection_rate"] for r in ok]
            rc = [r["recall"] for r in ok]
            pc = [r["precision"] for r in ok]
            mr = [r["missed_rate"] for r in ok]
            corr = {
                "proj_vs_recall": list(map(lambda x: round(x, 4), stats.pearsonr(pr, rc))),
                "proj_vs_precision": list(map(lambda x: round(x, 4), stats.pearsonr(pr, pc))),
                "proj_vs_missed_rate": list(map(lambda x: round(x, 4), stats.pearsonr(pr, mr))),
            }
        except Exception as e:
            corr = {"error": str(e)}
    json.dump({"per_language": results, "correlations": corr},
              open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n==== summary ====")
    print(f"{'lang':11}{'proj%':>7}{'P':>7}{'R':>7}{'miss%':>7}{'miss/err%':>10}")
    for r in results:
        if "recall" in r:
            print(f"{r['language']:11}{r['projection_rate']:7.1f}{r['precision']:7.1f}"
                  f"{r['recall']:7.1f}{r['missed_rate']:7.1f}{r['missed_share_of_errors']:10.1f}")
    print("correlations:", json.dumps(corr))
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
