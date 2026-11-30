# Results index

Committed result files, by paper table. **Not every number in the paper has a
file here**; the gaps are listed below.

## Tables with committed files

| Paper table | File |
|---|---|
| 5: contamination | `contamination/summary.csv` (+ per-dataset `*_report.md`) |
| 6: MultiATIS++ per language | `multiatis/multiatis_multilingual_baselines.json` |
| 7: Skit-S2I interventions (seed 42) | four files, see below |
| 7: channel-matched and cloned, five seeds | `domain_tuning/skit_seedvar_{channel,voice}_s4*.json` |
| 13: 0%, five seeds | same files as the row above |
| 13: 100% and real-only, five seeds | `domain_tuning/skit_seedvar_rs_{channel,voice}_s4*.json` |
| MultiATIS++ projection (appendix) | `multiatis/multiatis_projection_diagnostic.json`, `multiatis/multiatis_slot_error_diagnostic.json` |
| Skit-S2I acoustic measurements (appendix) | `audio_characterization/skit_s2i_audio_characterization*.json` |
| SNIPS audio durations | `audio_characterization/snips_audio_characterization.json` |

## Tables without complete files

| Paper table | Status |
|---|---|
| 8: speech controls | Only the cloned and channel-matched rows (five-seed files above). No files for the three control corpora |
| 9: held-out speaker and SNR effects | No files |
| 10: SNIPS speech, five seeds | Only the seed-42 runs (`domain_tuning/snips_audio_transfer{,_f5cloned}.json`), which are one of the five seeds |
| 11: register-family ablation | No files |
| 12: SNIPS text with real data added | No files |
| 13: 25% row, five seeds | No files |

## Table 7: the four Skit-S2I audio conditions (seed 42)

| Paper row | Synth-only | File (`domain_tuning/`) |
|---|---:|---|
| Baseline (generic voices, clean) | 49.57 | `skit_s2i_domain_tuning_pre_telephony_v2.json` |
| + channel matching (telephony) | 50.50 | `skit_s2i_domain_tuning_parler_v3.json` |
| + voice cloning | 72.79 | `skit_s2i_domain_tuning_f5_v1_single_ref.json` |
| + larger backbone (base.en) | 76.21 | `skit_s2i_domain_tuning_whisper_base.json` |

About the base.en file: its `config` block (lr 2e-5, 20 epochs) describes the
later re-run of the **real-only** arm. The synth-only (76.21), 25% and 100% rows
were trained with lr 1e-4 for 10 epochs.

The 25%, 100% and real-only values inside these four files, and in
`..._f5_v2_multi_ref.json`, are single-seed runs. Table 13 reports five-seed
values, so they differ.

## Other values cited in the text

| Value | File |
|---|---|
| Interventions that did not help: 70.21, 71.36, 60.86 | `domain_tuning/skit_s2i_domain_tuning_{f5_v2_multi_ref,aug_b1_light_specaug,aug_synth_only}.json` |
| Leave-one-speaker-out: 72.60 and 73.14 | `domain_tuning/skit_s2i_speaker_disjoint_loo.json` |
| Test-set speaker and SNR analysis (seed 42) | `diagnostics/skit_s2i_identity_diagnostic{,_realonly_control}.json` |
| Skit-S2I text-only control: 100.00 | `diagnostics/skit_s2i_text_only.json` |
| JointBERT on initial synthetic SNIPS text: 91.22 | `domain_tuning/snips_domain_tuning.json` (0% row; other ratios are not reported in the paper) |
| SNIPS speech, seed-42 single voice: 66.29 | `domain_tuning/snips_audio_transfer.json` |
| 5-fold cross-validation, SNIPS speech: 99.72 and 88.05 | `cross_validation/snips_5fold_whisper{,_real_close}.json` |
| Few-shot LLM baseline | `zero_shot_llm/` (the files and script use the name `zero_shot`) |

The within-speaker SNR effect of 8.6 points for the synthetic-trained model is
not stored as a summary field. It follows from the per-utterance records in
`diagnostics/skit_s2i_identity_diagnostic.json`, using the median split in
`experiments/diagnostics/skit_s2i_identity_diagnostic.py`. The real-trained
value (7.3) is stored in the control file.

In the acoustic files, `skit_s2i_audio_characterization.json` sampled 100 clips
per side. The `_v3_full`, `_f5_full` and `_f5v2_full` files sampled 200.

The SNIPS synthetic-only error counts (17.3% intent errors, 59% of them with no
predicted intent) and the 608/792 transcript partition have no committed file,
because those outputs contain corpus sentences. The partition sizes also appear
in `diagnostics/skit_s2i_text_only.json`.

## Reading the JSONs

Domain-tuning files share a schema:

```jsonc
{
  "per_ratio": [ { "ratio": 0.0, "test_intent_acc": 0.7279, "n_train": 10528 } ],
  "real_only_baseline": { "test_intent_acc": 0.9129 },
  "config": { "backbone": "tiny.en", "epochs": 10, "lr": 1e-4, "seed": 42 }
}
```

Accuracies in these files are fractions, not percentages. The MultiATIS++
diagnostic files use percentages. Some `config` blocks keep paths and output
names from the machine the runs were made on.

Training logs are not committed.
