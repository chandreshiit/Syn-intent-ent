# Results

Main results as reported in the paper, with the paper's table numbers.
[results/README.md](../results/README.md) shows which of them have committed
result files, and [REPRODUCE.md](REPRODUCE.md) lists the commands.

Accuracies and F1 scores are percentages.

## Headline

| Finding | Evidence |
|---|---|
| Text alone does not explain the Skit-S2I speech gap | A text model trained on synthetic commands scores 100.00 on the real transcripts, including 608 whose wording does not appear in the synthetic training data |
| Speech: speaker match matters more than the engine or the noise level | Synth-only, five seeds: cloned target speakers 72.10, channel-matched Parler-TTS 50.89, same engine as the cloned corpus with voices from outside the target population 43.63 |
| SNIPS speech: voice cloning | Synth-only 61.53 to 76.20 over five seeds |
| SNIPS text: new phrasing | Synth-only 82.83 to 87.25 over five seeds, closing 31.8% of the gap to real-only training. The phrasing families come from errors on the same test set, so this is not an independent validation |
| MultiATIS++: slot projection | Slot F1 tracks the share of slots that cross-lingual projection relocates (r = 0.84, p = 0.009, eight translated languages) |

## Table 5: contamination

On a random sample of 500 utterances from each initial synthetic corpus.

| Dataset | Exact match | 4-gram Jaccard | 5-gram Jaccard | ROUGE-L | BLEU-4 |
|---|---:|---:|---:|---:|---:|
| SNIPS | 3.80% | 0.062 | 0.038 | 0.800 | 48.4 |
| Skit-S2I | 1.20% | 0.067 | 0.044 | 0.601 | 26.0 |
| MultiATIS++ | 0.40% | 0.018 | 0.008 | 0.593 | 28.2 |

## Table 6: MultiATIS++ per language (synthetic training data)

| Lang | n train | mBERT intent | mBERT slot F1 | BiLSTM intent | BiLSTM slot F1 |
|---|---:|---:|---:|---:|---:|
| en | 4,488 | 100.00 | 90.53 | 100.00 | 98.55 |
| es | 4,488 | 99.55 | 82.21 | 98.99 | 83.48 |
| pt | 4,488 | 99.44 | 84.42 | 98.54 | 86.31 |
| de | 4,488 | 98.65 | 86.20 | 96.30 | 85.84 |
| fr | 4,488 | 99.33 | 81.60 | 98.43 | 84.70 |
| zh | 4,488 | 97.87 | 80.33 | 96.75 | 75.35 |
| ja | 4,488 | 95.74 | 62.21 | 94.17 | 49.47 |
| hi | 1,440 | 94.13 | 69.13 | 87.81 | 64.93 |
| tr | 578 | 88.81 | 57.35 | 72.73 | 44.90 |

Over the seven resource-rich languages, mean mBERT intent accuracy is 98.65 and
mean slot F1 is 81.07.

## Table 7: Skit-S2I interventions (seed 42)

| Intervention | Backbone | Synth-only | Cumulative gain |
|---|---|---:|---:|
| Baseline (generic voices, clean) | tiny.en | 49.57 | |
| + channel matching (telephony) | tiny.en | 50.50 | +0.93 |
| + voice cloning (F5-TTS, target speakers) | tiny.en | 72.79 | +23.22 |
| + larger backbone | base.en | 76.21 | +26.64 |

Over five seeds the channel-matched and cloned rows are 50.89 ± 3.48 and
72.10 ± 0.75. The other two rows were run with one seed.

## Table 8: Skit-S2I control conditions (synth-only, five seeds)

| Condition | Engine | Voices | Intent accuracy |
|---|---|---|---:|
| Cloned target speakers | F5-TTS | 11 cloned | 72.10 ± 0.75 |
| + noise at channel-matched SNR | F5-TTS | 11 cloned | 70.11 ± 0.83 |
| Single cloned target speaker | F5-TTS | 1 cloned | 65.36 ± 2.29 |
| Channel-matched | Parler-TTS | text-prompted | 50.89 ± 3.48 |
| Out-of-population voices | F5-TTS | 11 LibriTTS-R | 43.63 ± 1.10 |

Paired t-tests over seeds: out-of-population against channel-matched p = 0.021;
noise against cloned p = 0.022; single against out-of-population p < 0.001;
cloned against single p = 0.003.

## Table 9: synthetic-specific effects on 1,045 held-out utterances

Each effect is an interquartile accuracy contrast for the synthetic-trained model
minus the same contrast for the real-trained model, over five seeds, with 95%
bootstrap intervals. Both intervals include zero, so this analysis is
descriptive.

| Factor | Effect (points) | 95% CI |
|---|---:|---|
| Speaker identity (between speakers) | +7.05 | −1.9 to 14.8 |
| SNR (within speaker) | +5.51 | −6.6 to 17.9 |

## Table 10: SNIPS speech, single voice and cloned voices (five seeds)

| Condition | Single voice | Cloned (51 voices) | Difference |
|---|---:|---:|---|
| Synth-only | 61.53 ± 3.35 | 76.20 ± 1.81 | +14.67 (p = 0.0025) |
| + 25% real | 78.07 ± 0.51 | 81.53 ± 2.45 | +3.46 (p = 0.036) |
| + 100% real | 88.22 ± 1.29 | 89.18 ± 1.38 | +0.96 (p = 0.0074) |
| Real only | 87.65 ± 0.62 | 87.65 ± 0.62 | |

## Table 11: register-family ablation on the development pool (five seeds)

| Added to cleaned v2 | Utterances | Intent accuracy | Gain | 95% CI |
|---|---:|---:|---:|---|
| Baseline | 0 | 83.80 ± 0.54 | | |
| First-person state | 59 | 85.50 ± 0.26 | +1.70 | 1.05 to 2.41 |
| Indirect / politeness | 58 | 85.10 ± 0.20 | +1.30 | 0.71 to 1.93 |
| Explanatory / causal | 58 | 85.08 ± 0.73 | +1.29 | 0.61 to 2.01 |
| Imperative (same register) | 58 | 84.96 ± 0.36 | +1.16 | 0.51 to 1.83 |
| Colloquial verbs | 58 | 84.45 ± 0.39 | +0.65 | 0.14 to 1.19 |
| Duplicates (volume control) | 58 | 83.84 ± 0.29 | +0.04 | −0.25 to 0.34 |

All five phrasing sets meet the selection rule (interval entirely above zero).
v3 adds 249 utterances drawn from those five sets.

## Table 12: SNIPS text with real data added (Snips NLU)

0% is the mean of five seeds. The other ratios are means over ten draws of the
real slice. v1 is the initial corpus, v2 the cleaned corpus, v3 the corpus with
added phrasing.

| Real ratio | Intent: real only | v1 | v2 | v3 | Slot F1: real only | v1 | v2 | v3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | | 82.04 | 82.83 | 87.25 | | 78.18 | 83.99 | 89.28 |
| 5% | 82.10 | 86.60 | 86.97 | 90.14 | 72.08 | 86.85 | 90.01 | 91.83 |
| 10% | 88.75 | 89.72 | 89.46 | 90.82 | 85.63 | 90.10 | 91.96 | 93.05 |
| 25% | 92.92 | 92.92 | 92.89 | 93.43 | 93.02 | 93.69 | 94.40 | 94.88 |
| 50% | 95.01 | 94.56 | 94.67 | 95.16 | 95.30 | 95.31 | 95.76 | 95.98 |
| 100% | 96.71 | 96.71 | 96.66 | 96.57 | 96.10 | 96.17 | 96.84 | 96.97 |

The advantage of adding synthetic data shrinks as real data is added and is gone
at 100%.

## Table 13: Skit-S2I with real data added (five seeds)

| Real data | Channel-matched | Voice-cloned |
|---|---:|---:|
| 0% | 50.89 ± 3.48 | 72.10 ± 0.75 |
| 25% | 74.97 ± 4.40 | 78.64 ± 2.37 |
| 100% | 90.03 ± 0.69 | 90.80 ± 0.60 |
| Real only | 89.47 ± 0.77 | 89.47 ± 0.77 |

With 25% of the real data, both stay well below real-only training on all of it,
so no annotation saving is claimed for speech.

## Few-shot LLM baseline (Llama 3.2)

| Dataset | Intent accuracy | Slot F1 |
|---|---:|---:|
| SNIPS | 90.37 | 91.5 |
| Skit-S2I (gold transcripts) | 93.29 | intent only |
| MultiATIS++ | 47.85 | 40.3 |

## Interventions that did not help

Skit-S2I rows are single-seed, synth-only, seed 42.

| Intervention | Change |
|---|---:|
| Telephony channel matching | +0.93 |
| Heavy SpecAugment + speed perturbation | −11.93 |
| Light SpecAugment only | −1.43 |
| Voice cloning with 8 references per speaker instead of 1 | −2.58 |
| SNIPS text: copies of existing utterances (development pool, five seeds) | +0.04 |
