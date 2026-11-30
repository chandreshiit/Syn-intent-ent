# Reproducing the experiments

This page lists the commands behind the paper's experiments. Table numbers follow
the paper. [results/README.md](../results/README.md) says which numbers have
committed result files; not all of them do.

Before starting, install the environments
([README](../README.md#installation)), stage the corpora ([DATA.md](DATA.md)),
and set `PYTHONPATH=src`. All commands run from the repository root.

Re-running an experiment can overwrite a committed result file. Where a script
accepts `--out-dir`, point it somewhere else (the examples use `results/rerun`)
to keep the committed copy. Several scripts default to `phase3/results/`, so
pass `--out-dir` explicitly. GPU training is not bit-for-bit deterministic, so
expect small differences.

## Table 5: contamination

CPU only, a few minutes.

```bash
python experiments/contamination/contamination_check.py
```

Expected exact-match rates: SNIPS 3.80%, Skit-S2I 1.20%, MultiATIS++ 0.40%.

## Table 6: MultiATIS++ per language

Nine languages and two architectures. Use one process per language; training all
nine in one process can run out of GPU memory.

```bash
for lang in en es pt de fr zh ja hi tr; do
  python experiments/multiatis/multiatis_multilingual_baselines.py \
      --languages $lang --models bert lstm --epochs 20 \
      --out-dir results/rerun/multiatis_$lang
done
```

The projection analysis in the appendix:

```bash
python experiments/multiatis/multiatis_projection_diagnostic.py
python experiments/multiatis/multiatis_slot_error_diagnostic.py
```

## Table 7: Skit-S2I interventions

One training script; the synthetic audio changes between rows through
`--synth-audio-dir`, a folder under `data/skit_s2i_synthesis_pipeline/`.

```bash
python experiments/domain_tuning/skit_s2i_domain_tuning.py \
    --synth-audio-dir <audio folder> --ratios 0 --skip-real-only \
    --epochs 10 --lr 1e-4 --seed 42 --out-dir results/rerun
```

| Row | Synth-only (seed 42) | Audio |
|---|---:|---|
| Baseline (generic voices, clean) | 49.57 | Parler-TTS before the telephony post-process |
| + channel matching | 50.50 | Parler-TTS + telephony (`generated_audio_v3_parler.bak`) |
| + voice cloning | 72.79 | F5-TTS cloned voices (`generated_audio`) |
| + base.en | 76.21 | cloned voices, `--backbone base.en` |

The current `synthesize_speech.py` always applies the telephony post-process, so
the repository has no command that regenerates the clean baseline audio.

Channel-matched and cloned audio:

```bash
python pipelines/skit_s2i/synthesize_speech.py \
    --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_v3_parler.bak

python pipelines/voice_cloning/skit_s2i/pick_references.py     # main environment
python pipelines/voice_cloning/skit_s2i/generate_full.py       # F5-TTS environment
```

Five seeds for the channel-matched and cloned rows:

```bash
bash experiments/domain_tuning/run_seed_variance.sh tier1
python experiments/domain_tuning/aggregate_seed_variance.py
```

## Table 8: Skit-S2I control conditions

Three corpora that each change one property of the cloned corpus. The F5-TTS step
needs the voice-cloning environment.

```bash
# 11 voices from outside the target population. Needs LibriTTS-R test-clean and
# speakers.tsv in data/LibriTTS_R/, and the Skit-S2I speaker_info.csv in data/skit-s2i/.
python pipelines/voice_cloning/skit_s2i/make_librittsr_refs.py
python pipelines/voice_cloning/skit_s2i/generate_control_voices.py \
    --manifest data/librittsr_refs/skit_D_librittsr.json \
    --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_control_librittsr

# A single cloned target speaker (run pick_references.py first)
python pipelines/voice_cloning/skit_s2i/generate_control_voices.py \
    --manifest phase3/f5tts_smoke/references/manifest.json --speaker 2 \
    --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_control_single_spk02

# Cloned corpus with noise added to match the channel-matched SNR
# (needs the cloned and channel-matched corpora from Table 7; uses audioop,
# so Python 3.12 or older)
python pipelines/voice_cloning/skit_s2i/make_noise_matched.py

# Train each control over seeds 42-46
bash experiments/domain_tuning/run_control_seeds.sh skit
```

On a 16 GB machine, F5-TTS can exhaust host memory. Pass `--max-new 1500` to
`generate_control_voices.py` and re-run it until `COMPLETE.json` appears in the
output folder.

The paper's p-values are paired t-tests over the five seeds. No separate script
for them is included.

## Table 9: speaker and SNR effects on held-out data

```bash
for s in 42 43 44 45 46; do
  python experiments/diagnostics/skit_s2i_heldout_diagnostic.py --train synth_only --seed $s \
      --out results/diagnostics/skit_s2i_heldout/diag_voice_synth_s$s.json
  python experiments/diagnostics/skit_s2i_heldout_diagnostic.py --train real_only --seed $s \
      --out results/diagnostics/skit_s2i_heldout/diag_realonly_s$s.json
done
python experiments/diagnostics/skit_s2i_identity_vs_channel.py
```

The earlier observational analysis on test-set predictions (seed 42) is run once
for each training source. The suffix keeps the second run from overwriting the
first. These file names match the committed results, so re-running replaces them.

```bash
python experiments/diagnostics/skit_s2i_identity_diagnostic.py
python experiments/diagnostics/skit_s2i_identity_diagnostic.py     --train-source real --out-suffix _realonly_control
```

## Table 10: SNIPS speech, single voice and cloned voices

Single voice is MMS-TTS; the cloned condition is F5-TTS with 51 speakers.

```bash
python pipelines/voice_cloning/snips/pick_references_snips.py   # main environment
python pipelines/voice_cloning/snips/generate_snips_f5.py       # F5-TTS environment

# seed 42
python experiments/domain_tuning/snips_audio_transfer.py --seed 42 \
    --out-name snips_audio_transfer_mms_s42.json
python experiments/domain_tuning/snips_audio_transfer.py --seed 42 \
    --synth-audio-dir data/snips_f5_cloned_audio --skip-real-only \
    --out-name snips_audio_transfer_f5cloned_s42.json

# seeds 43-46
bash experiments/domain_tuning/run_control_seeds.sh snips
```

The reference clips are built from the seed-42 real training split and reused for
all seeds. `--seed` also sets the real train/test split.

## Tables 11 and 12: SNIPS text refinement

The phrasing families come from an initial reading of errors on the SNIPS test
set. The steps below use the 1,412-utterance real training pool for diagnosis and
selection, and take room names and entity lists from training data only. The
utterances added for each family are made by filling the templates in
`register_templates.py` with slot values. Any utterance that exactly or nearly
matches (token Jaccard at least 0.8) one of the 1,765 real utterances, test
utterances included, is dropped.

Main environment:

```bash
python experiments/data_prep/prepare_synth_snips_for_snipsnlu.py     # initial corpus (v1)
python experiments/register_refinement/build_v2_clean.py             # cleaned corpus (v2)
python experiments/register_refinement/build_family_datasets.py      # one set per family
python experiments/register_refinement/build_family_datasets.py \
    --v3 first_person explanatory indirect imperative colloquial     # refined corpus (v3)
python experiments/register_refinement/tag_register.py               # tag the pool (Ollama)
```

Snips NLU environment (set `PY` to its Python interpreter if it is not
`.venv_wsl/bin/python`):

```bash
R=experiments/register_refinement/run_text_batch.sh
bash $R diagnosis                    # v2 errors on the development pool
bash $R ablation                     # one family at a time
bash $R baselines                    # v1, v2 and real-only, ten draws per ratio
bash $R v3 data/snips_register_refinement/v3_clean/dataset.json v3clean
```

Then, in the main environment:

```bash
python experiments/register_refinement/analyze_ablation.py
```

The ablation commands cover the five phrasing sets and the cleaned baseline. The
script that built the duplicates control (copies of existing utterances) is not
included. The per-family error rates on the development pool combine the tags
with the `diagnosis` predictions; no aggregation script is included.

## Table 13: Skit-S2I with real data added

The synth-only values come from `run_seed_variance.sh tier1`. The 100% and
real-only values come from `tier2`:

```bash
bash experiments/domain_tuning/run_seed_variance.sh tier2
python experiments/domain_tuning/aggregate_seed_variance.py
```

The repository does not include a run script or result files for the five-seed
25% row.

## Supporting experiments

```bash
# Few-shot LLM baseline (needs Ollama)
python experiments/zero_shot_llm/zero_shot_baseline.py --out-dir results/rerun

# JointBERT trained on the initial synthetic SNIPS text
python experiments/domain_tuning/snips_domain_tuning.py --epochs 20 --out-dir results/rerun

# 5-fold cross-validation within synthetic and within real SNIPS speech
python experiments/cross_validation/snips_5fold_whisper.py --epochs 20 --out-dir results/rerun
python experiments/cross_validation/snips_5fold_whisper.py --epochs 20 --out-dir results/rerun \
    --audio-source real_close --tag real_close

# Skit-S2I text-only control
python experiments/diagnostics/skit_s2i_text_only_baseline.py --out results/rerun/skit_s2i_text_only.json

# Initial reading of synthetic-only SNIPS errors (Snips NLU environment).
# Create its output folder first. The output quotes corpus sentences, so do not commit it.
mkdir -p phase3/results
python experiments/diagnostics/snips_synthonly_error_analysis.py

# Leave-one-speaker-out, with size-matched control
python experiments/domain_tuning/skit_s2i_speaker_disjoint.py --loo --matched-control \
    --seed 42 --download-root .hf_cache/whisper --out-dir results/rerun

# Augmentation: heavy SpecAugment + speed perturbation, then light SpecAugment
python experiments/ablations/skit_s2i_domain_tuning_aug.py --ratios 0 --skip-real-only \
    --out-suffix _aug_synth_only --out-dir results/rerun
python experiments/ablations/skit_s2i_domain_tuning_aug.py --ratios 0 --skip-real-only \
    --no-speed-perturb --time-mask-num 1 --time-mask-max 10 \
    --freq-mask-num 1 --freq-mask-max 8 \
    --out-suffix _aug_b1_light_specaug --out-dir results/rerun

# Multi-reference voice cloning. Set --output-dir, because the default is the
# single-reference folder.
python pipelines/voice_cloning/skit_s2i/pick_references_v2.py
python pipelines/voice_cloning/skit_s2i/generate_full_v2.py \
    --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_f5_v2
```

## Regenerating synthetic corpora

```bash
# SNIPS: template generation, EN->FR translation, slot projection, TTS
python pipelines/snips/00_generate_source_commands.py
python pipelines/snips/01_translate_to_multilingual.py
python pipelines/snips/02_project_slots_crosslingual.py
python pipelines/snips/03_synthesize_multilingual_speech.py
python pipelines/snips/04_process_multilingual_dataset.py

# Skit-S2I: LLM seed-pattern generation, then TTS + telephony
python pipelines/skit_s2i/generate_monolingual_SISE_data.py
python pipelines/skit_s2i/synthesize_speech.py

# MultiATIS++: generation, translation, BIO projection, TTS
python pipelines/multiatis/00_generate_source_commands.py
# ... 01 through 04, then:
python pipelines/multiatis/fix_bio_tokenization.py
```
