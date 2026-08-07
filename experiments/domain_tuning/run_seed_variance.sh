#!/usr/bin/env bash
# Seed-variance runs for the single-seed SKIT-S2I speech results
# (Tables 7 and 12). Report mean +/- std so the headline speech claims no longer
# rest on one seed.
#
# Design notes:
#   * Resume-safe: skips any (condition, seed) whose output JSON already exists.
#   * ONE FRESH PROCESS PER RUN -- this is deliberate. The single-process LOO
#     leaked CPU RAM and OOM'd after ~5 runs on this 16 GB / 8 GB-GPU laptop;
#     a fresh process per run reclaims all memory between runs.
#   * expandable_segments avoids the CUDA fragmentation OOM seen earlier.
#   Close LM Studio / heavy apps before running (GPU + RAM are tight here).
#
# Usage (run tiers incrementally):
#   bash experiments/domain_tuning/run_seed_variance.sh tier1     # Table 7 synth-only: channel + voice x5   (~9 h)
#   bash experiments/domain_tuning/run_seed_variance.sh tier1b    # + clean full-band baseline x5            (~4 h)
#   bash experiments/domain_tuning/run_seed_variance.sh tier2     # Table 12 full-scale (100% + real-only)x5 (~20 h)
#   bash experiments/domain_tuning/run_seed_variance.sh all       # tier1 + tier1b + tier2
#
# Aggregate any time (main venv):
#   python experiments/domain_tuning/aggregate_seed_variance.py

set -u
source .venv/Scripts/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RES="results/domain_tuning"
DT="experiments/domain_tuning/skit_s2i_domain_tuning.py"
COMMON="--backbone tiny.en --epochs 10 --lr 1e-4"
SEEDS="42 43 44 45 46"

VOICE="generated_audio"                       # f5_v1 voice-cloned  (72.79)
CHANNEL="generated_audio_v3_parler.bak"       # Parler + telephony  (50.50)
CLEAN="generated_audio_v1.bak"                # clean full-band     (49.57?) -- verify first

run() {  # out_name  extra-args...
  local out="$1"; shift
  if [ -f "$RES/$out" ]; then echo "== skip (exists): $out"; return 0; fi
  echo "== RUN: $out  [$*]"
  python "$DT" --out-dir "$RES" --out-name "$out" $COMMON "$@" || echo "!! FAILED: $out (continuing)"
}

tier1() {   # Table 7 synth-only, channel vs voice
  for s in $SEEDS; do
    run "skit_seedvar_channel_s${s}.json" --ratios 0.0 --skip-real-only --synth-audio-dir "$CHANNEL" --seed "$s"
    run "skit_seedvar_voice_s${s}.json"   --ratios 0.0 --skip-real-only --synth-audio-dir "$VOICE"   --seed "$s"
  done
}

tier1b() {  # clean full-band baseline (confirm one seed reproduces ~49.57 before trusting)
  for s in $SEEDS; do
    run "skit_seedvar_clean_s${s}.json" --ratios 0.0 --skip-real-only --synth-audio-dir "$CLEAN" --seed "$s"
  done
}

tier2() {   # Table 12 full-scale: 100% mix (channel & voice) + real-only (from the voice runs)
  for s in $SEEDS; do
    run "skit_seedvar_rs_voice_s${s}.json"   --ratios 1.0 --synth-audio-dir "$VOICE"   --seed "$s"  # 100% mix + real_only
    run "skit_seedvar_rs_channel_s${s}.json" --ratios 1.0 --skip-real-only --synth-audio-dir "$CHANNEL" --seed "$s"  # 100% mix
  done
}

case "${1:-}" in
  tier1)  tier1 ;;
  tier1b) tier1b ;;
  tier2)  tier2 ;;
  all)    tier1; tier1b; tier2 ;;
  *) echo "usage: bash experiments/domain_tuning/run_seed_variance.sh {tier1|tier1b|tier2|all}"; exit 1 ;;
esac
echo "== done: ${1:-}"
