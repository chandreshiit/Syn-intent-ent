#!/usr/bin/env bash
# Snips NLU batches for the rebuilt SNIPS text results.
# Resume-safe: skips any output that already exists. Run in the Snips NLU environment
# (set PY to its interpreter).
#
#   R=experiments/register_refinement/run_text_batch.sh
#   bash $R baselines   # real-only vs v1 / v2-clean mixes, synth-only seeds
#   bash $R diagnosis   # v2-clean synth-only scored on the 1,412 development pool
#   bash $R ablation    # one register set at a time, scored on the development pool
#   bash $R v3 data/snips_register_refinement/v3_clean/dataset.json v3clean   # synth-only + mixes

set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv_wsl/bin/python}
RUN=experiments/register_refinement/snipsnlu_run.py
OUT=results/register_refinement
V1=data/snips_synth_for_snipsnlu/dataset.json
V2C=data/snips_register_refinement/v2_clean/dataset.json
RATIOS="0.05 0.1 0.25 0.5 1.0"
DRAWS="0 1 2 3 4 5 6 7 8 9"

run() {  # out args...
  local out="$1"; shift
  [ -f "$out" ] && return 0
  $PY $RUN "$@" --out "$out" || echo "!! FAILED: $out"
}

mixes() {  # tag dataset
  for r in $RATIOS; do for d in $DRAWS; do
    run "$OUT/sweep/$1_mix_r${r}_d${d}.json" --train mix --synth "$2" --ratio "$r" --draw "$d" --seed $((42 + d))
  done; done
}

case "${1:-}" in
  baselines)
    for s in 42 43 44 45 46; do
      run "$OUT/synth_only/v1_s$s.json" --train synth_only --synth $V1 --seed $s
      run "$OUT/synth_only/v2clean_s$s.json" --train synth_only --synth $V2C --seed $s
    done
    for r in $RATIOS; do for d in $DRAWS; do
      run "$OUT/sweep/realonly_r${r}_d${d}.json" --train real_only --ratio "$r" --draw "$d" --seed $((42 + d))
    done; done
    mixes v2clean $V2C
    mixes v1 $V1
    ;;
  diagnosis)
    for s in 42 43 44 45 46; do
      run "$OUT/diagnosis/v2clean_pool_s$s.json" --train synth_only --synth $V2C --seed $s --eval pool
    done
    ;;
  ablation)
    for dir in data/snips_register_refinement/ablation/*/; do
      name=$(basename "$dir")
      for s in 42 43 44 45 46; do
        run "$OUT/ablation/${name}_s$s.json" --train synth_only --synth "${dir}dataset.json" --seed $s --eval pool
      done
    done
    ;;
  v3)
    DS="$2"; TAG="$3"
    for s in 42 43 44 45 46; do
      run "$OUT/synth_only/${TAG}_s$s.json" --train synth_only --synth "$DS" --seed $s
    done
    mixes "$TAG" "$DS"
    ;;
  *) echo "usage: $0 {baselines|diagnosis|ablation|v3 <dataset> <tag>}"; exit 1 ;;
esac
echo "== done: $1"
