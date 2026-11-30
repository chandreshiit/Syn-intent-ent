#!/usr/bin/env bash
# Five-seed runs for the Skit-S2I speech controls and the SNIPS voice-cloning comparison.
# The training scripts are the ones used for the other speech results; only the audio and the seed
# change. One fresh process per run; --resume makes re-running safe.
#
#   bash experiments/domain_tuning/run_control_seeds.sh skit    # 3 control corpora x seeds 42-46
#   bash experiments/domain_tuning/run_control_seeds.sh snips   # single vs cloned voice, seeds 43-46
#
# The cloned and channel-matched Skit-S2I rows come from run_seed_variance.sh.
# SNIPS seed 42 comes from running snips_audio_transfer.py with its default seed.

set -u
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

skit() {
  for s in 42 43 44 45 46; do
    for arm in librittsr single_spk02 noise_matched; do
      python experiments/domain_tuning/skit_s2i_domain_tuning.py --ratios 0.0 --skip-real-only \
        --synth-audio-dir "generated_audio_control_$arm" --seed "$s" \
        --out-dir results/domain_tuning --out-name "skit_control_${arm}_s${s}.json" --resume \
        || echo "!! FAILED: $arm seed $s (continuing)"
    done
  done
}

snips() {
  for s in 43 44 45 46; do
    python experiments/domain_tuning/snips_audio_transfer.py --seed "$s" \
      --out-name "snips_audio_transfer_mms_s${s}.json" --resume || echo "!! FAILED: mms seed $s"
    python experiments/domain_tuning/snips_audio_transfer.py --seed "$s" \
      --synth-audio-dir data/snips_f5_cloned_audio --skip-real-only \
      --out-name "snips_audio_transfer_f5cloned_s${s}.json" --resume || echo "!! FAILED: f5 seed $s"
  done
}

case "${1:-}" in
  skit)  skit ;;
  snips) snips ;;
  *) echo "usage: bash experiments/domain_tuning/run_control_seeds.sh {skit|snips}"; exit 1 ;;
esac
echo "== done: $1"
