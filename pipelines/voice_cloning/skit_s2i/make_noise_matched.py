#!/usr/bin/env python3
"""
Noise-matched control: the voice-cloned corpus with its SNR lowered to that of the channel-matched
Parler-TTS corpus, to test whether the Parler corpus's higher noise floor explains its poor transfer.

For every clip audio_XXXXXX.wav:
  * target SNR = SNR of the same-index channel-matched clip (same text, same telephony chain);
  * pink noise (same 1/f generator as the telephony chain) is added to the cloned clip with an RMS
    solved so that its SNR equals the target (2 correction passes);
  * clips already at or below the target SNR are left unchanged;
  * output is int16 + mu-law (G.711) round-trip, like the original chain's last step.

SNR uses the identity-diagnostic definition: 100 ms window RMS, 20*log10(p90 / p10).

Output: data/skit_s2i_synthesis_pipeline/generated_audio_control_noise_matched/
        + noise_manifest.json (per-clip before/target/achieved SNR and noise RMS) + summary.
Uses the standard-library audioop module (removed in Python 3.13).
"""

import argparse
import audioop
import json
import os
from multiprocessing import Pool

import numpy as np
import soundfile as sf

BASE = "data/skit_s2i_synthesis_pipeline"
SRC = f"{BASE}/generated_audio"
REF = f"{BASE}/generated_audio_v3_parler.bak"
OUT = f"{BASE}/generated_audio_control_noise_matched"


def window_rms_percentiles(audio, sr):
    win = int(0.1 * sr)
    n = len(audio)
    if win > 0 and n >= win * 2:
        nw = n // win
        wr = np.sqrt(np.mean(audio[:nw * win].reshape(nw, win) ** 2, axis=1) + 1e-12)
        return float(np.percentile(wr, 90)), float(np.percentile(wr, 10))
    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    return rms, rms


def snr_db(audio, sr):
    speech, noise = window_rms_percentiles(audio, sr)
    return float(20 * np.log10((speech + 1e-9) / (noise + 1e-9)))


def pink_noise(n, rng):
    """Same generator as slu_gap.telephony._pink_noise (unit RMS)."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    shape = np.ones_like(freqs)
    shape[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * shape, n=n).astype(np.float32)
    std = float(np.std(pink))
    return pink / std if std > 1e-9 else pink


def read_float(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def mulaw_roundtrip(audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    decoded = audioop.ulaw2lin(audioop.lin2ulaw(pcm.tobytes(), 2), 2)
    return np.frombuffer(decoded, dtype=np.int16).copy()


def ref_snr(fname):
    ref, ref_sr = read_float(os.path.join(REF, fname))
    return snr_db(ref, ref_sr)


def process(job):
    """job = (fname, target_snr_db, fallback_used). Degenerate references (< 2 windows, e.g. the
    failed 0.13 s Parler clip audio_007431.wav) get the median Parler-v3 SNR as target."""
    fname, target, fallback = job
    idx = int(fname.replace("audio_", "").replace(".wav", ""))
    x, sr = read_float(os.path.join(SRC, fname))
    before = snr_db(x, sr)
    rng = np.random.default_rng(idx)
    noise = pink_noise(len(x), rng)
    sigma = 0.0
    if before > target:
        r2 = 10 ** (target / 10.0)
        s, nf = window_rms_percentiles(x, sr)
        sigma = float(np.sqrt(max(s * s - r2 * nf * nf, 0.0) / (r2 - 1.0)))
        for _ in range(2):  # window-RMS percentiles are not exactly additive; correct twice
            achieved = snr_db(x + sigma * noise, sr)
            sigma *= 10 ** ((achieved - target) / 20.0)
    y = x + sigma * noise
    pcm = mulaw_roundtrip(y)
    sf.write(os.path.join(OUT, fname), pcm, sr, subtype="PCM_16")
    achieved = snr_db(pcm.astype(np.float32) / 32768.0, sr)
    return {"file": fname, "snr_before": before, "snr_target": target, "snr_achieved": achieved,
            "noise_rms": sigma, "target_fallback_to_median": fallback}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Process only the first N files (smoke)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.startswith("audio_") and f.endswith(".wav"))
    missing_ref = [f for f in files if not os.path.exists(os.path.join(REF, f))]
    if missing_ref:
        raise FileNotFoundError(f"{len(missing_ref)} Parler-v3 reference clips missing, e.g. {missing_ref[0]}")
    with Pool(args.workers) as pool:
        targets = pool.map(ref_snr, files, chunksize=100)
        median_target = float(np.median([t for t in targets if t >= 1.0]))
        jobs = [(f, t, False) if t >= 1.0 else (f, median_target, True) for f, t in zip(files, targets)]
        if args.limit:
            jobs = jobs[:args.limit]
        rows = pool.map(process, jobs, chunksize=50)

    def med(k):
        return float(np.median([r[k] for r in rows]))
    summary = {
        "n": len(rows),
        "median_snr_f5_before": med("snr_before"),
        "median_snr_parler_v3_target": med("snr_target"),
        "median_snr_achieved": med("snr_achieved"),
        "median_abs_error_db": float(np.median([abs(r["snr_achieved"] - r["snr_target"]) for r in rows])),
        "n_unchanged_already_below_target": sum(1 for r in rows if r["noise_rms"] == 0.0),
        "median_target_used_for_fallback": median_target,
        "n_target_fallback": sum(1 for r in rows if r["target_fallback_to_median"]),
    }
    with open(os.path.join(OUT, "noise_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "clips": rows}, f, indent=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
