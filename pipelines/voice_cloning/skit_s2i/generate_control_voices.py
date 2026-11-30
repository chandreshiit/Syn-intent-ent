#!/usr/bin/env python3
"""
Generate a Skit-S2I synthetic audio control corpus with F5-TTS from a reference manifest.
Runs in the F5-TTS environment (requirements/f5tts.txt).

Everything except the reference voices matches the voice-cloned corpus (generate_full.py): same
command file and order, same per-utterance seed (seed=idx), same telephony post-process, same
voice-assignment rule (voice = voices[idx % n_voices]; with one voice every utterance uses it).

  single cloned speaker:    --manifest phase3/f5tts_smoke/references/manifest.json --speaker 2
                            --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_control_single_spk02
  out-of-population voices: --manifest data/librittsr_refs/skit_D_librittsr.json
                            --output-dir data/skit_s2i_synthesis_pipeline/generated_audio_control_librittsr

The single speaker is Skit-S2I speaker 2, the speaker with the median per-speaker error of the
real-trained control model. Its reference is read from the manifest that pick_references.py writes.

Manifest: [{"voice_id": <int>, "ref_wav": <path>, "ref_text": <str>}, ...]
With --speaker, the manifest entries are keyed by "speaker_id" instead.

Generation is resume-safe. F5-TTS leaks host memory across calls, so on a 16 GB machine pass
--max-new and re-run until <output-dir>/COMPLETE.json exists.
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

import torchaudio

from slu_gap import paths
from slu_gap.telephony import TELEPHONE_SR, apply_telephony_postprocess


def _sf_load(path, *args, **kwargs):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = wav[None, :] if wav.ndim == 1 else wav.T
    return torch.from_numpy(wav.copy()), sr


torchaudio.load = _sf_load  # torchcodec needs FFmpeg DLLs that are not installed here

REPO = str(paths.REPO_ROOT)
SYNTH_DIR = os.path.join(REPO, "data/skit_s2i_synthesis_pipeline")
DEFAULT_INPUT = os.path.join(SYNTH_DIR, "banking_commands_v2.json")
# The model is reloaded every CHUNK_SIZE utterances (F5-TTS leaks memory across calls).
CHUNK_SIZE = 500


def load_model_fresh():
    from f5_tts.api import F5TTS
    print("Loading F5-TTS ...", flush=True)
    return F5TTS()


def synthesize_one(model, ref_wav, ref_text, gen_text, seed):
    out = model.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=gen_text, seed=seed)
    if isinstance(out, tuple):
        wav, sr = out[0], out[1]
    else:
        wav = out["wav"] if isinstance(out, dict) else out
        sr = getattr(model, "target_sample_rate", 24000)
    return np.asarray(wav, dtype=np.float32).squeeze(), int(sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--speaker", type=int, default=None,
                    help="Use only this speaker_id from a pick_references.py manifest")
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--n-total", type=int, default=11900)
    ap.add_argument("--limit", type=int, default=0, help="Generate only the first N (smoke)")
    ap.add_argument("--max-new", type=int, default=0,
                    help="Generate at most N clips this process, then exit 0 (0 = no cap)")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    voices = json.load(open(args.manifest, encoding="utf-8"))
    if args.speaker is not None:
        voices = [dict(v, voice_id=v["speaker_id"]) for v in voices if v["speaker_id"] == args.speaker]
        if not voices:
            ap.error(f"speaker {args.speaker} is not in {args.manifest}")
    voices = sorted(voices, key=lambda v: v["voice_id"])
    data = json.load(open(args.input, encoding="utf-8"))
    n_total = min(args.n_total, len(data))
    if args.limit:
        n_total = min(n_total, args.limit)
    print(f"voices={len(voices)}  utterances={n_total}  out={args.output_dir}", flush=True)

    meta_path = os.path.join(args.output_dir, "audio_metadata.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else []
    have = {m["id"] for m in meta}
    todo = [i for i in range(n_total) if i not in have
            and not os.path.exists(os.path.join(args.output_dir, f"audio_{i:06d}.wav"))]
    print(f"missing: {len(todo)}", flush=True)
    if args.max_new:
        todo = todo[:args.max_new]

    t0 = time.time()
    model = None
    for start in range(0, len(todo), CHUNK_SIZE):
        chunk = todo[start:start + CHUNK_SIZE]
        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        model = load_model_fresh()
        for idx in tqdm(chunk, desc=f"chunk{start // CHUNK_SIZE + 1}"):
            entry = data[idx]
            voice = voices[idx % len(voices)]
            ref_wav = voice["ref_wav"] if os.path.isabs(voice["ref_wav"]) else os.path.join(REPO, voice["ref_wav"])
            try:
                wav, sr = synthesize_one(model, ref_wav, voice["ref_text"], entry["command"], seed=idx)
                pcm = apply_telephony_postprocess(wav, src_sr=sr, target_sr=TELEPHONE_SR, seed=idx)
                fname = f"audio_{idx:06d}.wav"
                sf.write(os.path.join(args.output_dir, fname), pcm, TELEPHONE_SR, subtype="PCM_16")
                meta.append({"id": idx, "file": fname, "command": entry["command"], "intent": entry["intent"],
                             "voice_id": voice["voice_id"], "sampling_rate": TELEPHONE_SR,
                             "duration": len(pcm) / float(TELEPHONE_SR)})
            except torch.cuda.OutOfMemoryError:
                print(f"\n!! OOM at idx {idx}; reloading model next chunk", flush=True)
                break
            except Exception as e:
                print(f"\n  Error at idx {idx}: {type(e).__name__}: {e}", flush=True)
                continue
        meta.sort(key=lambda m: m["id"])
        json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"  saved {len(meta)} entries; elapsed {time.time() - t0:.0f}s", flush=True)

    missing = [i for i in range(n_total) if not os.path.exists(os.path.join(args.output_dir, f"audio_{i:06d}.wav"))]
    print(f"done: {n_total - len(missing)}/{n_total}; missing {len(missing)}", flush=True)
    if missing:
        return  # exit 0: re-run in a fresh process until nothing is missing
    # Completion marker, written only when every utterance exists.
    json.dump({"manifest": args.manifest, "n_total": n_total, "voices": len(voices),
               "elapsed_s": time.time() - t0},
              open(os.path.join(args.output_dir, "COMPLETE.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
