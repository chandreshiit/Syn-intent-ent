#!/usr/bin/env python3
"""
Reference voices for the out-of-population control: 11 voices from LibriTTS-R test-clean (CC BY 4.0).

Selection rule (fixed in advance, independent of any model outcome):
  * gender from the corpus speakers.tsv, subset test-clean;
  * eligible speakers have at least one clip of 5 to 9 s;
  * the first 8 female and 3 male eligible speakers by sorted speaker id (matching Skit-S2I's 8F+3M);
  * per speaker, the clip closest to 6.1 s (the Skit-S2I reference length), with its corpus
    transcript (*.normalized.txt) as ref_text, the same construction as the cloned references;
  * voice ids are assigned so the gender at each id matches the Skit-S2I speaker with that id, which
    keeps the idx % 11 voice assignment gender-matched to the voice-cloned corpus.

Inputs:  <data>/LibriTTS_R/{speakers.tsv,test-clean/}, <data>/skit-s2i/speaker_info.csv
Outputs: <data>/librittsr_refs/ (reference wavs + skit_D_librittsr.json)
"""

import csv
import json
import os
import shutil

import soundfile as sf

from slu_gap import paths

SRC = str(paths.DATA_ROOT / "LibriTTS_R")
OUT_DIR = str(paths.DATA_ROOT / "librittsr_refs")
OUT_MANIFEST = os.path.join(OUT_DIR, "skit_D_librittsr.json")
SKIT_SPEAKERS = str(paths.DATA_ROOT / "skit-s2i" / "speaker_info.csv")
TARGET_SEC = 6.1
MIN_SEC, MAX_SEC = 5.0, 9.0


def best_clip(spk_dir):
    """Clip in [MIN_SEC, MAX_SEC] closest to TARGET_SEC, or None."""
    best = None
    for chapter in sorted(os.listdir(spk_dir)):
        for fn in sorted(os.listdir(os.path.join(spk_dir, chapter))):
            if not fn.endswith(".wav"):
                continue
            path = os.path.join(spk_dir, chapter, fn)
            info = sf.info(path)
            dur = info.frames / info.samplerate
            if not (MIN_SEC <= dur <= MAX_SEC):
                continue
            if best is None or abs(dur - TARGET_SEC) < abs(best[1] - TARGET_SEC):
                best = (path, dur)
    return best


def main():
    genders = {}
    with open(os.path.join(SRC, "speakers.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[2].strip().startswith("test-clean"):
                genders[parts[0].strip()] = parts[1].strip()
    available = sorted((s for s in os.listdir(os.path.join(SRC, "test-clean")) if s in genders), key=int)
    clips = {s: best_clip(os.path.join(SRC, "test-clean", s)) for s in available}
    eligible = [s for s in available if clips[s] is not None]
    skipped = [s for s in available if clips[s] is None]
    females = [s for s in eligible if genders[s] == "F"][:8]
    males = [s for s in eligible if genders[s] == "M"][:3]
    print(f"test-clean speakers: {len(available)} (eligible {len(eligible)}, skipped for no 5-9 s clip: {skipped})")
    print(f"chosen F={females}  M={males}")

    skit_gender = {int(r["speaker_id"]): r["gender"][0].upper()
                   for r in csv.DictReader(open(SKIT_SPEAKERS, encoding="utf-8"))}
    pools = {"F": list(females), "M": list(males)}
    assignment = {}
    for voice_id in sorted(skit_gender):
        g = skit_gender[voice_id]
        assignment[voice_id] = pools[g].pop(0)
    print("voice_id -> LibriTTS-R speaker:", assignment)

    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = []
    for voice_id, speaker in assignment.items():
        path, dur = clips[speaker]
        txt = path.replace(".wav", ".normalized.txt")
        ref_text = open(txt, encoding="utf-8").read().strip()
        dst = os.path.join(OUT_DIR, f"voice_{voice_id:02d}_spk{speaker}.wav")
        shutil.copyfile(path, dst)
        manifest.append({"voice_id": voice_id, "ref_wav": dst.replace("\\", "/"), "ref_text": ref_text,
                         "librittsr_speaker": speaker, "gender": genders[speaker], "duration_sec": round(dur, 2)})
        print(f"  voice {voice_id:>2} ({genders[speaker]}) spk {speaker}: {dur:.2f}s  '{ref_text[:60]}'")
    json.dump(manifest, open(OUT_MANIFEST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", OUT_MANIFEST)


if __name__ == "__main__":
    main()
