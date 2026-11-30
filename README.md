# Beyond Naturalness: Diagnosing the Synthetic-to-Real Gap in Spoken Language Understanding

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Code and results for our study of where synthetic training data for spoken
language understanding falls short, and which targeted changes reduce the gap.

Synthetic data is often described as broadly less "natural" than real data. On
the benchmarks we study, a large part of the gap is associated with one missing
form of variation in each modality:

- **Speech: speaker match.** On Skit-S2I, cloning the voices of the target
  speakers raises synthetic-only intent accuracy from **50.89%** to **72.10%**
  over five seeds, compared with channel-matched Parler-TTS audio. The same
  engine with voices from outside the target population reaches 43.63%. On
  SNIPS, voice cloning raises accuracy from **61.53%** to **76.20%**.
- **Text: variety of phrasing.** On SNIPS, adding new phrasing raises
  synthetic-only intent accuracy from **82.83%** to **87.25%** over five seeds,
  closing about a third of the gap to real-data training.

On MultiATIS++, where no refinement was applied, the slot-F1 degradation is
associated with cross-lingual slot projection.

The final classifiers add no labels for fitting the model. The workflow does use
some real data: reference speech with its transcripts for voice cloning, a
labelled development split for diagnosis and family selection, and real-trained
control models. These are major contributors on these benchmarks, not a complete
explanation of the gap. The SNIPS phrasing families were first identified from
errors on the SNIPS test set, so the text improvement is not an independent
validation.

## Contents

|                                        |                                                      |
| -------------------------------------- | ---------------------------------------------------- |
| [docs/RESULTS.md](docs/RESULTS.md)     | main results and where each one comes from           |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | commands for each experiment                         |
| [docs/DATA.md](docs/DATA.md)           | obtaining the corpora, and their licences            |
| [results/README.md](results/README.md) | which tables have committed result files             |

## The method

A four-step loop, applied to speech and to text:

1. **Diagnose**: examine the errors of the synthetic-only model on real data,
   grouped by input property.
2. **Isolate**: change one property of the synthetic data while keeping the
   others fixed. An observational analysis with a real-trained control serves as
   a descriptive check.
3. **Refine**: regenerate the data to supply the missing variation.
4. **Re-evaluate**: retrain and measure the change.

![diagnostic-loop](Images/diagnostic-loop.png)

## Architecture Diagram

![pipeline](Images/Pipeline.png)

## Benchmarks

| Dataset            | Domain     | Languages   | Modality      | Task           |
| ------------------ | ---------- | ----------- | ------------- | -------------- |
| SNIPS Smart Lights | smart home | en, fr      | text + speech | intent + slots |
| Skit-S2I           | banking    | en (IN)     | speech        | intent         |
| MultiATIS++        | air travel | 9 languages | text          | intent + slots |

The corpora and the generated audio are not distributed with this repository. See
[docs/DATA.md](docs/DATA.md). **MultiATIS++ requires an LDC licence and cannot be
redistributed**, and Skit-S2I is CC BY-NC 4.0.

## Layout

```
src/slu_gap/          importable library
  models/             JointBERT + Bi-LSTM (intent + slot)
  speech.py           Whisper intent classifier
  dev_selection.py    Whisper training with development-split checkpoint selection
  telephony.py        telephony channel simulation
  datasets.py         corpus loaders
  paths.py            filesystem locations, environment-overridable

pipelines/            synthetic data generation
  snips/  skit_s2i/  multiatis/
  voice_cloning/      F5-TTS speaker cloning and the speech control corpora

experiments/          one directory per class of experiment
  contamination/  zero_shot_llm/  cross_validation/  domain_tuning/
  diagnostics/    register_refinement/  ablations/   multiatis/  data_prep/

results/              committed result files (see results/README.md)
docs/                 reproduction, data, and results documentation
```

## Installation

Three environments are required because their dependencies conflict.

**Main**: text pipelines, NLU baselines, Whisper experiments:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install CUDA torch first, otherwise pip resolves the CPU wheel.
pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements/base.txt

# Make the library importable. Run all commands from the repository root.
export PYTHONPATH=src              # PowerShell: $env:PYTHONPATH = "src"
```

**Voice cloning** (F5-TTS):

```bash
python -m venv .venv_f5tts
source .venv_f5tts/bin/activate
pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements/f5tts.txt
export PYTHONPATH=src
```

**Snips NLU**, the library of the original SNIPS benchmark. `snips-nlu` 0.20.2 is
its final release and requires Python 3.8 with numpy<1.20. On Windows, run it
under WSL:

```bash
python3.8 -m venv .venv_wsl
source .venv_wsl/bin/activate
pip install -r requirements/snipsnlu.txt
python -m snips_nlu download en
```

Scripts state which environment they need in their module docstring.

Text generation and translation use a local [Ollama](https://ollama.com) server
(`ollama pull llama3.2` and `ollama pull llama3.3`).

## Quick start

A CPU-only check that takes a few minutes, once the corpora are staged:

```bash
python experiments/contamination/contamination_check.py
```

Expected exact-match rates: SNIPS 3.80%, Skit-S2I 1.20%, MultiATIS++ 0.40%.
