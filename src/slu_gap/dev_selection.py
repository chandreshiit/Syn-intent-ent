#!/usr/bin/env python3
"""
Whisper intent-classifier training with checkpoint selection on a development split.

Used by the held-out speech diagnosis (experiments/diagnostics/skit_s2i_heldout_diagnostic.py).

  * The evaluation split is never used for checkpoint selection. It is scored only on the
    checkpoints chosen below, after training finishes.
  * Primary checkpoint: the epoch with the minimum dev cross-entropy.
  * Secondary checkpoints (robustness only): maximum dev accuracy (ties go to the lower dev
    loss) and the last epoch.
  * Per-utterance predictions are returned for every reported checkpoint.

Architecture: Whisper encoder + mean pool + linear head (slu_gap.speech), Adam, grad-clip 1.0,
no scheduler.
"""

import copy
import random
import time

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import whisper
from torch.utils.data import DataLoader, Dataset

from slu_gap.speech import WhisperIntentClassifier, collate

def load_mel(path):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if audio.max() > 1.5:
        audio = audio / 32768.0
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    audio_t = whisper.pad_or_trim(torch.from_numpy(audio).float().flatten())
    return whisper.log_mel_spectrogram(audio_t)


class PathLabelDataset(Dataset):
    """items: list of (audio_path, label_idx)."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        path, label = self.items[k]
        return load_mel(path), int(label)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total = correct = 0
    sum_loss = 0.0
    preds = []
    for mels, labels in loader:
        mels, labels = mels.to(device), labels.to(device)
        logits = model(mels)
        sum_loss += loss_fn(logits, labels).item()
        p = logits.argmax(dim=-1)
        correct += (p == labels).sum().item()
        total += labels.size(0)
        preds.extend(p.cpu().tolist())
    return sum_loss / max(total, 1), correct / max(total, 1), preds


def _cpu_state(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def train_select_evaluate(train_items, dev_items, test_items, n_class, device, *,
                          backbone, epochs, lr, batch_size, seed, download_root):
    """Train, select checkpoints on dev, evaluate test once per selected checkpoint.

    Returns a dict with per-epoch train/dev curves, the selections, and test
    accuracy + per-utterance predictions for each selected checkpoint.
    """
    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(PathLabelDataset(train_items), batch_size=batch_size,
                              shuffle=True, num_workers=0, collate_fn=collate, generator=gen)
    dev_loader = DataLoader(PathLabelDataset(dev_items), batch_size=batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(PathLabelDataset(test_items), batch_size=batch_size,
                             shuffle=False, num_workers=0, collate_fn=collate)

    model = WhisperIntentClassifier(backbone, n_class, download_root).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    curves = []
    best_loss = (float("inf"), None, None)          # (dev_loss, epoch, state)
    best_acc = (-1.0, float("inf"), None, None)     # (dev_acc, dev_loss, epoch, state)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = correct = 0
        sum_loss = 0.0
        for mels, labels in train_loader:
            mels, labels = mels.to(device), labels.to(device)
            logits = model(mels)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sum_loss += loss.item() * mels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += mels.size(0)
        dev_loss, dev_acc, _ = evaluate(model, dev_loader, device)
        curves.append({"epoch": epoch, "train_loss": sum_loss / total, "train_acc": correct / total,
                       "dev_loss": dev_loss, "dev_acc": dev_acc, "elapsed_s": time.time() - t0})
        if dev_loss < best_loss[0]:
            best_loss = (dev_loss, epoch, _cpu_state(model))
        if dev_acc > best_acc[0] or (dev_acc == best_acc[0] and dev_loss < best_acc[1]):
            best_acc = (dev_acc, dev_loss, epoch, _cpu_state(model))
        print(f"    epoch {epoch}/{epochs}: train_loss={sum_loss/total:.4f} train_acc={correct/total:.4f} "
              f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f}", flush=True)

    last_state = _cpu_state(model)
    selections = {
        "primary_min_dev_loss": (best_loss[1], best_loss[2]),
        "secondary_max_dev_acc": (best_acc[2], best_acc[3]),
        "secondary_last_epoch": (epochs, last_state),
    }
    evaluated = {}
    out = {}
    for name, (epoch, state) in selections.items():
        if epoch not in evaluated:
            model.load_state_dict(state)
            test_loss, test_acc, preds = evaluate(model, test_loader, device)
            evaluated[epoch] = {"test_loss": test_loss, "test_acc": test_acc, "preds": preds}
        out[name] = {"epoch": epoch, **evaluated[epoch]}
        print(f"  {name}: epoch={epoch} test_acc={evaluated[epoch]['test_acc']:.4f}", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"curves": curves, "selections": out, "train_secs": time.time() - t0}


def stratified_subsample(items, labels, fraction, seed):
    """Stratified-by-label subsample of `items` (parallel `labels`); same rule as
    the original sweeps: n = max(1, round(len * fraction)) per label."""
    if fraction >= 1.0:
        return list(items)
    if fraction <= 0.0:
        return []
    by = {}
    for it, lab in zip(items, labels):
        by.setdefault(lab, []).append(it)
    rng = random.Random(seed)
    out = []
    for lab in sorted(by):
        group = by[lab]
        n = max(1, int(round(len(group) * fraction)))
        out.extend(rng.sample(group, min(n, len(group))))
    rng.shuffle(out)
    return out
