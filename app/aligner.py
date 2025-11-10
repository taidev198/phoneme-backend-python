import os
import subprocess
import uuid
from typing import List
from app.utils import read_textgrid, load_audio
import numpy as np
import librosa

def run_mfa_align(audio_dir, transcript_dir, output_dir, acoustic_model="english"):
    """
    Requires MFA installed (mfa CLI).
    audio_dir: folder with .wav
    transcript_dir: folder with .txt (same base names)
    output_dir: folder to write TextGrids
    acoustic_model: 'english' or path to model
    """
    cmd = ["mfa", "align", audio_dir, transcript_dir, acoustic_model, output_dir]
    subprocess.check_call(cmd)

def parse_textgrid_phonemes(textgrid_path):
    tg = read_textgrid(textgrid_path)
    # Try common tier names
    tier = None
    for name in ("phones", "phone", "phoneme", "phonemes"):
        try:
            tier = tg.getFirst(name)
            break
        except Exception:
            continue
    if tier is None:
        # fallback to first IntervalTier
        for t in tg.tiers:
            if hasattr(t, "intervals") and len(t.intervals) > 0:
                tier = t
                break
    intervals = []
    for iv in tier.intervals:
        label = iv.mark.strip()
        if label == "" or label.lower() in ("sil", "sp"):
            continue
        intervals.append({"ph": label, "start": iv.minTime, "end": iv.maxTime})
    return intervals

def energy_based_segmentation(audio_path, sr=16000, frame_length=0.025, frame_step=0.01, energy_thresh=0.01, min_dur=0.03):
    """
    Simple fallback: split audio into voiced segments by short-time energy,
    and return pseudo-phoneme intervals (coarse).
    """
    y, _ = load_audio(audio_path, sr=sr)
    hop = int(frame_step * sr)
    win = int(frame_length * sr)
    # pad
    if len(y) < win:
        y = np.pad(y, (0, max(0, win - len(y))))
    frames = librosa.util.frame(y, frame_length=win, hop_length=hop).T
    energies = np.sum(frames**2, axis=1) / win
    voiced = energies > energy_thresh
    intervals = []
    start = None
    for i, v in enumerate(voiced):
        t = i * frame_step
        if v and start is None:
            start = t
        if (not v or i == len(voiced)-1) and start is not None:
            end = (i+1) * frame_step
            if end - start >= min_dur:
                intervals.append({"ph": "??", "start": start, "end": end})
            start = None
    # If none, return a single interval covering whole audio
    if len(intervals) == 0:
        intervals = [{"ph": "??", "start": 0.0, "end": len(y)/sr}]
    return intervals

