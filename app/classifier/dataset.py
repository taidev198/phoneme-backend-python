import torch
from torch.utils.data import Dataset
import numpy as np
from app.features import extract_mfcc
import librosa

class PhonemeFrameDataset(Dataset):
    def __init__(self, rows, sr=16000, n_mfcc=13, win_len=0.025, win_step=0.01, label_map=None, window_frames=40):
        self.rows = rows
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.win_len = win_len
        self.win_step = win_step
        self.label_map = label_map or {}
        self.window_frames = window_frames

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        y, sr = librosa.load(row['wav_path'], sr=self.sr)
        feats = extract_mfcc(y, sr=self.sr, n_mfcc=self.n_mfcc, win_len=self.win_len, win_step=self.win_step)
        # Build frame-level labels
        labels = np.full(feats.shape[0], -1, dtype=int)
        for ph in row.get('phoneme_intervals', []):
            lab = self.label_map.get(ph['ph'])
            if lab is None:
                continue
            start_idx = int(np.floor(ph['start'] / self.win_step))
            end_idx = int(np.ceil(ph['end'] / self.win_step))
            start_idx = max(0, start_idx)
            end_idx = min(len(labels), end_idx)
            labels[start_idx:end_idx] = lab
        # Find first valid window with enough frames
        valid_idx = np.where(labels >= 0)[0]
        if len(valid_idx) == 0:
            # fallback: pick center window
            start = 0
        else:
            start = max(0, valid_idx[0] - self.window_frames // 2)
        end = start + self.window_frames
        X = feats[start:end]
        # pad if needed
        if X.shape[0] < self.window_frames:
            pad = np.zeros((self.window_frames - X.shape[0], X.shape[1]))
            X = np.vstack([X, pad])
        # create a single label: majority label in window
        lab_win = labels[start:end]
        lab_win = lab_win[lab_win >= 0]
        label = int(lab_win[0]) if len(lab_win) > 0 else 0
        X = torch.from_numpy(X.T).unsqueeze(0).float()  # (1, dim, time)
        return X, torch.tensor(label).long()

