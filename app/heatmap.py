import matplotlib.pyplot as plt
import librosa.display
from app.features import compute_spectrogram
import numpy as np

def phoneme_heatmap(y, sr, phoneme_intervals, per_phoneme_scores, out_path, hop_length=256):
    S_db = compute_spectrogram(y, sr=sr, n_fft=1024, hop_length=hop_length)
    plt.figure(figsize=(10, 4))
    ax = plt.gca()
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz', hop_length=hop_length)
    ylim = ax.get_ylim()
    ymin, ymax = ylim
    band_height = (ymax - ymin) * 0.06
    for interval, score in zip(phoneme_intervals, per_phoneme_scores):
        start = interval['start']
        end = interval['end']
        color = plt.cm.RdYlGn(score)
        rect = plt.Rectangle((start, ymax - band_height), end - start, band_height, color=color, alpha=0.8)
        ax.add_patch(rect)
        ax.text((start + end) / 2, ymax - band_height/2, interval.get('ph', ''), ha='center', va='center', fontsize=8)
    plt.colorbar(label='dB')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

