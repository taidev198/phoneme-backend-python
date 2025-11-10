import os
import soundfile as sf
import numpy as np
import librosa
from textgrid import TextGrid

def load_audio(path, sr=16000):
    # Try soundfile first (faster for supported formats like WAV)
    try:
        data, orig_sr = sf.read(path)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if orig_sr != sr:
            data = librosa.resample(data.astype(float), orig_sr, sr)
        return data, sr
    except Exception:
        # Fall back to librosa for formats soundfile doesn't support (WebM, MP3, etc.)
        data = librosa.load(path, sr=sr, mono=True)[0]
        return data, sr

def save_wav(path, y, sr=16000):
    sf.write(path, y, sr)

def read_textgrid(path):
    tg = TextGrid.fromFile(path)
    return tg

def extract_audio_segment(y, sr, start_time, end_time):
    """
    Extract a segment of audio from an audio array.
    
    Args:
        y: Audio array (numpy array)
        sr: Sample rate
        start_time: Start time in seconds
        end_time: End time in seconds
    
    Returns:
        segment: Extracted audio segment
        sr: Sample rate (unchanged)
    """
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    # Ensure indices are within bounds
    start_sample = max(0, min(start_sample, len(y)))
    end_sample = max(start_sample, min(end_sample, len(y)))
    segment = y[start_sample:end_sample]
    return segment, sr

