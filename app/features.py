import numpy as np
import python_speech_features as psf
import librosa

def extract_mfcc(y, sr=16000, n_mfcc=13, win_len=0.025, win_step=0.01):
    mfcc = psf.mfcc(signal=y, samplerate=sr, winlen=win_len, winstep=win_step, numcep=n_mfcc, appendEnergy=True)
    delta = psf.delta(mfcc, 2)
    delta2 = psf.delta(delta, 2)
    feat = np.concatenate([mfcc, delta, delta2], axis=1)
    return feat  # shape (T, dim)

def compute_spectrogram(y, sr=16000, n_fft=1024, hop_length=256):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    return S_db

