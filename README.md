# Phoneme Backend (Python)

A runnable FastAPI backend for phoneme analysis:
- MFCC extraction
- DTW-based similarity scoring
- Heatmap generation (spectrogram + phoneme bars)
- MFA forced alignment (optional) with fallback segmentation

## Setup

1. Create virtual env:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. (Optional) Install Montreal Forced Aligner (MFA) per docs:
   https://montreal-forced-aligner.readthedocs.io/

3. Run the server:
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
   ```
   
   Note: The server is configured to run on port 8001 by default. CORS middleware has been added to allow cross-origin requests from the frontend.

## Endpoints

- `POST /upload/` — form file upload (wav). Returns path.
- `POST /score_dtw/` — form: user_path, native_path. Returns DTW distance + score.
- `POST /heatmap/` — form: audio_path, textgrid_path (optional). Returns heatmap path.
- `POST /align/` — form: audio_path, transcript_text (optional). Runs MFA if installed; else fallback segmentation.

## Notes

- Use short audio clips (~1–10s) for synchronous processing.
- MFA is recommended for accurate phoneme alignment. Fallback segmentation is simple energy thresholding.

