# app/main.py
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uuid
import os
import tempfile
import shutil
import subprocess
from app.utils import load_audio, save_wav, read_textgrid, extract_audio_segment
from app.aligner import run_mfa_align, parse_textgrid_phonemes, energy_based_segmentation
from app.dtw_compare import mfcc_dtw_distance, dtw_similarity_score
from app.features import extract_mfcc
from app.heatmap import phoneme_heatmap
import numpy as np
from phonemizer import phonemize
import pyttsx3
from PIL import Image
import io
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration, OwlViTProcessor, OwlViTForObjectDetection

app = FastAPI(title="Phoneme Backend")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=False,  # Set to False when using "*" origins
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Add exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Provide better error messages for validation errors."""
    errors = exc.errors()
    error_details = []
    for error in errors:
        error_details.append({
            "loc": error.get("loc", []),
            "msg": error.get("msg", ""),
            "type": error.get("type", "")
        })
    
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation error",
            "detail": error_details,
            "message": "Please ensure you're sending the request as multipart/form-data with the correct field names. For /detect-objects/, use field name 'file'.",
            "content_type": request.headers.get("content-type", "not set"),
            "path": str(request.url.path)
        }
    )

BASE = "/tmp/phoneme_backend"
os.makedirs(BASE, exist_ok=True)

# Load BLIP image captioning model (lazy loading)
_blip_processor = None
_blip_model = None

# Load OWL-ViT object detection model (lazy loading)
_owlvit_processor = None
_owlvit_model = None

def get_blip_model():
    """Lazy load the BLIP image captioning model."""
    global _blip_processor, _blip_model
    if _blip_model is None:
        model_name = "Salesforce/blip-image-captioning-base"
        _blip_processor = BlipProcessor.from_pretrained(model_name)
        _blip_model = BlipForConditionalGeneration.from_pretrained(model_name)
        _blip_model.eval()
        if torch.cuda.is_available():
            _blip_model = _blip_model.to("cuda")
    return _blip_processor, _blip_model

def get_owlvit_model():
    """Lazy load the OWL-ViT object detection model."""
    global _owlvit_processor, _owlvit_model
    if _owlvit_model is None:
        model_name = "google/owlvit-base-patch32"
        _owlvit_processor = OwlViTProcessor.from_pretrained(model_name)
        _owlvit_model = OwlViTForObjectDetection.from_pretrained(model_name)
        _owlvit_model.eval()
        if torch.cuda.is_available():
            _owlvit_model = _owlvit_model.to("cuda")
    return _owlvit_processor, _owlvit_model


@app.post("/upload/")
async def upload_audio(file: UploadFile = File(...)):
    uid = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1] or ".wav"
    out_path = os.path.join(BASE, f"{uid}{ext}")
    contents = await file.read()
    with open(out_path, "wb") as f:
        f.write(contents)
    return {"status": "ok", "path": out_path}


def synthesize_native_audio(sentence: str, out_wav: str, sr=16000):
    """
    Use pyttsx3 to synthesize offline native audio for the given sentence.
    Note: voice quality depends on platform voices.
    """
    engine = pyttsx3.init()
    # Optionally set rate/voice
    rate = engine.getProperty("rate")
    engine.setProperty("rate", int(rate * 0.9))
    # Save to file (pyttsx3 saves via temporary file; we use engine.save_to_file)
    engine.save_to_file(sentence, out_wav)
    engine.runAndWait()
    # pyttsx3 may produce different sampling rate; to be safe we resample with librosa if needed
    # But here we assume the produced WAV is fine for MFA; if not, resample externally.
    return out_wav


def check_mfa_available():
    """Check if MFA is available in PATH."""
    try:
        subprocess.run(["mfa", "--version"], capture_output=True, check=True, timeout=5)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False

def run_mfa_for_sentence(audio_path: str, transcript_text: str, tmpdir: str):
    """
    Create wav and transcript in tmpdir and run MFA align.
    Returns path to produced TextGrid, or None if MFA is not available.
    """
    if not check_mfa_available():
        return None
    
    base = os.path.basename(audio_path)
    name, _ = os.path.splitext(base)
    wav_dest = os.path.join(tmpdir, base)
    # copy audio
    shutil.copy(audio_path, wav_dest)
    # write transcript
    txt_path = os.path.join(tmpdir, f"{name}.txt")
    with open(txt_path, "w", encoding="utf8") as f:
        f.write(transcript_text.strip())
    out_dir = os.path.join(tmpdir, "mfa_out")
    os.makedirs(out_dir, exist_ok=True)
    # call MFA align CLI (must be in PATH)
    # model 'english' assumes MFA model available; you may replace with full path to model
    cmd = ["mfa", "align", tmpdir, tmpdir, "english", out_dir]
    subprocess.check_call(cmd, cwd=tmpdir)
    # find textgrid
    for fn in os.listdir(out_dir):
        if fn.endswith(".TextGrid") or fn.endswith(".textgrid"):
            return os.path.join(out_dir, fn)
    raise FileNotFoundError("MFA did not produce a TextGrid in output directory.")


def parse_textgrid_words(textgrid_path: str):
    """
    Parse word-tier intervals from TextGrid.
    Returns list of {'word': str, 'start': float, 'end': float}
    """
    tg = read_textgrid(textgrid_path)
    # try common tier names
    tier = None
    for name in ("words", "word", "words_tier", "Word"):
        try:
            tier = tg.getFirst(name)
            break
        except Exception:
            continue
    if tier is None:
        # fallback: try IntervalTier with longer intervals (words)
        for t in tg.tiers:
            if hasattr(t, "intervals") and len(t.intervals) > 0:
                # Heuristic: choose tier with fewer intervals (words)
                tier = t
                break
    words = []
    for iv in tier.intervals:
        label = iv.mark.strip()
        if label == "" or label.lower() in ("sil", "sp"):
            continue
        words.append({"word": label, "start": iv.minTime, "end": iv.maxTime})
    return words


@app.post("/analyze_sentence/")
async def analyze_sentence(file: UploadFile = File(...), sentence: str = Form(...)):
    """
    Full pipeline endpoint.
    Inputs:
      - file: user audio (WAV)
      - sentence: reference sentence (string)
    Outputs JSON:
      {
        sentence, ipa, words: [{word, score, color, phonemes: [...] }], heatmap_path (optional)
      }
    """
    # 1) save uploaded user audio
    uid = str(uuid.uuid4())
    user_wav = os.path.join(BASE, f"user_{uid}.wav")
    contents = await file.read()
    with open(user_wav, "wb") as f:
        f.write(contents)

    # 2) synthesize native audio (offline)
    native_wav = os.path.join(BASE, f"native_{uid}.wav")
    try:
        synthesize_native_audio(sentence, native_wav)
    except Exception as e:
        return {"error": "TTS synthesis failed", "detail": str(e)}

    # 3) run MFA align on native and user to produce TextGrids
    # MFA requires CLI 'mfa' installed, otherwise use fallback segmentation
    tmp_native = tempfile.mkdtemp(prefix="mfa_native_")
    tmp_user = tempfile.mkdtemp(prefix="mfa_user_")
    use_mfa = check_mfa_available()
    
    try:
        if use_mfa:
            native_tg = run_mfa_for_sentence(native_wav, sentence, tmp_native)
            user_tg = run_mfa_for_sentence(user_wav, sentence, tmp_user)
            if native_tg is None or user_tg is None:
                use_mfa = False
        else:
            native_tg = None
            user_tg = None
    except subprocess.CalledProcessError as e:
        # MFA failed, fall back to energy-based segmentation
        use_mfa = False
        native_tg = None
        user_tg = None
    except Exception as e:
        # Other errors, fall back to energy-based segmentation
        use_mfa = False
        native_tg = None
        user_tg = None
    
    # Use fallback segmentation if MFA is not available or failed
    if not use_mfa or native_tg is None or user_tg is None:
        native_phs = energy_based_segmentation(native_wav)
        user_phs = energy_based_segmentation(user_wav)
        # Create word intervals from sentence (simple split)
        words_intervals = []
        words = sentence.split()
        total_duration = len(load_audio(native_wav)[0]) / load_audio(native_wav)[1]
        word_duration = total_duration / max(1, len(words))
        for i, word in enumerate(words):
            words_intervals.append({
                "word": word,
                "start": i * word_duration,
                "end": (i + 1) * word_duration
            })
    else:
        native_phs = parse_textgrid_phonemes(native_tg)
        user_phs = parse_textgrid_phonemes(user_tg)
        words_intervals = parse_textgrid_words(native_tg)

    # 4) Run per-phoneme DTW scoring using the previously implemented logic (adapted here)
    # Phoneme intervals are already set above (either from MFA or fallback)

    # Pair phonemes (same logic as score_phonemes)
    pairs = []
    i = j = 0
    while i < len(native_phs) and j < len(user_phs):
        if native_phs[i]['ph'] == user_phs[j]['ph']:
            pairs.append((native_phs[i], user_phs[j]))
            i += 1; j += 1; continue
        found = False
        for k in range(1,4):
            if j + k < len(user_phs) and native_phs[i]['ph'] == user_phs[j+k]['ph']:
                pairs.append((native_phs[i], user_phs[j+k]))
                i += 1; j = j+k+1; found = True; break
        if found: continue
        pairs.append((native_phs[i], user_phs[j]))
        i += 1; j += 1

    # load audio arrays
    user_y, sr = load_audio(user_wav)
    native_y, sr_n = load_audio(native_wav)

    per_phoneme = []
    combined_scores = []
    for n_iv, u_iv in pairs:
        # extract audio segments
        n_seg, _ = extract_audio_segment(native_y, sr, n_iv['start'], n_iv['end'])
        u_seg, _ = extract_audio_segment(user_y, sr, u_iv['start'], u_iv['end'])
        # compute MFCCs
        mfcc_n = extract_mfcc(n_seg, sr, n_mfcc=13) if len(n_seg) > 30 else np.zeros((1,39))
        mfcc_u = extract_mfcc(u_seg, sr, n_mfcc=13) if len(u_seg) > 30 else np.zeros((1,39))
        # dtw distance & acoustic score
        try:
            d = mfcc_dtw_distance(mfcc_n, mfcc_u)
        except Exception:
            d = float('inf')
        acoustic = dtw_similarity_score(d)
        dur_n = max(1e-4, (n_iv['end'] - n_iv['start']))
        dur_u = max(1e-4, (u_iv['end'] - u_iv['start']))
        dur_diff = abs(dur_u - dur_n) / dur_n
        duration_score = max(0.0, 1.0 - min(dur_diff, 1.0))
        alignment_conf = 1.0  # placeholder; replace with MFA confidences if available
        combined = (0.6 * acoustic + 0.2 * duration_score + 0.2 * alignment_conf)
        combined = float(min(max(combined, 0.0), 1.0))
        per_phoneme.append({
            "ph": n_iv['ph'],
            "start_native": float(n_iv['start']),
            "end_native": float(n_iv['end']),
            "start_user": float(u_iv['start']),
            "end_user": float(u_iv['end']),
            "distance": float(d),
            "acoustic_score": float(acoustic),
            "duration_score": float(duration_score),
            "alignment_confidence": float(alignment_conf),
            "combined_score": combined
        })
        combined_scores.append(combined)

    overall = float(np.mean(combined_scores)) if combined_scores else 0.0

    # 5) phonemize sentence -> IPA
    try:
        ipa = phonemize(sentence, language='en-us', backend='espeak', strip=True, with_stress=False, punctuation='none')
    except Exception:
        ipa = ""  # fallback empty

    # 6) aggregate per-word (already set above)
    words_out = []
    for w in words_intervals:
        # collect phoneme combined_scores that fall inside this word interval (native times)
        scores = []
        phs_in_word = []
        for p in per_phoneme:
            # if phoneme native interval inside word interval
            if p["start_native"] >= w["start"] - 1e-6 and p["end_native"] <= w["end"] + 1e-6:
                scores.append(p["combined_score"])
                phs_in_word.append(p)
        if len(scores) == 0:
            avg = 0.0
        else:
            avg = float(np.mean(scores))
        color = "green" if avg >= 0.70 else "red"
        words_out.append({
            "word": w["word"],
            "start": w["start"],
            "end": w["end"],
            "score": avg,
            "color": color,
            "phonemes": phs_in_word
        })

    # 7) generate heatmap (optional)
    heatmap_path = os.path.join(BASE, f"heatmap_{uuid.uuid4().hex}.png")
    try:
        phoneme_heatmap(user_y, sr, [p for (_, p) in pairs], [p['combined_score'] for p in per_phoneme], heatmap_path)
        heatmap_url = heatmap_path
    except Exception:
        heatmap_url = None

    # cleanup temp dirs
    try:
        shutil.rmtree(tmp_native)
    except Exception:
        pass
    try:
        shutil.rmtree(tmp_user)
    except Exception:
        pass

    return {
        "sentence": sentence,
        "ipa": ipa,
        "overall_score": overall,
        "words": words_out,
        "per_phoneme": per_phoneme,
        "heatmap": heatmap_url
    }


@app.post("/detect-objects")
@app.post("/detect-objects/")
async def detect_objects(file: UploadFile = File(...)):
    """
    Image captioning endpoint using Salesforce BLIP model.
    Inputs:
      - file: image file (JPEG, PNG, etc.) - must be sent as multipart/form-data with field name "file"
    Outputs JSON:
      {
        "objects": ["object1", "object2", ...],  # Extracted from caption
        "caption": "A detailed caption describing the image",
        "detections": [{"label": "...", "confidence": 1.0}, ...]
      }
    """
    try:
        # Read image file
        contents = await file.read()
        
        if len(contents) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Empty file",
                    "detail": "The uploaded file is empty",
                    "objects": [],
                    "caption": "Unable to generate caption for the image",
                    "detections": []
                }
            )
        
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Use OWL-ViT for object detection (open-vocabulary detection)
        detections = []
        objects = []
        seen_labels = set()
        
        try:
            processor, model = get_owlvit_model()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Common object queries for detection (COCO classes)
            text_queries = [
                "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
                "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
                "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
                "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
                "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
                "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
                "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
                "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
                "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
            ]
            
            # Process image and text queries
            inputs = processor(text=text_queries, images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Run inference
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Get target image sizes
            target_sizes = torch.tensor([image.size[::-1]]).to(device)
            
            # Post-process to get results
            results = processor.post_process_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=0.1
            )[0]
            
            # Extract detected objects
            num_raw_detections = len(results["scores"]) if "scores" in results else 0
            all_detected_labels = []
            
            if num_raw_detections > 0:
                for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                    score = float(score)
                    label_id = int(label)
                    label_name = text_queries[label_id] if label_id < len(text_queries) else f"object_{label_id}"
                    
                    all_detected_labels.append({"label": label_name, "confidence": score})
                    
                    detections.append({
                        "label": label_name,
                        "confidence": score,
                        "box": {
                            "xmin": float(box[0]),
                            "ymin": float(box[1]),
                            "xmax": float(box[2]),
                            "ymax": float(box[3])
                        }
                    })
                    
                    # Add to objects list (avoid duplicates)
                    if label_name not in seen_labels:
                        objects.append(label_name)
                        seen_labels.add(label_name)
            
            raw_output_info = {
                "model_type": "OWL-ViT",
                "num_detections": num_raw_detections,
                "confidence_threshold": 0.1,
                "num_queries": len(text_queries)
            }
        except Exception as e:
            return {
                "error": "Object detection failed",
                "detail": str(e),
                "objects": [],
                "caption": "",
                "detections": [],
                "debug": {
                    "exception_type": type(e).__name__,
                    "exception_message": str(e)
                }
            }
        
        # Generate caption using BLIP (optional - don't fail if this fails)
        caption = ""
        try:
            blip_processor, blip_model = get_blip_model()
            blip_inputs = blip_processor(image, return_tensors="pt")
            blip_inputs = {k: v.to(device) for k, v in blip_inputs.items()}
            
            with torch.no_grad():
                caption_out = blip_model.generate(**blip_inputs, max_length=50, num_beams=3)
            
            caption = blip_processor.decode(caption_out[0], skip_special_tokens=True)
            
            # Filter out unhelpful captions
            if not caption or caption.lower().strip() in ["", "no objects", "no object", "empty", "the scene contains no objects"]:
                caption = f"Image contains: {', '.join(objects[:5])}" if objects else "A scene with various elements"
        except Exception as e:
            # Caption generation failed, but we still have object detections
            caption = f"Image contains: {', '.join(objects[:5])}" if objects else "A scene with various elements"
        
        # If no objects detected, still return a meaningful response
        if not objects and not detections:
            caption = caption if caption else "No specific objects detected in the image"
            # Return debug info to help diagnose
            return {
                "objects": objects,
                "caption": caption,
                "detections": detections,
                "debug": {
                    "num_detections_before_filter": num_raw_detections,
                    "threshold_used": 0.01,
                    "all_detected_labels": all_detected_labels if 'all_detected_labels' in locals() else [],
                    "raw_output_info": raw_output_info if 'raw_output_info' in locals() else {},
                    "model_loaded": True,
                    "image_size": image.size if 'image' in locals() else None,
                    "message": "No objects detected. Check debug info for details."
                }
            }
        
        return {
            "objects": objects,
            "caption": caption,
            "detections": detections
        }
    except Exception as e:
        return {
            "error": "Image processing failed",
            "detail": str(e),
            "objects": [],
            "caption": "Unable to process the image",
            "detections": []
        }
