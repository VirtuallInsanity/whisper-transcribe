import os
import json
import time
import threading
import re
from datetime import datetime
from queue import Queue, Empty
from typing import Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import numpy as np
import webrtcvad
from faster_whisper import WhisperModel
from flask import Flask, jsonify, Response, request, send_from_directory

# -----------------------------
# Configuration
# -----------------------------
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))  # webrtcvad supported: 8000, 16000, 32000, 48000
FRAME_MS = int(os.getenv("FRAME_MS", "20"))           # 10, 20, or 30 ms
VAD_AGGRESSIVENESS = int(os.getenv("VAD_AGGRESSIVENESS", "2"))  # 0-3
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "400"))          # minimum speech to consider a valid segment
SILENCE_MS = int(os.getenv("SILENCE_MS", "700"))                # trailing silence to end a segment
PHRASE_TIME_LIMIT = float(os.getenv("PHRASE_TIME_LIMIT", "7"))  # chunk size from audio callback (s)
OVERLAP_MS = int(os.getenv("OVERLAP_MS", "300"))  # prepend previous tail to reduce cut-offs
DUMP_WAV = os.getenv("DUMP_WAV", "0") in ("1", "true", "True")  # debug: save segments to wav
# Partial (interim) decoding
PARTIAL_EVERY_SEC = float(os.getenv("PARTIAL_EVERY_SEC", "2.5"))   # how often to emit partial while speaking
PARTIAL_MIN_MS = int(os.getenv("PARTIAL_MIN_MS", "800"))          # require at least this much speech audio for partial


# faster-whisper config
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")  # small / medium / medium.en / distil-large-v2 / large-v3
WHISPER_LANG = os.getenv("WHISPER_LANG", "en").strip()    # "en", "ru", "ja" or "" for auto
WHISPER_BEAM = int(os.getenv("WHISPER_BEAM", "5"))
WHISPER_BEST_OF = int(os.getenv("WHISPER_BEST_OF", "5"))
WHISPER_TEMP = float(os.getenv("WHISPER_TEMP", "0.0"))
WHISPER_INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "").strip()
WHISPER_COND_PREV = os.getenv("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "0") in ("1", "true", "True")
MAX_LINE_CHARS = int(os.getenv("MAX_LINE_CHARS", "180"))
MAX_REPEAT_TOKEN = int(os.getenv("MAX_REPEAT_TOKEN", "12"))

# Device selection / capture mode
USE_LOOPBACK = os.getenv("USE_LOOPBACK", "1") in ("1", "true", "True")  # capture "what you hear" by default
MIC_DEVICE_NAME = os.getenv("MIC_DEVICE_NAME", "B1").strip()              # optional substring for device selection

# -----------------------------
# Globals
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
transcription = []  # list of finalized lines
data_queue: "Queue[bytes]" = Queue()
partial_text = ""                # latest interim text
partial_lock = threading.Lock()  # protect partial_text
translation_lines = []          # finalized translations
translation_partial = ""        # latest interim translation
translation_lock = threading.Lock()

# -----------------------------
# NLLB translation (Transformers)
# -----------------------------
NLLB_MODEL_ID = os.getenv("NLLB_MODEL_ID", "facebook/nllb-200-distilled-600M")
NLLB_DEVICE = os.getenv("NLLB_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
NLLB_MAX_NEW_TOKENS = int(os.getenv("NLLB_MAX_NEW_TOKENS", "128"))
NLLB_NUM_BEAMS = int(os.getenv("NLLB_NUM_BEAMS", "4"))

print(f"[INFO] Loading NLLB model: {NLLB_MODEL_ID} on {NLLB_DEVICE}")
nllb_tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_ID, use_fast=True)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID)
nllb_model.to(NLLB_DEVICE)
nllb_model.eval()


# Model init
DEVICE = os.getenv("DEVICE", "cuda" if os.name == "nt" else "cpu").lower()
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16" if DEVICE == "cuda" else "int8")
model = WhisperModel(WHISPER_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)


WHISPER_TO_NLLB = {
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "ru": "rus_Cyrl",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    # add as needed
}

def whisper_lang_to_nllb(lang: str) -> str:
    lang = (lang or "").strip().lower()
    return WHISPER_TO_NLLB.get(lang, "eng_Latn")

def translate_to_english_nllb(text: str, src_lang_nllb: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    # Set the tokenizer source language
    nllb_tokenizer.src_lang = src_lang_nllb

    inputs = nllb_tokenizer(text, return_tensors="pt", truncation=True).to(NLLB_DEVICE)

    # Robust target BOS id on Windows/various transformers versions
    forced_bos_token_id = nllb_tokenizer.convert_tokens_to_ids("eng_Latn")
    if forced_bos_token_id in (None, nllb_tokenizer.unk_token_id):
        forced_bos_token_id = nllb_tokenizer.convert_tokens_to_ids("<<eng_Latn>>")
    if forced_bos_token_id in (None, nllb_tokenizer.unk_token_id):
        raise RuntimeError("Could not resolve target language token id for eng_Latn")

    with torch.no_grad():
        generated = nllb_model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=NLLB_MAX_NEW_TOKENS,
            num_beams=NLLB_NUM_BEAMS,
        )

    return nllb_tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()


# Audio/VAD state
vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
FRAME_BYTES = int(SAMPLE_RATE * (FRAME_MS / 1000.0) * 2)  # 16-bit mono => 2 bytes/sample
MIN_SPEECH_FRAMES = max(1, MIN_SPEECH_MS // FRAME_MS)
SILENCE_FRAMES = max(1, SILENCE_MS // FRAME_MS)

# Threads/flags
mic_thread: Optional[threading.Thread] = None
proc_thread: Optional[threading.Thread] = None
running = False
stop_event = threading.Event()


# -----------------------------
# sounddevice (for mic/loopback)
# -----------------------------
try:
    import sounddevice as sd
except Exception:
    sd = None
    print("[WARN] sounddevice is not available. Install with: pip install sounddevice")

def _prefer_wasapi():
    if sd is None:
        return
    try:
        for i, ha in enumerate(sd.query_hostapis()):
            if "WASAPI" in ha.get("name", ""):
                sd.default.hostapi = i
                break
    except Exception:
        pass

def _select_device() -> Optional[int]:
    """Prefer WASAPI loopback of current output; fallback to MIC_DEVICE_NAME match; else default input."""
    if sd is None:
        return None
    try:
        _prefer_wasapi()
        devices = sd.query_devices()
        if USE_LOOPBACK:
            try:
                in_idx, out_idx = sd.default.device
                out_name = devices[out_idx]["name"]
                base = out_name.split(" (")[0]
                for idx, dev in enumerate(devices):
                    name = dev.get("name", "")
                    if dev.get("max_input_channels", 0) > 0 and "loopback" in name.lower() and base in name:
                        return idx
            except Exception:
                pass
        if MIC_DEVICE_NAME:
            for idx, dev in enumerate(devices):
                if dev.get("max_input_channels", 0) > 0 and MIC_DEVICE_NAME.lower() in dev.get("name", "").lower():
                    return idx
        return None
    except Exception:
        return None

# -----------------------------
# Audio capture loop -> Queue
# -----------------------------
def mic_loop():
    global running
    if sd is None:
        print("[ERROR] sounddevice is required for audio capture.")
        return

    device_index = _select_device()
    print(device_index)
    if device_index is None:
        device_index = 34  # your chosen device
    # device_index = 34
    print(f"[INFO] Audio stream @ {SAMPLE_RATE} Hz, device={device_index}, loopback={USE_LOOPBACK}")

    # simple meter state
    meter_every = 10   # print every N callbacks
    meter_i = 0

    def callback(indata, frames, time_info, status):
        nonlocal meter_i
        if status:
            print(f"[AUDIO][status] {status}")

        # indata: float32, shape (frames, channels)
        if indata.ndim == 2:
            mono = indata.mean(axis=1)
        else:
            mono = indata

        # ---- LEVEL CHECK (this is what you asked for) ----
        rms = float(np.sqrt(np.mean(mono * mono)) + 1e-12)
        db = 20.0 * float(np.log10(rms))  # dBFS-ish, since input is [-1..1]

        meter_i += 1
        if meter_i % meter_every == 0:
            # crude bar
            bar_len = int(max(0, min(50, (db + 60) * (50 / 60))))  # map [-60..0] dB to [0..50]
            bar = "#" * bar_len
            print(f"[LEVEL] {db:7.1f} dB |{bar}")

        # convert to 16-bit mono PCM for VAD/transcription
        pcm16 = np.clip(mono * 32768.0, -32768, 32767).astype(np.int16)
        data_queue.put(pcm16.tobytes())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=2,  # OK even for stereo; we downmix to mono
        dtype="float32",
        callback=callback,  # <-- IMPORTANT: must be enabled
        device=device_index,
        blocksize=int(SAMPLE_RATE * PHRASE_TIME_LIMIT),
    ):
        while running and not stop_event.is_set():
            time.sleep(0.05)

def _wrap_long_runs(text: str, width: int) -> str:
    # Insert newlines into very long runs (no spaces)
    if width <= 0:
        return text
    out = []
    run = 0
    for ch in text:
        if ch.isspace():
            run = 0
        else:
            run += 1
            if run >= width:
                out.append("\n")
                run = 0
        out.append(ch)
    return "".join(out)

def _limit_char_repeats(text: str, max_repeat: int) -> str:
    # Reduce sequences like "EEEEEEEEEE..." or "ーーーーーー..."
    if max_repeat <= 0:
        return text
    out = []
    last = None
    cnt = 0
    for ch in text:
        if ch == last:
            cnt += 1
            if cnt <= max_repeat:
                out.append(ch)
        else:
            last = ch
            cnt = 1
            out.append(ch)
    return "".join(out)

def _is_repetition_spam(text: str) -> bool:
    """
    Detects LM repetition loops like:
    - どんどんどんどん...
    - 上手屋です上手屋です...
    """
    if not text:
        return False

    # remove punctuation
    s = re.sub(r"[、。！？\s]", "", text)

    # very long text with low character diversity
    if len(s) >= 40:
        unique_ratio = len(set(s)) / len(s)
        if unique_ratio < 0.25:
            return True

    # repeated short substrings (2–6 chars)
    for size in range(2, 7):
        chunks = [s[i:i+size] for i in range(0, len(s)-size+1, size)]
        if len(chunks) >= 6:
            most_common = max(chunks.count(c) for c in set(chunks))
            if most_common >= 4:
                return True

    return False

_BAD_LINE_PATTERNS = [
    r"^субтитры.*$",
    r"^редактор субтитров.*$",
    r"^корректор.*$",
    r"^продолжение следует.*$",

    # JP “thanks for watching” / end card style lines
    r"^ご視聴ありがとうございました.*$",
    r"^ご視聴ありがとう.*$",

    # Also catch common end-card EN (optional)
    r"^thanks for watching.*$",
]

def postprocess_text(text: str) -> str:
    if not text:
        return ""

    # normalize whitespace
    text = text.replace("\r", "").strip()

    # drop known junk lines (subtitles credits, etc.)
    lines = [ln.strip() for ln in text.split("\n")]
    cleaned = []
    for ln in lines:
        low = ln.lower()
        if any(re.match(pat, low) for pat in _BAD_LINE_PATTERNS):
            continue
        cleaned.append(ln)
    text = "\n".join([ln for ln in cleaned if ln])

    # collapse immediate word repetitions (e.g., "в том, в том, в том")
    # keep at most 2 repeats
    words = text.split()
    out = []
    rep = 0
    last = None
    for w in words:
        key = re.sub(r"[^\wа-яА-ЯёЁ]+", "", w.lower())
        if key and key == last:
            rep += 1
            if rep <= 1:  # allow 2 total occurrences
                out.append(w)
        else:
            last = key
            rep = 0
            out.append(w)
    text = " ".join(out).strip()
    # Reduce extreme character runs and force-wrap very long runs
    text = _limit_char_repeats(text, MAX_REPEAT_TOKEN)
    text = _wrap_long_runs(text, MAX_LINE_CHARS)

    if _is_repetition_spam(text):
        return ""

    return text

# -----------------------------
# Processing loop with VAD
# -----------------------------
def process_loop():
    global translation_partial, partial_text
    byte_buffer = bytearray()
    phrase_buffer = bytearray()
    speech_frames = 0
    silence_frames = 0
    last_activity = None
    speech_started_at = None
    last_partial_at = None
    overlap_bytes = int(SAMPLE_RATE * (OVERLAP_MS / 1000.0) * 2)  # 16-bit mono
    prev_tail = b""
    seg_id = 0


    def decode_and_commit(pcm_bytes: bytes, *, is_partial: bool):
        nonlocal prev_tail, seg_id

        # prepend overlap tail from previous segment
        if prev_tail:
            pcm_bytes = prev_tail + pcm_bytes

        # optional: dump wav to verify routing/audio quality
        if DUMP_WAV:
            try:
                import wave
                os.makedirs(os.path.join(BASE_DIR, "segments"), exist_ok=True)
                wav_path = os.path.join(BASE_DIR, "segments", f"seg_{seg_id:05d}.wav")
                with wave.open(wav_path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(pcm_bytes)
            except Exception as e:
                print(f"[WARN] failed to dump wav: {e}")

        # update tail for next segment (take last OVERLAP_MS)
        if overlap_bytes > 0:
            prev_tail = pcm_bytes[-overlap_bytes:]
        else:
            prev_tail = b""

        seg_id += 1

        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        kwargs = dict(
            beam_size=WHISPER_BEAM,
            best_of=WHISPER_BEST_OF,
            temperature=WHISPER_TEMP,
            vad_filter=False,
            condition_on_previous_text=WHISPER_COND_PREV,
            # add a couple of stability filters:
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
        )
        if WHISPER_LANG:
            kwargs["language"] = WHISPER_LANG
        if WHISPER_INITIAL_PROMPT:
            kwargs["initial_prompt"] = WHISPER_INITIAL_PROMPT

        try:
            segments, info = model.transcribe(audio_np, **kwargs)
            text = "".join(seg.text for seg in segments).strip()
        except Exception as e:
            print(f"[ERROR] faster-whisper decode failed: {e}")
            text = ""

        text = postprocess_text(text)
        if not text:
            return

        # !!!!
        detected_lang = None
        try:
            detected_lang = getattr(info, "language", None)
        except Exception:
            detected_lang = None

        if is_partial:
            with partial_lock:
                global partial_text
                partial_text = text
            print(f"[PARTIAL] {text}")
        else:
            with partial_lock:
                partial_text = ""
            transcription.append(text)
            print(f"[SEGMENT] {text}")

        # translate for both partial and final
        # Translate to English using NLLB
        src_nllb = whisper_lang_to_nllb(detected_lang or WHISPER_LANG or "ja")

        # Optional: avoid wasting time translating English->English
        if src_nllb == "eng_Latn":
            translated = text
        else:
            try:
                translated = translate_to_english_nllb(text, src_nllb)
            except Exception as e:
                print(f"[WARN] NLLB translation failed: {e}")
                translated = ""

        with translation_lock:
            global translation_partial, translation_lines
            if is_partial:
                translation_partial = translated
            else:
                translation_partial = ""
                if translated:
                    translation_lines.append(translated)

    while running and not stop_event.is_set():
        try:
            data = data_queue.get(timeout=0.1)
        except Empty:
            data = None

        if data:
            byte_buffer.extend(data)

        while len(byte_buffer) >= FRAME_BYTES:
            frame = bytes(byte_buffer[:FRAME_BYTES])
            del byte_buffer[:FRAME_BYTES]
            is_speech = vad.is_speech(frame, SAMPLE_RATE)
            if is_speech:
                phrase_buffer.extend(frame)
                speech_frames += 1
                silence_frames = 0
                now = datetime.utcnow()
                last_activity = now

                if speech_started_at is None:
                    speech_started_at = now
                    last_partial_at = None

                # -------- PARTIAL COMMIT --------
                elapsed_ms = speech_frames * FRAME_MS
                if elapsed_ms >= PARTIAL_MIN_MS:
                    if last_partial_at is None or (now - last_partial_at).total_seconds() >= PARTIAL_EVERY_SEC:
                        decode_and_commit(bytes(phrase_buffer), is_partial=True)
                        last_partial_at = now
            else:
                if speech_frames > 0:
                    phrase_buffer.extend(frame)
                    silence_frames += 1
                    if silence_frames >= SILENCE_FRAMES and speech_frames >= MIN_SPEECH_FRAMES:
                        decode_and_commit(bytes(phrase_buffer), is_partial=False)
                        phrase_buffer.clear()
                        speech_frames = 0
                        silence_frames = 0
                        last_activity = None
                        speech_started_at = None
                        last_partial_at = None
                        with partial_lock:
                            partial_text = ""
                        with translation_lock:
                            translation_partial = ""

        if (last_activity is not None) and (
            datetime.utcnow() - last_activity
        ).total_seconds() > (SILENCE_MS / 1000.0):
            if speech_frames >= MIN_SPEECH_FRAMES and len(phrase_buffer) > 0:
                decode_and_commit(bytes(phrase_buffer), is_partial=False)
            phrase_buffer.clear()
            speech_frames = 0
            silence_frames = 0
            last_activity = None
            speech_started_at = None
            last_partial_at = None
            with partial_lock:
                partial_text = ""
            with translation_lock:
                translation_partial = ""

    if len(phrase_buffer) > 0 and speech_frames >= MIN_SPEECH_FRAMES:
        try:
            decode_and_commit(bytes(phrase_buffer), is_partial=False)
        except Exception:
            pass
        # ---- RESET PARTIAL STATE ----
        with partial_lock:
            partial_text = ""
        with translation_lock:
            translation_partial = ""

# -----------------------------
# Static/frontend
# -----------------------------
@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "templates/index.html")

@app.route("/script.js")
def serve_script():
    return send_from_directory(BASE_DIR, "static/script.js")

# -----------------------------
# Frontend API
# -----------------------------
@app.post("/start_recording")
def start_recording():
    global running, mic_thread, proc_thread, stop_event, data_queue, transcription
    global translation_lines, translation_partial

    if running:
        return jsonify({"status": "already_running"})

    stop_event.clear()
    data_queue = Queue()
    transcription = []

    # reset translation buffers
    with translation_lock:
        translation_lines = []
        translation_partial = ""


    running = True
    mic_thread = threading.Thread(target=mic_loop, daemon=True)
    proc_thread = threading.Thread(target=process_loop, daemon=True)
    mic_thread.start()
    proc_thread.start()
    return jsonify({"status": "started"})

@app.post("/stop_recording")
def stop_recording():
    global running, stop_event
    if not running:
        return jsonify({"status": "not_running"})
    running = False
    stop_event.set()
    return jsonify({"status": "stopped"})

@app.get("/get_transcription")
def get_transcription():
    with partial_lock:
        p = partial_text
    final = "\n".join(transcription)
    # show partial on a new line at the end
    out = (final + ("\n" if final and p else "") + p).strip()
    return jsonify({"transcription": out})

@app.get("/get_translation")
def get_translation():
    with translation_lock:
        p = translation_partial
        final = "\n".join(translation_lines)
    out = (final + ("\n" if final and p else "") + p).strip()
    return jsonify({"translation": out})

# Legacy endpoints
@app.post("/start")
def start_legacy():
    return start_recording()

@app.post("/stop")
def stop_legacy():
    return stop_recording()

# -----------------------------
# Entrypoint
# -----------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"[INFO] faster-whisper model: {WHISPER_MODEL}, device={DEVICE}, compute_type={COMPUTE_TYPE}")
    print(f"[INFO] Serving index.html from: {BASE_DIR}")
    print(f"[INFO] http://{host}:{port}")
    app.run(host=host, port=port, debug=True, use_reloader=False, threaded=True)
