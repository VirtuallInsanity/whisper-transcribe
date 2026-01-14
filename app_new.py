import os
import json
import time
import threading
from datetime import datetime
from queue import Queue, Empty
from typing import Optional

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
MIN_SPEECH_MS = int(os.getenv("MIN_SPEECH_MS", "300"))          # minimum speech to consider a valid segment
SILENCE_MS = int(os.getenv("SILENCE_MS", "600"))                # trailing silence to end a segment
PHRASE_TIME_LIMIT = float(os.getenv("PHRASE_TIME_LIMIT", "0.8"))  # chunk size from audio callback (s)

# faster-whisper config
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3")  # small / medium / medium.en / distil-large-v2 / large-v3
WHISPER_LANG = os.getenv("WHISPER_LANG", "").strip()    # "en", "ru", or "" for auto
WHISPER_BEAM = int(os.getenv("WHISPER_BEAM", "5"))
WHISPER_BEST_OF = int(os.getenv("WHISPER_BEST_OF", "5"))
WHISPER_TEMP = float(os.getenv("WHISPER_TEMP", "0.0"))
WHISPER_INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "").strip()
WHISPER_COND_PREV = os.getenv("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "0") in ("1", "true", "True")

# Device selection / capture mode
USE_LOOPBACK = os.getenv("USE_LOOPBACK", "1") in ("1", "true", "True")  # capture "what you hear" by default
MIC_DEVICE_NAME = os.getenv("MIC_DEVICE_NAME", "").strip()              # optional substring for device selection

# -----------------------------
# Globals
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
transcription = []  # list of finalized lines
data_queue: "Queue[bytes]" = Queue()

# Model init
DEVICE = os.getenv("DEVICE", "cuda" if os.name == "nt" else "cpu").lower()
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16" if DEVICE == "cuda" else "int8")
model = WhisperModel(WHISPER_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)

# Audio/VAD state
vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
FRAME_BYTES = int(SAMPLE_RATE * (FRAME_MS / 1000.0) * 2)  # 16-bit mono => 2 bytes/sample
MIN_SPEECH_FRAMES = max(1, MIN_SPEECH_MS // FRAME_MS)
SILENCE_FRAMES = max(1, SILENCE_MS // FRAME_MS)

# Threads/flags
mic_thread: Optional[threading.Thread] = None
proc_thread: Optional[threading.Thread] = None
selected_device_index: Optional[int] = None
running = False
stop_event = threading.Event()

# SSE generation control
generation_stop_event = threading.Event()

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

def _list_input_devices():
    if sd is None:
        return []
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    inputs = []
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            inputs.append(
                {
                    "index": idx,
                    "name": dev.get("name", f"Device {idx}"),
                    "max_input_channels": dev.get("max_input_channels", 0),
                }
            )
    return inputs

def _is_valid_input_device(device_index: Optional[int]) -> bool:
    if device_index is None or sd is None:
        return False
    try:
        devices = sd.query_devices()
    except Exception:
        return False
    if device_index < 0 or device_index >= len(devices):
        return False
    return devices[device_index].get("max_input_channels", 0) > 0

# -----------------------------
# Audio capture loop -> Queue
# -----------------------------
def mic_loop():
    global running
    if sd is None:
        print("[ERROR] sounddevice is required for audio capture.")
        return

    device_index = selected_device_index if _is_valid_input_device(selected_device_index) else _select_device()
    print(f"[INFO] Audio stream @ {SAMPLE_RATE} Hz, device={device_index}, loopback={USE_LOOPBACK}")

    def callback(indata, frames, time_info, status):
        if status:
            pass
        if indata.ndim == 2:
            mono = indata.mean(axis=1)
        else:
            mono = indata
        pcm16 = np.clip(mono * 32768.0, -32768, 32767).astype(np.int16)
        data_queue.put(pcm16.tobytes())

    with sd.InputStream(
        samplerate=48000.0,
        channels=2 ,#if USE_LOOPBACK else 1,
        dtype="float32",
        # callback=callback,
        device=device_index,
        blocksize=int(48000.0 * PHRASE_TIME_LIMIT),
    ):
        while running and not stop_event.is_set():
            time.sleep(0.05)

# -----------------------------
# Processing loop with VAD
# -----------------------------
def process_loop():
    byte_buffer = bytearray()
    phrase_buffer = bytearray()
    speech_frames = 0
    silence_frames = 0
    last_activity = None

    def decode_and_commit(pcm_bytes: bytes):
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        kwargs = dict(
            beam_size=WHISPER_BEAM,
            best_of=WHISPER_BEST_OF,
            temperature=WHISPER_TEMP,
            vad_filter=False,
            condition_on_previous_text=WHISPER_COND_PREV,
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
        if text:
            transcription.append(text)
            print(f"[SEGMENT] {text}")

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
                last_activity = datetime.utcnow()
            else:
                if speech_frames > 0:
                    phrase_buffer.extend(frame)
                    silence_frames += 1
                    if silence_frames >= SILENCE_FRAMES and speech_frames >= MIN_SPEECH_FRAMES:
                        decode_and_commit(bytes(phrase_buffer))
                        phrase_buffer.clear()
                        speech_frames = 0
                        silence_frames = 0
                        last_activity = None

        if (last_activity is not None) and (
            datetime.utcnow() - last_activity
        ).total_seconds() > (SILENCE_MS / 1000.0):
            if speech_frames >= MIN_SPEECH_FRAMES and len(phrase_buffer) > 0:
                decode_and_commit(bytes(phrase_buffer))
            phrase_buffer.clear()
            speech_frames = 0
            silence_frames = 0
            last_activity = None

    if len(phrase_buffer) > 0 and speech_frames >= MIN_SPEECH_FRAMES:
        try:
            decode_and_commit(bytes(phrase_buffer))
        except Exception:
            pass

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
    global running, mic_thread, proc_thread, stop_event, data_queue, transcription, selected_device_index
    if running:
        return jsonify({"status": "already_running"})
    payload = request.get_json(silent=True) or {}
    device_index = payload.get("device_index")
    if isinstance(device_index, str) and device_index.strip():
        try:
            device_index = int(device_index)
        except ValueError:
            device_index = None
    if isinstance(device_index, (int, float)):
        device_index = int(device_index)
    if _is_valid_input_device(device_index):
        selected_device_index = device_index
    else:
        selected_device_index = None
    stop_event.clear()
    data_queue = Queue()
    transcription = []
    running = True
    mic_thread = threading.Thread(target=mic_loop, daemon=True)
    proc_thread = threading.Thread(target=process_loop, daemon=True)
    mic_thread.start()
    proc_thread.start()
    return jsonify({"status": "started"})

@app.get("/audio_devices")
def audio_devices():
    devices = _list_input_devices()
    return jsonify({"devices": devices})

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
    return jsonify({"transcription": "\\n".join(transcription)})

# -----------------------------
# SSE: DeepSeek proxy (stub)
# -----------------------------
@app.get("/send_to_deepseek")
def send_to_deepseek():
    user_text = request.args.get("text", "").strip()
    generation_stop_event.clear()
    def gen():
        words = user_text.split() or ["(no", "text", "provided)"]
        for w in words:
            if generation_stop_event.is_set():
                yield "data: [DONE]\\n\\n"
                return
            payload = {"choices": [{"delta": {"content": w + " "}}]}
            yield f"data: {json.dumps(payload)}\\n\\n"
            time.sleep(0.05)
        yield "data: [DONE]\\n\\n"
    return Response(gen(), mimetype="text/event-stream")

@app.post("/stop_generation")
def stop_generation():
    generation_stop_event.set()
    return jsonify({"stopped": True})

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
    app.run(host=host, port=port, debug=True, threaded=True)
