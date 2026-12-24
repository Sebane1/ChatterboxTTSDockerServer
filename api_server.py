import os
import json
import uuid
import tempfile
import torchaudio as ta
import torch
import time
import asyncio
import gc
import threading
import queue
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
import uvicorn
from pathlib import Path
import shutil
from huggingface_hub import snapshot_download
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.models.s3gen import S3Gen

# Monkey-patch S3Gen to ignore missing keys (mel_filters/window) in language packs
_orig_load = S3Gen.load_state_dict
def _patched_load(self, state_dict, strict=True, assign=False):
    return _orig_load(self, state_dict, strict=False, assign=assign)
S3Gen.load_state_dict = _patched_load

# Automatically detect the best available device
if torch.cuda.is_available():
    device = "cuda"
    # CRITICAL FIX FOR RTX 50-series (Blackwell):
    # cuDNN 9.1 (shipped with PyTorch) does not have sm_120 kernels and crashes on RNN flatten.
    # Disabling cuDNN forces PyTorch to use native ATen kernels which the driver can JIT compile!
    torch.backends.cudnn.enabled = False
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

def load_language_pack(repo_id, device):
    print(f"[API Server] Downloading base resources for {repo_id}...")
    base_dir = snapshot_download(repo_id="ResembleAI/chatterbox", allow_patterns=["ve.pt", "conds.pt", "grapheme_mtl_merged_expanded_v1.json"], token=os.environ.get("HF_TOKEN"))
    print(f"[API Server] Downloading {repo_id}...")
    pack_dir = snapshot_download(repo_id=repo_id, token=os.environ.get("HF_TOKEN"))
    
    # Symlink/copy missing base files into pack_dir
    for f in ["ve.pt", "conds.pt", "grapheme_mtl_merged_expanded_v1.json"]:
        src = os.path.join(base_dir, f)
        dst = os.path.join(pack_dir, f)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
            
    # Some packs use s3gen_v3.pt instead of s3gen.pt
    if os.path.exists(os.path.join(pack_dir, "s3gen_v3.pt")) and not os.path.exists(os.path.join(pack_dir, "s3gen.pt")):
        shutil.copy(os.path.join(pack_dir, "s3gen_v3.pt"), os.path.join(pack_dir, "s3gen.pt"))
        
    t3_models = [f for f in os.listdir(pack_dir) if f.startswith("t3_") and f.endswith(".safetensors")]
    t3_model = t3_models[0] if t3_models else None
    
    print(f"[API Server] Loading model from {pack_dir} with T3={t3_model}...")
    return ChatterboxMultilingualTTS.from_local(Path(pack_dir), device, t3_model=t3_model)

class ModelManager:
    def __init__(self, device):
        self.device = device
        self.models = {}
        self.last_used = {}
        self.lock = threading.Lock()
        self.timeout = 600 # 10 minutes

    def load_base_models(self):
        with self.lock:
            try:
                print("[API Server] Loading English model (Permanent)...")
                self.models["en"] = ChatterboxTTS.from_pretrained(device=self.device)
                self.last_used["en"] = time.time()
                print("[API Server] English model loaded successfully!")
            except Exception as e:
                print(f"[API Server] Error loading English model: {e}")
                raise

    def get_model(self, lang_id):
        with self.lock:
            mapped_id = lang_id
            if lang_id not in ["en", "zh", "es"]:
                mapped_id = "default"
                
            if mapped_id not in self.models:
                print(f"[API Server] Model for '{mapped_id}' not loaded. Loading now...")
                try:
                    if mapped_id == "zh":
                        self.models["zh"] = load_language_pack("ResembleAI/Chatterbox-Multilingual-zh-cmn", self.device)
                    elif mapped_id == "es":
                        self.models["es"] = load_language_pack("ResembleAI/Chatterbox-Multilingual-es-mx-latam", self.device)
                    else:
                        print("[API Server] Loading fallback Multilingual model...")
                        self.models["default"] = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
                except Exception as e:
                    print(f"[API Server] Error loading model {mapped_id}: {e}")
                    raise
            
            self.last_used[mapped_id] = time.time()
            return self.models[mapped_id]

    async def cleanup_loop(self):
        while True:
            await asyncio.sleep(60) # Check every minute
            now = time.time()
            models_to_unload = []
            
            with self.lock:
                for loaded_id, last_time in self.last_used.items():
                    if loaded_id == "en":
                        continue # Never unload English
                    if now - last_time > self.timeout:
                        models_to_unload.append(loaded_id)
                
                for loaded_id in models_to_unload:
                    print(f"[API Server] Unloading '{loaded_id}' model due to {self.timeout}s inactivity...")
                    del self.models[loaded_id]
                    del self.last_used[loaded_id]
                    
            if models_to_unload:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

manager = ModelManager(device)

@asynccontextmanager
async def lifespan(app: FastAPI):
    manager.load_base_models()
    cleanup_task = asyncio.create_task(manager.cleanup_loop())
    yield
    cleanup_task.cancel()

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "chatterbox-api", "version": "1.0"}

@app.post("/v1/audio/speech/clone")
async def speech_clone(request: str = Form(...), audio_prompt: UploadFile = File(...)):
    """
    Simulates the XTTS /v1/audio/speech/clone endpoint.
    Expects:
    - Form field 'request' containing JSON string with {"input": "text to speak"}
    - File field 'audio_prompt' containing a reference WAV file.
    """
    try:
        data = json.loads(request)
        text = data.get("input", "")
        lang_id = data.get("language", "en")
    except Exception as e:
        return {"error": f"Invalid JSON in 'request' field: {e}"}

    if not text:
        return {"error": "Missing 'input' field in request"}

    # Save uploaded WAV to temp file
    temp_dir = tempfile.gettempdir()
    prompt_path = os.path.join(temp_dir, f"prompt_{uuid.uuid4().hex}.wav")
    
    with open(prompt_path, "wb") as f:
        content = await audio_prompt.read()
        f.write(content)
        
    try:
        print(f"[API Server] Generating audio for text: '{text}' using prompt {audio_prompt.filename} (Lang: {lang_id})")
        # Route to appropriate model
        if lang_id == "en":
            active_model = manager.get_model("en")
            wav = active_model.generate(text, audio_prompt_path=prompt_path)
        else:
            active_model = manager.get_model(lang_id)
            wav = active_model.generate(text, audio_prompt_path=prompt_path, language_id=lang_id)
        
        output_path = os.path.join(temp_dir, f"output_{uuid.uuid4().hex}.wav")
        ta.save(output_path, wav, active_model.sr)
        
        # Return audio stream
        return FileResponse(output_path, media_type="audio/wav", filename="response.wav")
    finally:
        # Cleanup
        if os.path.exists(prompt_path):
            os.remove(prompt_path)

@app.post("/v1/audio/speech/clone/stream")
async def speech_clone_stream(request: str = Form(...), audio_prompt: UploadFile = File(...)):
    """Stream raw mono PCM as soon as stable S3Gen audio frames are available.

    The response body is signed 16-bit little-endian PCM at 24 kHz. It has no
    WAV header so each yielded body block can be forwarded immediately.
    """
    try:
        data = json.loads(request)
        text = data.get("input", "")
        lang_id = data.get("language", "en")
    except Exception as e:
        return {"error": f"Invalid JSON in 'request' field: {e}"}
    if not text:
        return {"error": "Missing 'input' field in request"}

    prompt_path = os.path.join(tempfile.gettempdir(), f"prompt_{uuid.uuid4().hex}.wav")
    with open(prompt_path, "wb") as f:
        f.write(await audio_prompt.read())

    chunks = queue.Queue(maxsize=4)
    sentinel = object()
    stop_event = threading.Event()

    def enqueue(item):
        while not stop_event.is_set():
            try:
                chunks.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def generate():
        try:
            active_model = manager.get_model(lang_id)
            emitted_samples = 0
            latest_tokens = None
            last_decoded_token_count = 0

            def decode_available(tokens, finalize):
                nonlocal emitted_samples, last_decoded_token_count
                tokens = tokens[0]
                tokens = tokens[tokens < 6561]
                if tokens.numel() == 0:
                    return
                mel = active_model.s3gen.flow_inference(
                    speech_tokens=tokens.unsqueeze(0),
                    ref_dict=active_model.conds.gen,
                    finalize=finalize,
                )
                waveform, _ = active_model.s3gen.hift_inference(mel)
                waveform = waveform[0].detach().float().cpu().clamp(-1, 1)
                if waveform.numel() > emitted_samples:
                    pcm = (waveform[emitted_samples:] * 32767).to(torch.int16).numpy().astype("<i2", copy=False)
                    if pcm.size:
                        if not enqueue(pcm.tobytes()):
                            raise RuntimeError("Streaming client disconnected")
                    emitted_samples = waveform.numel()
                last_decoded_token_count = int(tokens.numel())

            def on_tokens(tokens):
                nonlocal latest_tokens
                latest_tokens = tokens.detach()
                # S3Gen uses 25 Hz speech tokens. Decode in roughly half-second
                # batches; its causal flow holds back its configured lookahead.
                if latest_tokens.shape[-1] - last_decoded_token_count >= 12:
                    decode_available(latest_tokens, finalize=False)

            if lang_id == "en":
                active_model.generate(text, audio_prompt_path=prompt_path, token_callback=on_tokens)
            else:
                active_model.generate(text, language_id=lang_id, audio_prompt_path=prompt_path, token_callback=on_tokens)

            if latest_tokens is not None:
                decode_available(latest_tokens, finalize=True)
        except Exception as e:
            enqueue(("error", str(e)))
        finally:
            try:
                os.remove(prompt_path)
            except OSError:
                pass
            enqueue(sentinel)

    threading.Thread(target=generate, daemon=True).start()

    async def body():
        try:
            while True:
                item = await asyncio.to_thread(chunks.get)
                if item is sentinel:
                    break
                if isinstance(item, tuple) and item[0] == "error":
                    raise RuntimeError(item[1])
                yield item
        finally:
            stop_event.set()

    return StreamingResponse(body(), media_type="application/octet-stream", headers={
        "X-Audio-Format": "pcm_s16le",
        "X-Audio-Sample-Rate": "24000",
        "X-Audio-Channels": "1",
        "Cache-Control": "no-store",
    })
            
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8308)
