import os
import json
import uuid
import tempfile
import torchaudio as ta
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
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

print(f"[API Server] Initializing on {device}...")
models = {}
try:
    print("[API Server] Loading English model...")
    models["en"] = ChatterboxTTS.from_pretrained(device=device)
    
    print("[API Server] Loading Chinese model...")
    models["zh"] = load_language_pack("ResembleAI/Chatterbox-Multilingual-zh-cmn", device)
    
    print("[API Server] Loading Spanish model...")
    models["es"] = load_language_pack("ResembleAI/Chatterbox-Multilingual-es-mx-latam", device)
    
    print("[API Server] Loading fallback Multilingual model...")
    models["default"] = ChatterboxMultilingualTTS.from_pretrained(device=device)
    print("[API Server] All models loaded successfully!")
except Exception as e:
    print(f"[API Server] Error loading models: {e}")
    raise

app = FastAPI()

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
            active_model = models.get("en", models.get("default"))
            wav = active_model.generate(text, audio_prompt_path=prompt_path)
        else:
            active_model = models.get(lang_id, models.get("default"))
            wav = active_model.generate(text, audio_prompt_path=prompt_path, language_id=lang_id)
        
        output_path = os.path.join(temp_dir, f"output_{uuid.uuid4().hex}.wav")
        ta.save(output_path, wav, active_model.sr)
        
        # Return audio stream
        return FileResponse(output_path, media_type="audio/wav", filename="response.wav")
    finally:
        # Cleanup
        if os.path.exists(prompt_path):
            os.remove(prompt_path)
            
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8308)
