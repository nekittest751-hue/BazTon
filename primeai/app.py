import os
import sys
import time
import hmac
import subprocess
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import torch
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import BPETokenizer, ByteTokenizer
from .generate import generate

app = FastAPI(title="PrimeAI 1.0", version="1.0.3")
BASE = Path(__file__).resolve().parent.parent
CHECKPOINT = Path(os.getenv("PRIMEAI_CHECKPOINT", str(BASE / "artifacts/primeai.pt")))
if not CHECKPOINT.is_absolute():
    CHECKPOINT = BASE / CHECKPOINT
LOG_PATH = Path("/tmp/primeai-training.log")
tokenizer = ByteTokenizer()
model = None
load_error = None
training_process = None
training_lock = Lock()
training_started = None

def load_model():
    global model, tokenizer, load_error
    if not CHECKPOINT.is_file():
        load_error = f"No trained checkpoint found at {CHECKPOINT}"
        model = None
        return False
    try:
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**checkpoint["config"])
        candidate = PrimeTransformer(cfg)
        candidate.load_state_dict(checkpoint["model"])
        candidate.eval()
        candidate_tokenizer = BPETokenizer.from_dict(checkpoint["tokenizer"]) if checkpoint.get("tokenizer") else ByteTokenizer()
        if candidate_tokenizer.vocab_size != cfg.vocab_size:
            raise ValueError("Tokenizer vocabulary does not match model configuration")
        model, tokenizer, load_error = candidate, candidate_tokenizer, None
        return True
    except Exception as exc:
        model, load_error = None, str(exc)
        return False

@app.on_event("startup")
def startup():
    load_model()

def require_admin(authorization: str | None):
    expected = os.getenv("PRIMEAI_ADMIN_TOKEN", "")
    if len(expected) < 24:
        raise HTTPException(status_code=503, detail="Admin panel is disabled: set PRIMEAI_ADMIN_TOKEN (at least 24 characters) in Render Environment.")
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token.")

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=120, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)

class CorpusRequest(BaseModel):
    text: str = Field(min_length=300, max_length=100000)

class TrainRequest(BaseModel):
    steps: int = Field(default=30, ge=1, le=50)
    batch_size: int = Field(default=1, ge=1, le=2)
    vocab_size: int = Field(default=320, ge=256, le=384)

@app.get("/", response_class=HTMLResponse)
def dashboard():
    path = BASE / "primeai" / "dashboard.html"
    return HTMLResponse(path.read_text(encoding="utf-8"))

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "detail": load_error}

@app.get("/admin/status")
def admin_status(authorization: str | None = Header(default=None)):
    require_admin(authorization)
    global training_process
    running = training_process is not None and training_process.poll() is None
    if training_process is not None and not running:
        training_process = None
    lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-35:] if LOG_PATH.exists() else []
    step, loss = None, None
    for line in reversed(lines):
        if "step=" in line:
            try:
                step = line.split("step=", 1)[1].split()[0]
                loss = line.split("train_loss=", 1)[1].split()[0]
                break
            except Exception:
                pass
    return {"status": "training" if running else ("trained" if model is not None else "untrained"), "running": running, "step": step, "loss": loss, "logs": lines, "model_loaded": model is not None, "checkpoint": CHECKPOINT.name}

@app.post("/admin/corpus")
def save_corpus(request: CorpusRequest, authorization: str | None = Header(default=None)):
    require_admin(authorization)
    data_dir = BASE / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "train.txt").write_text(request.text, encoding="utf-8")
    return {"ok": True, "message": f"Saved {len(request.text):,} characters to data/train.txt (ephemeral storage)."}

@app.post("/admin/train")
def start_training(request: TrainRequest, authorization: str | None = Header(default=None)):
    require_admin(authorization)
    global training_process, training_started
    with training_lock:
        if training_process is not None and training_process.poll() is None:
            raise HTTPException(status_code=409, detail="Training is already running.")
        data_path = BASE / "data" / "train.txt"
        if not data_path.is_file():
            raise HTTPException(status_code=400, detail="Upload or save a training corpus first.")
        if len(data_path.read_text(encoding="utf-8")) < 300:
            raise HTTPException(status_code=400, detail="Training corpus must contain at least 300 characters.")
        LOG_PATH.write_text("", encoding="utf-8")
        args = [sys.executable, "-m", "primeai.train", "--data", str(data_path), "--steps", str(request.steps), "--batch-size", str(request.batch_size), "--block-size", "64", "--vocab-size", str(request.vocab_size), "--max-chars", "100000", "--out", str(CHECKPOINT)]
        log_file = open(LOG_PATH, "w", encoding="utf-8")
        try:
            training_process = subprocess.Popen(args, cwd=str(BASE), stdout=log_file, stderr=subprocess.STDOUT)
        except Exception:
            log_file.close()
            raise
        training_started = time.time()
        return {"ok": True, "message": "Training process started with strict CPU and corpus limits."}

@app.post("/admin/reload")
def reload_checkpoint(authorization: str | None = Header(default=None)):
    require_admin(authorization)
    if not load_model():
        raise HTTPException(status_code=400, detail=load_error)
    return {"ok": True, "message": "Checkpoint loaded."}

@app.post("/generate")
def generate_text(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="PrimeAI has not been trained or its checkpoint could not be loaded.")
    result = generate(model, tokenizer, request.prompt, request.max_new_tokens, request.temperature, request.top_p)
    return {"text": result, "model": "PrimeAI 1.0.3"}
