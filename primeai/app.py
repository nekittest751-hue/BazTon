import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import BPETokenizer, ByteTokenizer
from .generate import generate

app = FastAPI(title="PrimeAI 1.0", version="1.0.2")
tokenizer = ByteTokenizer()
model = None
load_error = None

@app.on_event("startup")
def load_model():
    global model, tokenizer, load_error
    path = os.getenv("PRIMEAI_CHECKPOINT", "artifacts/primeai.pt")
    if not os.path.isfile(path):
        load_error = f"No trained checkpoint found at {path}"
        return
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**checkpoint["config"])
        candidate = PrimeTransformer(cfg)
        candidate.load_state_dict(checkpoint["model"])
        candidate.eval()
        tokenizer = BPETokenizer.from_dict(checkpoint["tokenizer"]) if checkpoint.get("tokenizer") else ByteTokenizer()
        if tokenizer.vocab_size != cfg.vocab_size:
            raise ValueError("Tokenizer vocabulary does not match model configuration")
        model = candidate
        load_error = None
    except Exception as exc:
        load_error = str(exc)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=120, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)

@app.get("/")
def root():
    return {"name": "PrimeAI", "version": "1.0.2", "status": "ready" if model else "untrained"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "detail": load_error}

@app.post("/generate")
def generate_text(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="PrimeAI has not been trained or its checkpoint could not be loaded.")
    result = generate(model, tokenizer, request.prompt, request.max_new_tokens, request.temperature, request.top_p)
    return {"text": result, "model": "PrimeAI 1.0.2"}
