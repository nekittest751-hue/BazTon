# PrimeAI 1.0.2

A compact autoregressive language-model prototype with its own small decoder-only Transformer. It does not call hosted LLMs or external AI APIs.

## Current implementation
- Trainable byte-pair encoding (BPE) tokenizer implemented in Python; base vocabulary is UTF-8 bytes.
- Small decoder-only Transformer implemented directly in PyTorch.
- Next-token training on local plain-text corpora.
- Checkpoints include model weights, model configuration, and tokenizer merges.
- Top-p / temperature generation.
- FastAPI interface serving only the locally trained PrimeAI checkpoint.
- Conservative public-web collector with explicit seed URLs, same-host crawling, robots.txt checks, size limits, and request delays.
- Held-out evaluation reporting validation loss, perplexity, vocabulary size, and parameter count.

## Important limitations
This is an engineering prototype, not a capable general-purpose assistant. A small model trained on a small corpus will produce limited and sometimes incoherent text. It learns statistical patterns; it does not automatically gain reliable factual knowledge. The BPE implementation is intentionally simple and may be slow on large corpora.

The trainer reserves the final 10% of the supplied text for validation. For meaningful evaluation, use a sufficiently large, clean corpus that you have permission to use for model training. Avoid mixing unrelated documents without clear source boundaries.

Render hosts the inference service. Training is a bounded one-off command and is not run during web-service startup. Render filesystems may be ephemeral unless persistent storage is configured; the checkpoint must be stored persistently or supplied during deployment.

## Local setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m primeai.crawler https://example.org --max-pages 5 --out data/train.txt
python -m primeai.selftest
python -m primeai.train --data data/train.txt --steps 100 --vocab-size 384 --max-chars 500000
python -m primeai.benchmark --checkpoint artifacts/primeai.pt --data data/train.txt
uvicorn primeai.app:app --host 0.0.0.0 --port 8000
```

Training defaults are deliberately small: 100 steps, batch size 2, context length 128, vocabulary target 384, and a 500,000-character corpus cap. The maximum training-step limit is 2,000 per run. These are prototype settings, not a promise that training will fit within every Render instance's memory or execution limits. Prefer training locally and deploying only the resulting checkpoint.

Use only sources whose terms allow collection and model training. The crawler does not search the entire internet, bypass logins/paywalls, or ignore robots.txt; provide public starting URLs explicitly.

## Render
Build: `pip install -r requirements.txt`

Start: `uvicorn primeai.app:app --host 0.0.0.0 --port $PORT`

Set `PRIMEAI_CHECKPOINT` to the path of a trained checkpoint. Without one, the service starts in an untrained state and `POST /generate` returns HTTP 503.

## Endpoints
- `GET /` — service status
- `GET /health` — checkpoint status
- `POST /generate` — generate from the local PrimeAI model

Example request body:
```json
{"prompt":"Привет!","max_new_tokens":80,"temperature":0.8,"top_p":0.9}
```
