# PrimeAI 1.0

A compact, from-scratch autoregressive language model. No hosted LLMs and no external AI APIs.

## Current implementation
- Reversible UTF-8 byte tokenizer (bootstrap tokenizer; learned BPE is a later upgrade).
- Small decoder-only Transformer implemented directly in PyTorch.
- Next-token training on local plain-text corpora.
- Top-p / temperature generation.
- FastAPI interface serving only the locally trained PrimeAI checkpoint.
- Conservative public-web collector with explicit seed URLs, same-host crawling, robots.txt checks, size limits, and request delays.

## Important
This is an engineering prototype, not a capable general-purpose assistant. A small model trained on a small corpus will produce limited and sometimes incoherent text. It learns statistical patterns; it does not automatically gain reliable factual knowledge.

Render hosts the inference service. Training is a bounded one-off command and is not run during web-service startup. Render filesystems may be ephemeral unless persistent storage is configured; the checkpoint must be stored persistently or supplied during deployment.

## Local setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m primeai.crawler https://example.org --max-pages 5 --out data/train.txt
python -m primeai.train --data data/train.txt --steps 100
uvicorn primeai.app:app --host 0.0.0.0 --port 8000
```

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
