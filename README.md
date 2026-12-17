# PrimeAI 1.0

A compact, from-scratch autoregressive language model. No hosted LLMs and no external AI APIs.

## Current scope
- Custom character-level tokenizer baseline (deterministic and dependency-free).
- Small decoder-only Transformer implemented in PyTorch.
- Next-token training on locally collected plain-text datasets.
- Top-p / temperature generation.
- FastAPI interface for local model inference.
- Conservative public-web text collector with explicit source allowlist and crawl limits.

## Important
The first release is an engineering prototype, not a capable general-purpose assistant. A small model trained on a small corpus will produce limited and sometimes incoherent text. It learns statistical patterns; it does not automatically gain reliable factual knowledge.

Render is used to host the inference service. Training should initially run as a bounded one-off command on a machine with sufficient RAM/CPU, then upload the resulting checkpoint to persistent storage. Render filesystems may be ephemeral unless a persistent disk is configured. Do not start training during web-service startup.

## Local setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m primeai.train --data data/train.txt --steps 100
uvicorn primeai.app:app --host 0.0.0.0 --port 8000
```

## Render
Build: `pip install -r requirements.txt`
Start: `uvicorn primeai.app:app --host 0.0.0.0 --port $PORT`

Set `PRIMEAI_CHECKPOINT` to the path of a trained checkpoint. Without one, the API reports that the model is not trained yet.

## Data
Put UTF-8 plain text in `data/train.txt`, one or more documents separated by blank lines. Only use material you have permission to collect and use for training. The crawler is intentionally restricted to configured public sources and small crawl limits.
