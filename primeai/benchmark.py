import argparse, math, torch
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import BPETokenizer

def main():
    p = argparse.ArgumentParser(description="Evaluate a PrimeAI checkpoint on held-out text.")
    p.add_argument("--checkpoint", default="artifacts/primeai.pt")
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--max-chars", type=int, default=500000)
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tok = BPETokenizer.from_dict(ckpt["tokenizer"])
    cfg = ModelConfig(**ckpt["config"])
    model = PrimeTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    with open(args.data, encoding="utf-8") as f:
        text = f.read(max(1, min(args.max_chars, 2000000)))
    holdout = text[int(len(text) * 0.9):]
    ids = torch.tensor(tok.encode(holdout), dtype=torch.long)
    if len(ids) <= cfg.block_size + 1:
        raise SystemExit("Holdout too short; use a larger corpus or a smaller context length.")
    n = min(16, len(ids) - cfg.block_size - 1)
    starts = torch.linspace(0, len(ids) - cfg.block_size - 2, n).long()
    x = torch.stack([ids[i:i + cfg.block_size] for i in starts])
    y = torch.stack([ids[i + 1:i + cfg.block_size + 1] for i in starts])
    with torch.no_grad():
        _, loss = model(x, y)
    value = float(loss.item())
    perplexity = math.exp(value) if value < 80 else float("inf")
    print(f"validation_loss: {value:.4f}")
    print(f"validation_perplexity: {perplexity:.4f}")
    print(f"vocabulary_size: {tok.vocab_size}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"validation_tokens: {len(ids):,}")

if __name__ == "__main__":
    main()
