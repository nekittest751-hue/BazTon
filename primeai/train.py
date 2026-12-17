import argparse
import os
import torch
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import BPETokenizer

def main():
    parser = argparse.ArgumentParser(description="Train PrimeAI on a local UTF-8 text corpus.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=384)
    parser.add_argument("--max-chars", type=int, default=500000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", default="artifacts/primeai.pt")
    args = parser.parse_args()
    if not os.path.isfile(args.data):
        raise SystemExit(f"Dataset not found: {args.data}")
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read(max(1, min(args.max_chars, 2000000)) + 1)
    limit = max(1, min(args.max_chars, 2000000))
    if len(text) > limit:
        print(f"Dataset capped at {limit:,} characters for this small training run.", flush=True)
        text = text[:limit]
    if len(text) < 300:
        raise SystemExit("Dataset is too small; provide at least 300 characters of training text.")
    split = max(1, int(len(text) * 0.9))
    train_text, val_text = text[:split], text[split:]
    tokenizer = BPETokenizer.train(train_text, args.vocab_size)
    data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    if len(data) < args.block_size + 2:
        raise SystemExit(f"Need at least {args.block_size + 2} training tokens; got {len(data)}")
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size)
    model = PrimeTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = max(1, min(args.steps, 2000))
    batch_size = max(1, min(args.batch_size, 8))
    model.train()
    for step in range(steps):
        starts = torch.randint(0, len(data) - cfg.block_size - 1, (batch_size,))
        x = torch.stack([data[i:i + cfg.block_size] for i in starts])
        y = torch.stack([data[i + 1:i + cfg.block_size + 1] for i in starts])
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 10 == 0 or step == 0:
            print(f"step={step + 1}/{steps} train_loss={loss.item():.4f}", flush=True)
    model.eval()
    val_loss = None
    if len(val_data) >= cfg.block_size + 2:
        with torch.no_grad():
            n = min(8, len(val_data) - cfg.block_size - 1)
            starts = torch.linspace(0, len(val_data) - cfg.block_size - 2, n).long()
            x = torch.stack([val_data[i:i + cfg.block_size] for i in starts])
            y = torch.stack([val_data[i + 1:i + cfg.block_size + 1] for i in starts])
            _, result = model(x, y)
            val_loss = float(result.item())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "tokenizer": tokenizer.to_dict(), "step": steps, "val_loss": val_loss, "training_chars": len(text)}, args.out)
    print(f"tokenizer_vocab={tokenizer.vocab_size}", flush=True)
    print(f"validation_loss={val_loss if val_loss is not None else 'unavailable'}", flush=True)
    print(f"Saved checkpoint: {args.out}", flush=True)

if __name__ == "__main__":
    main()
