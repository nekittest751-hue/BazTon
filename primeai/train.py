import argparse
import os
import torch
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import ByteTokenizer

def main():
    parser = argparse.ArgumentParser(description="Train PrimeAI on a local UTF-8 text corpus.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", default="artifacts/primeai.pt")
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        raise SystemExit(f"Dataset not found: {args.data}")
    text = open(args.data, "r", encoding="utf-8").read()
    tokenizer = ByteTokenizer()
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(data) < args.block_size + 2:
        raise SystemExit(f"Need at least {args.block_size + 2} bytes of training text; got {len(data)}")

    cfg = ModelConfig(block_size=args.block_size)
    model = PrimeTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    steps = max(1, min(args.steps, 2000))
    batch_size = max(1, min(args.batch_size, 8))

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
            print(f"step={step + 1}/{steps} loss={loss.item():.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": steps}, args.out)
    print(f"Saved checkpoint: {args.out}", flush=True)

if __name__ == "__main__":
    main()
