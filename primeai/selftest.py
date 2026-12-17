"""CPU smoke tests for PrimeAI components. Run: python -m primeai.selftest"""
import tempfile
import torch
from .config import ModelConfig
from .model import PrimeTransformer
from .tokenizer import BPETokenizer

def test_bpe_round_trip():
    samples = ["Привет, PrimeAI!", "bytes: 123 abc xyz", "Українська мова — тест.", ""]
    tokenizer = BPETokenizer.train("\n".join(samples * 4), vocab_size=300)
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample
    restored = BPETokenizer.from_dict(tokenizer.to_dict())
    for sample in samples:
        assert restored.decode(restored.encode(sample)) == sample
    assert tokenizer.vocab_size >= 256
    print("PASS BPE round-trip and serialization")

def test_model_shapes_and_loss():
    cfg = ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = PrimeTransformer(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(tokens, tokens)
    assert tuple(logits.shape) == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss).item()
    print("PASS Transformer forward pass and finite loss")

def test_causal_mask():
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = PrimeTransformer(cfg).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 99, 100]])
    with torch.no_grad():
        a, _ = model(first)
        b, _ = model(changed_future)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6), "Future tokens affected earlier positions"
    print("PASS causal attention does not leak future tokens")

def test_checkpoint_round_trip():
    cfg = ModelConfig(vocab_size=256, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = PrimeTransformer(cfg)
    tokenizer = BPETokenizer.train("hello hello hello", vocab_size=260)
    payload = {"config": cfg.to_dict(), "model": model.state_dict(), "tokenizer": tokenizer.to_dict()}
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(payload, f.name)
        loaded = torch.load(f.name, map_location="cpu", weights_only=True)
    rebuilt = PrimeTransformer(ModelConfig(**loaded["config"]))
    rebuilt.load_state_dict(loaded["model"])
    rebuilt_tokenizer = BPETokenizer.from_dict(loaded["tokenizer"])
    assert rebuilt_tokenizer.decode(rebuilt_tokenizer.encode("hello")) == "hello"
    print("PASS checkpoint and tokenizer reload")

def main():
    test_bpe_round_trip()
    test_model_shapes_and_loss()
    test_causal_mask()
    test_checkpoint_round_trip()
    print("All PrimeAI smoke tests passed.")

if __name__ == "__main__":
    main()
