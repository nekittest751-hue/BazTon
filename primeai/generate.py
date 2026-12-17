import torch

@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens=160, temperature=0.8, top_p=0.9, repetition_penalty=1.12):
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [32]
    idx = torch.tensor([ids[-model.cfg.block_size:]], dtype=torch.long, device=device)

    for _ in range(max(1, min(int(max_new_tokens), 256))):
        context = idx[:, -model.cfg.block_size:]
        logits, _ = model(context)
        next_logits = logits[:, -1, :].clone()

        if repetition_penalty > 1:
            for token_id in set(idx[0, -128:].tolist()):
                value = next_logits[0, token_id]
                next_logits[0, token_id] = value * repetition_penalty if value < 0 else value / repetition_penalty

        next_logits /= max(float(temperature), 0.05)
        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative - probs > min(max(float(top_p), 0.05), 1.0)
        sorted_logits[remove] = float("-inf")
        filtered = torch.full_like(next_logits, float("-inf"))
        filtered.scatter_(1, sorted_indices, sorted_logits)
        probs = torch.softmax(filtered, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)

    return tokenizer.decode(idx[0].tolist())
