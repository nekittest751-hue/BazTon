"""Small trainable byte-pair tokenizer implemented without external AI services."""
from collections import Counter

class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(pair) for pair in (merges or [])]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)
        self.token_bytes = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])

    @classmethod
    def train(cls, text, vocab_size=512, min_frequency=2):
        ids = list(text.encode("utf-8", errors="replace"))
        merges = []
        target = max(256, min(int(vocab_size), 4096))
        while 256 + len(merges) < target and len(ids) > 1:
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < min_frequency:
                break
            new_id = 256 + len(merges)
            merged = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
            merges.append(pair)
        return cls(merges)

    def encode(self, text):
        ids = list(text.encode("utf-8", errors="replace"))
        while len(ids) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(ids, ids[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            new_id = best_rank
            merged = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, tokens):
        data = b"".join(self.token_bytes[max(0, min(self.vocab_size - 1, int(t)))] for t in tokens)
        return data.decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "bpe", "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("merges", []))

# Kept as a compatibility alias for older imports.
class ByteTokenizer:
    vocab_size = 256
    def encode(self, text):
        return list(text.encode("utf-8", errors="replace"))
    def decode(self, tokens):
        return bytes(max(0, min(255, int(t))) for t in tokens).decode("utf-8", errors="replace")
