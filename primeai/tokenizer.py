"""A reversible UTF-8 byte tokenizer baseline.

Byte tokens keep the first prototype simple and guarantee that any UTF-8
training text can be represented without an external tokenizer package.
A learned BPE tokenizer can replace this in a later version.
"""
class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, tokens: list[int]) -> str:
        data = bytes(max(0, min(255, int(token))) for token in tokens)
        return data.decode("utf-8", errors="replace")
