import json


class CharTokenizer:
    """Assign one integer ID to each character in the vocabulary."""

    def __init__(self, chars=None):
        self.chars = list(chars) if chars is not None else []

        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def train(cls, text: str):
        """Build a vocabulary from the unique characters in the training text."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        """Convert text to IDs. Raise ValueError for an unknown character."""
        ids = []
        for position, ch in enumerate(s):
            if ch not in self.stoi:
                raise ValueError(f"Unknown character {ch!r} at position {position}")
            ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back to text, preserving spaces and newlines."""
        chars = []
        for token_id in ids:
            if token_id not in self.itos:
                raise ValueError(f"Unknown token ID: {token_id}")
            chars.append(self.itos[token_id])
        return "".join(chars)

    def save(self, path):
        """Save the vocabulary in token ID order."""
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.chars, file, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        """Restore the vocabulary and rebuild both lookup dictionaries."""
        with open(path, "r", encoding="utf-8") as file:
            return cls(json.load(file))
