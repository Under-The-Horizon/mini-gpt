import torch
from pathlib import Path
from mini_gpt.tokenizer import CharTokenizer


def load_data(path="data/tinyshakespeare.txt"):
    text = Path(path).read_text(encoding="utf-8")

    tok = CharTokenizer.train(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)

    split = int(0.9 * len(data))

    train_data = data[:split]
    val_data = data[split:]

    return train_data, val_data, tok


def sample_batch(tokens, batch_size, block_size, device):
    """Sample windows and their one-token-shifted targets."""
    if len(tokens) <= block_size:
        raise ValueError("Need at least block_size + 1 tokens for one window.")

    starts = torch.randint(len(tokens) - block_size, (batch_size,))
    x = torch.stack([tokens[i : i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
