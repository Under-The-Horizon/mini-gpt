import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, V)
        loss = None
        if targets is not None:
            vocab_size = logits.size(-1)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            last_logits = logits[:, -1, :]                 # (B, V)
            probs = F.softmax(last_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)       # (B, 1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(
        self,
        n_embd,
        head_size,
        block_size,
        dropout=0.0
    ):
        super().__init__()

        # Trainable projections
        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

        # Causal attention mask
        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_weights=False):

        B, T, C = x.shape

        if T > self.tril.size(0):
            raise ValueError(
                "Sequence length exceeds block_size"
            )

        # Generate keys, queries and values
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # Attention scores
        scores = q @ k.transpose(-2, -1)

        # Scale using head dimension
        scores = scores * (k.size(-1) ** -0.5)

        # Mask future positions
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Normalize attention scores
        weights = F.softmax(scores, dim=-1)

        # Apply dropout
        weights = self.dropout(weights)

        # Weighted aggregation
        out = weights @ v

        if return_weights:
            return out, weights

        return out
