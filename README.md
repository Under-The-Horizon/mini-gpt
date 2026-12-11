# Mini GPT

A small decoder-only language model built from scratch in PyTorch.

## Day 1
The character tokenizer learns a sorted vocabulary from Tiny Shakespeare.
It supports encoding, decoding, and saving or loading the vocabulary as JSON.
Encoding an unknown character raises ValueError and identifies the character.

## Run the tokenizer tests
From the project root, run:

```bash
    python -m pip install -r requirements.txt
    mkdir -p data
    curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
    python -m pytest tests/ -v

## Day 1 — Character tokenizer

- Dataset: Tiny Shakespeare, 1,115,394 characters.
- Vocabulary: 65 unique characters.
- Token IDs: integers from 0 to 64, stored as `torch.int64`.
- Uniform prediction baseline for Day 2: `ln(65) = 4.174387` nats per token.
