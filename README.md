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

## Day 2 — Bigram Language Model

Implemented a character-level bigram language model using PyTorch.

### Features

- Contiguous 90/10 training and validation split
- Random mini-batch sampling
- Next-token prediction using trainable embeddings
- Cross-entropy loss
- AdamW optimization
- Autoregressive text generation
- Count-based and neural bigram comparison
- Training and validation loss visualization

### Configuration

| Hyperparameter | Value |
|---|---|
| Vocabulary size | 65 |
| Batch size | 32 |
| Block size | 8 |
| Learning rate | 0.01 |
| Training steps | 5000 |
| Trainable parameters | 4225 |

### Results

- [Training report](results/day2.md)
- [Baseline comparison](results/day2_baselines.csv)

![Training and validation loss](results/day2_loss.png)

## Day 3 — Causal Self-Attention

Implemented a single scaled dot-product causal
self-attention head from scratch using PyTorch.

### Features

- Query, key and value projections
- Scaled dot-product attention
- Lower-triangular causal masking
- Attention dropout
- Attention weight extraction
- Behavioral causality testing
- Attention visualization

### Experiments

- Matrix multiplication for weighted averages
- Attention score variance scaling
- Permutation equivariance
- Attention visualization on Tiny Shakespeare

### Results

- [Day 3 experimental report](results/day3.md)

![Untrained Attention](results/day3_attention_untrained.png)
