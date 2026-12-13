# Mini GPT — Building a Language Model from Scratch

A small-scale decoder-only language model built from scratch using PyTorch, exploring the fundamental components of the GPT architecture through incremental implementation, mathematical experiments, and evaluation.

## Project Objectives

- Build a GPT-style language model from scratch.
- Understand the mathematics behind Transformer architectures.
- Implement tokenization, causal self-attention, and autoregressive generation.
- Compare statistical and neural language modeling approaches.
- Evaluate model performance using cross-entropy loss and perplexity.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Programming language |
| PyTorch | Neural network implementation |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| Pandas | Experimental analysis |
| Pytest | Unit testing |
| Kaggle | Development and GPU computation |
| Git & GitHub | Version control |

## Development Progress

| Day | Module | Status |
|---|---|---|
| Day 01 | Character-Level Tokenizer | ✅ Implemented |
| Day 02 | Bigram Language Model | ✅ Implemented |
| Day 03 | Causal Self-Attention | ✅ Implemented |
| Day 04 | Multi-Head Attention | ⏳ Upcoming |
| Day 05 | Positional Embeddings and Transformer Integration | ⏳ Upcoming |

## Table of Contents

- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Dataset](#dataset)
- [Day 01 — Character Tokenizer](#day-01--character-tokenizer)
- [Day 02 — Bigram Language Model](#day-02--bigram-language-model)
- [Day 03 — Causal Self-Attention](#day-03--causal-self-attention)
- [Testing](#testing)
- [Future Work](#future-work)

---

## Project Structure

```text
mini-gpt/
├── data/
│   └── tinyshakespeare.txt
├── mini_gpt/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── tests/
│   ├── test_tokenizer.py
│   ├── test_batch.py
│   └── test_attention.py
├── results/
│   ├── day2.md
│   ├── day2_loss.png
│   ├── day2_baselines.csv
│   ├── day3.md
│   └── day3_attention_untrained.png
├── notebooks/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Under-The-Horizon/mini-gpt.git
cd mini-gpt
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Download the Dataset

```bash
mkdir -p data

curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
```

### 4. Run Tests

```bash
python -m pytest tests/ -v
```

### 5. Train the Bigram Model

```bash
python -m mini_gpt.train
```

---

## Dataset

This project uses the [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) dataset, containing text from the works of William Shakespeare.

| Property | Value |
|---|---:|
| Total characters | 1,115,394 |
| Vocabulary size | 65 |
| Training tokens | 1,003,854 |
| Validation tokens | 111,540 |
| Training split | 90% |
| Validation split | 10% |
| Encoding | UTF-8 |

---

## Day 01 — Character Tokenizer

### Overview

Implemented a character-level tokenizer that converts raw text into integer token IDs and reconstructs the original text from those IDs.

### Features

- Deterministic vocabulary generation using sorted unique characters.
- Character-to-integer encoding.
- Integer-to-character decoding.
- Vocabulary serialization and loading using JSON.
- Explicit error handling for unknown characters.
- Full-dataset round-trip testing.

### Implementation

```python
from mini_gpt.tokenizer import CharTokenizer

text = "hello world"

tokenizer = CharTokenizer.train(text)

encoded = tokenizer.encode(text)
decoded = tokenizer.decode(encoded)

print(encoded)
print(decoded)
```

### Configuration

| Parameter | Value |
|---|---|
| Tokenization | Character-level |
| Vocabulary size | 65 |
| Token ID range | 0–64 |
| Tensor dtype | torch.int64 |
| Unknown character handling | ValueError |

### Uniform Prediction Baseline

A model assigning equal probability to every character has a cross-entropy loss of:

$$
L = -\ln\left(\frac{1}{V}\right) = \ln(V)
$$

For a vocabulary of 65 characters:

$$
L = \ln(65) \approx 4.1744
$$

This establishes the uniform prediction baseline for subsequent experiments.

### Source Code

- [Tokenizer Implementation](mini_gpt/tokenizer.py)
- [Tokenizer Tests](tests/test_tokenizer.py)

---

## Day 02 — Bigram Language Model

### Overview

Implemented a character-level bigram language model using PyTorch. The model learns the probability distribution of the next character conditioned on the current character.

### Mathematical Foundation

$$
P(x_t \mid x_1, \ldots, x_{t-1})
\approx P(x_t \mid x_{t-1})
$$

### Features

- Contiguous training and validation split.
- Random mini-batch sampling.
- Shifted input and target sequences.
- Trainable embedding-based predictions.
- Cross-entropy loss.
- AdamW optimization.
- Autoregressive text generation.
- Statistical and neural bigram comparison.
- Training and validation loss visualization.

### Model Configuration

| Hyperparameter | Value |
|---|---:|
| Vocabulary size | 65 |
| Batch size | 32 |
| Block size | 8 |
| Learning rate | 0.01 |
| Training steps | 5,000 |
| Evaluation interval | 500 |
| Evaluation batches | 200 |
| Trainable parameters | 4,225 |
| Optimizer | AdamW |

### Baseline Comparison

| Model | Context Used |
|---|---|
| Uniform | Vocabulary size |
| Unigram | Individual character frequencies |
| Count-based Bigram | Adjacent character frequencies |
| Neural Bigram | Learned character transition probabilities |

### Training and Validation Loss

![Bigram Training and Validation Loss](results/day2_loss.png)

### Limitations

The bigram model considers only the immediately preceding character. This limits its ability to capture long-range dependencies, grammatical structure, and contextual relationships.

### Experimental Results

- [Training Report and Generated Text](results/day2.md)
- [Baseline Comparison](results/day2_baselines.csv)

### Source Code

- [Data Processing](mini_gpt/data.py)
- [Model Implementation](mini_gpt/model.py)
- [Training Pipeline](mini_gpt/train.py)
- [Batch Sampling Tests](tests/test_batch.py)

---

## Day 03 — Causal Self-Attention

### Overview

Implemented a single head of scaled dot-product causal self-attention from scratch using PyTorch.

The attention mechanism allows each token to gather contextual information from itself and previous tokens through learned attention weights.

### Mathematical Foundation

$$
\text{Attention}(Q,K,V) =
\text{softmax}\left(
\frac{QK^T}{\sqrt{d_k}} + M
\right)V
$$

| Symbol | Description |
|---|---|
| Q | Query matrix |
| K | Key matrix |
| V | Value matrix |
| dₖ | Key dimension |
| M | Causal attention mask |

### Features

- Learnable query, key and value projections.
- Scaled dot-product attention.
- Lower-triangular causal masking.
- Attention dropout.
- Registered causal mask buffer.
- Attention weight extraction.
- Behavioral causality testing.
- Attention heatmap visualization.

### Model Configuration

| Hyperparameter | Value |
|---|---:|
| Embedding dimension | 32 |
| Head dimension | 16 |
| Block size | 8 |
| Attention heads | 1 |
| Dropout | 0.0 |
| Trainable parameters | 1,536 |

### Experiments

| Experiment | Objective |
|---|---|
| Weighted Averages | Verify equivalent implementations using loops and matrix multiplication |
| Attention Scaling | Examine variance and softmax saturation |
| Causal Masking | Prevent future information leakage |
| Permutation Equivariance | Investigate the importance of positional information |
| Attention Visualization | Inspect attention weight distributions |

### Attention Visualization

![Untrained Causal Self-Attention](results/day3_attention_untrained.png)

The lower-triangular attention pattern demonstrates the causal masking constraint. Each token can attend only to itself and earlier positions.

The visualization uses randomly initialized attention parameters.

### Experimental Results

- [Self-Attention Experimental Report](results/day3.md)

### Source Code

- [Attention Implementation](mini_gpt/model.py)
- [Attention Tests](tests/test_attention.py)

---

## Testing

The project includes unit tests for tokenization, data processing, and attention mechanisms.

| Module | Number of Tests |
|---|---:|
| Character Tokenizer | 4 |
| Batch Sampling | 3 |
| Causal Self-Attention | 4 |
| **Total** | **11** |

Run all tests using:

```bash
python -m pytest tests/ -v
```

Run individual test modules:

```bash
python -m pytest tests/test_tokenizer.py -v
python -m pytest tests/test_batch.py -v
python -m pytest tests/test_attention.py -v
```

---

## Future Work

- [x] Character-level tokenizer
- [x] Training and validation data pipeline
- [x] Bigram language model
- [x] Autoregressive text generation
- [x] Single-head causal self-attention
- [ ] Multi-head self-attention
- [ ] Token and positional embeddings
- [ ] Feed-forward neural network
- [ ] Residual connections
- [ ] Layer normalization
- [ ] Transformer decoder blocks
- [ ] Complete GPT architecture
- [ ] Byte Pair Encoding (BPE)
- [ ] Model checkpointing
- [ ] Hyperparameter optimization
- [ ] Model evaluation and benchmarking

---

## Author

**Anmol Rawat**

[GitHub Profile](https://github.com/Under-The-Horizon)
