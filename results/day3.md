# Day 3 — Causal Self-Attention

## Objective

Implement scaled dot-product causal self-attention
from scratch using PyTorch.

## Configuration

| Parameter | Value |
|---|---:|
| Embedding dimension | 32 |
| Head dimension | 16 |
| Block size | 8 |
| Trainable parameters | 1536 |

## Mathematical Experiments

- Explicit running averages compared with matrix multiplication.
- Lower-triangular normalization compared with masked softmax.

## Scaling Experiment

| Measurement | Value |
|---|---:|
| Head dimension | 64 |
| Unscaled variance | 55.8957 |
| Scaled variance | 0.8734 |
| Maximum unscaled probability | 0.9919 |
| Maximum scaled probability | 0.4212 |

Scaling stabilizes attention score variance and
reduces softmax saturation.

## Causality

Maximum future attention weight:
0.000000

## Permutation Experiment

Unmasked self-attention is permutation-equivariant.
Causal masking introduces ordering constraints.
Positional embeddings provide explicit position information.

## Attention Visualization

![Untrained Attention](day3_attention_untrained.png)

## Tests Implemented

- Output shape verification
- Attention row normalization
- Causal mask verification
- Future information leakage detection
