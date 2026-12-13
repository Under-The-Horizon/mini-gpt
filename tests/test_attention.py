
import torch
import pytest

from mini_gpt.model import Head


@pytest.fixture
def head():
    torch.manual_seed(1337)

    module = Head(
        n_embd=32,
        head_size=16,
        block_size=8,
        dropout=0.0
    )

    module.eval()

    return module


def test_attention_shape(head):

    x = torch.randn(4, 8, 32)

    out = head(x)

    assert out.shape == (4, 8, 16)


def test_attention_row_sum(head):

    x = torch.randn(4, 8, 32)

    _, weights = head(
        x,
        return_weights=True
    )

    row_sums = weights.sum(dim=-1)

    assert torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6
    )


def test_attention_causal_mask(head):

    x = torch.randn(4, 8, 32)

    _, weights = head(
        x,
        return_weights=True
    )

    future_weights = torch.triu(
        weights,
        diagonal=1
    )

    assert torch.all(future_weights == 0)


def test_attention_no_future_leakage(head):

    x = torch.randn(4, 8, 32)

    out1 = head(x)

    x2 = x.clone()

    # Change only the final token
    x2[:, -1] += 5

    out2 = head(x2)

    # Earlier positions must remain unaffected
    assert torch.allclose(
        out1[:, :-1],
        out2[:, :-1],
        atol=1e-6
    )

    # Final position should respond to the change
    assert not torch.allclose(
        out1[:, -1],
        out2[:, -1]
    )
