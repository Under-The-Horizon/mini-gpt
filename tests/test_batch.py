import pytest
import torch

from mini_gpt.data import sample_batch


def test_batch_shape_dtype_shift_and_bounds():
    tokens = torch.arange(17, dtype=torch.long)
    x, y = sample_batch(tokens, batch_size=4, block_size=8, device="cpu")

    assert x.shape == y.shape == (4, 8)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y, x + 1)
    assert x.min().item() >= 0
    assert y.max().item() < len(tokens)


def test_window_can_end_at_last_token():
    tokens = torch.arange(9)
    x, y = sample_batch(tokens, batch_size=1, block_size=8, device="cpu")

    assert torch.equal(x[0], tokens[:-1])
    assert torch.equal(y[0], tokens[1:])


def test_split_too_short_for_target():
    with pytest.raises(ValueError, match="block_size"):
        sample_batch(torch.arange(8), batch_size=1, block_size=8, device="cpu")
