from pathlib import Path

import pytest

from mini_gpt.tokenizer import CharTokenizer


@pytest.fixture(scope="module")
def text():
    root = Path(__file__).resolve().parents[1]
    return (root / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tok(text):
    return CharTokenizer.train(text)


def test_full_dataset_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_vocab_size(tok):
    assert tok.vocab_size == 65


def test_save_load_preserves_encoding(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    sample = "First Citizen:\n"
    tok.save(path)
    restored = CharTokenizer.load(path)
    assert restored.encode(sample) == tok.encode(sample)


def test_unknown_character(tok):
    with pytest.raises(ValueError, match="é"):
        tok.encode("é")
