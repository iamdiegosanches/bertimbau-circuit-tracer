import pytest
import torch
from transformers import BertConfig, BertForMaskedLM


@pytest.fixture
def tiny_model():
    """BERT minúsculo com pesos aleatórios: não baixa nada."""
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return BertForMaskedLM(cfg).eval()


@pytest.fixture
def padded_batch():
    """Três sequências de tamanhos diferentes, com [PAD] = 0."""
    g = torch.Generator().manual_seed(1)
    lengths = [12, 7, 3]
    ids = torch.zeros(len(lengths), max(lengths), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, n in enumerate(lengths):
        ids[i, :n] = torch.randint(5, 100, (n,), generator=g)
        mask[i, :n] = 1
    return ids, mask
