"""Dados de treino: Wikipédia em streaming, máscara em ~15% dos tokens e buffer embaralhado.

Nada é gravado em disco: os documentos chegam por streaming e as ativações
ficam em um buffer na RAM, que é esvaziado pela metade e reabastecido.
"""

from __future__ import annotations

import zlib
from typing import Iterable, Iterator

import torch
from torch import Tensor, nn

from .hooks import capture_mlp, get_encoder

Batch = tuple[Tensor, Tensor]  # (input_ids, attention_mask), ambos [lote, pos]


def is_val_doc(doc_id: str, val_frac: float) -> bool:
    """Separação por documento, estável entre execuções."""
    return zlib.crc32(str(doc_id).encode()) % 10_000 < int(val_frac * 10_000)


def wiki_docs(dataset: str, config: str, seed: int | None = None) -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split="train", streaming=True)
    if seed is not None:
        ds = ds.shuffle(seed=seed, buffer_size=2_000)
    for row in ds:
        yield str(row["id"]), row["text"]


def text_chunks(texts: list[str], tokenizer, seq_len: int, max_chunks: int, min_tokens: int = 16) -> Iterator[list[int]]:
    """Tokeniza vários documentos de uma vez (o tokenizer usa todos os núcleos) e corta em trechos."""
    body = seq_len - 2
    texts = [t[: body * max_chunks * 8] for t in texts]
    for ids in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]:
        for i in range(0, min(len(ids), body * max_chunks), body):
            piece = ids[i : i + body]
            if len(piece) < min_tokens:
                break
            yield [tokenizer.cls_token_id] + piece + [tokenizer.sep_token_id]


def collate(chunks: list[list[int]], pad_id: int) -> Batch:
    n = max(len(c) for c in chunks)
    ids = torch.full((len(chunks), n), pad_id, dtype=torch.long)
    attn = torch.zeros_like(ids)
    for i, c in enumerate(chunks):
        ids[i, : len(c)] = torch.tensor(c)
        attn[i, : len(c)] = 1
    return ids, attn


def mask_tokens(ids: Tensor, attn: Tensor, mask_id: int, special_ids: Iterable[int], prob: float, gen: torch.Generator) -> Tensor:
    """Troca ~``prob`` dos tokens comuns por ``[MASK]`` (sempre ``[MASK]``, sem a regra 80/10/10)."""
    can = attn.bool()
    for s in special_ids:
        can &= ids != s
    pick = (torch.rand(ids.shape, generator=gen) < prob) & can
    return torch.where(pick, torch.full_like(ids, mask_id), ids)


def chunk_batches(
    docs: Iterable[tuple[str, str]], tokenizer, seq_len: int, batch_size: int, mask_prob: float, max_chunks: int, seed: int,
    docs_per_call: int = 64,
) -> Iterator[Batch]:
    gen = torch.Generator().manual_seed(seed)
    special = [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id]
    pool: list[list[int]] = []

    def emit() -> Batch:
        ids, attn = collate(pool, tokenizer.pad_token_id)
        return mask_tokens(ids, attn, tokenizer.mask_token_id, special, mask_prob, gen), attn

    group: list[str] = []

    def drain() -> Iterator[Batch]:
        nonlocal pool
        for chunk in text_chunks(group, tokenizer, seq_len, max_chunks):
            pool.append(chunk)
            if len(pool) == batch_size:
                yield emit()
                pool = []
        group.clear()

    for _id, text in docs:
        group.append(text)
        if len(group) == docs_per_call:
            yield from drain()
    yield from drain()
    if pool:
        yield emit()


@torch.no_grad()
def mlp_activations(model: nn.Module, layers: list[int], ids: Tensor, attn: Tensor, device, return_ids: bool = False):
    """Roda o BERT e devolve ``(h, m)``, cada um ``[tokens sem PAD, camadas, d]`` (e os ids, se pedido)."""
    ids, attn = ids.to(device), attn.to(device)
    with capture_mlp(model, layers) as cache:
        get_encoder(model)(input_ids=ids, attention_mask=attn)
    keep = attn.bool()
    h, m = torch.stack(cache.mlp_in, dim=2)[keep], torch.stack(cache.mlp_out, dim=2)[keep]
    return (h, m, ids[keep]) if return_ids else (h, m)


class ActivationBuffer:
    """Buffer embaralhado de ativações ``(h, m)`` por token, sem ``[PAD]``."""

    def __init__(
        self,
        model: nn.Module,
        batches: Iterator[Batch],
        layers: list[int],
        capacity: int,
        batch_tokens: int,
        device,
        dtype: torch.dtype = torch.float16,
        seed: int = 0,
    ):
        self.model, self.batches, self.layers = model, iter(batches), layers
        self.capacity, self.batch_tokens, self.device, self.dtype = capacity, batch_tokens, device, dtype
        self.gen = torch.Generator().manual_seed(seed)
        self.h: Tensor | None = None
        self.m: Tensor | None = None
        self.n = 0
        self.tokens_read = 0
        self.exhausted = False

    def _fill(self) -> None:
        while self.n < self.capacity and not self.exhausted:
            try:
                ids, attn = next(self.batches)
            except StopIteration:
                self.exhausted = True
                break
            h, m = mlp_activations(self.model, self.layers, ids, attn, self.device)
            if self.h is None:
                shape = (self.capacity, h.shape[1], h.shape[2])
                self.h = torch.empty(shape, dtype=self.dtype)
                self.m = torch.empty(shape, dtype=self.dtype)
            take = min(h.shape[0], self.capacity - self.n)
            self.h[self.n : self.n + take] = h[:take].to(self.dtype).cpu()  # converte na GPU: bem mais rápido
            self.m[self.n : self.n + take] = m[:take].to(self.dtype).cpu()
            self.n += take
            self.tokens_read += take

    def sample(self, n: int) -> tuple[Tensor, Tensor]:
        """Amostra sem retirar do buffer (para estimar a normalização)."""
        self._fill()
        idx = torch.randperm(self.n, generator=self.gen)[:n]
        return self.h[idx].to(self.device, torch.float32), self.m[idx].to(self.device, torch.float32)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        bt = self.batch_tokens
        while True:
            self._fill()
            if self.n < bt:
                return
            perm = torch.randperm(self.n, generator=self.gen)
            usable = self.n if self.exhausted else self.n // 2
            n_batches = max(1, usable // bt)
            for i in range(n_batches):
                idx = perm[i * bt : (i + 1) * bt]
                yield self.h[idx].to(self.device, torch.float32), self.m[idx].to(self.device, torch.float32)
            rest = perm[n_batches * bt :]
            if self.exhausted:
                return
            self.h[: len(rest)] = self.h[rest]
            self.m[: len(rest)] = self.m[rest]
            self.n = len(rest)
