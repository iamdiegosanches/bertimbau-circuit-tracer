"""Hooks para ler e trocar a MLP de cada camada do BERT.

O BERT é post-LN. Em cada ``BertLayer``::

    h = LN1(x + Attn(x))        # saída de layer.attention      -> entrada do transcoder
    m = W2 · gelu(W1 · h)       # saída de layer.output.dense   -> alvo do transcoder
    y = LN2(h + m)              # saída da camada

O alvo é ``m``, antes da soma residual e do LN2. Nada aqui altera os pesos do
modelo: os hooks só leem ou substituem ativações durante um forward.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch
from torch import Tensor, nn


def get_encoder(model: nn.Module) -> nn.Module:
    """Devolve o ``BertModel`` de dentro de um ``BertForMaskedLM`` (ou o próprio)."""
    return getattr(model, "bert", model)


def get_layers(model: nn.Module) -> nn.ModuleList:
    return get_encoder(model).encoder.layer


def _check(model: nn.Module) -> None:
    if model.training:
        raise RuntimeError("O modelo precisa estar em eval(): chame model.eval() antes.")
    for layer in get_layers(model):
        if getattr(layer, "chunk_size_feed_forward", 0):
            raise RuntimeError("chunk_size_feed_forward > 0 não é suportado pelos hooks.")


def _first(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@dataclass
class MLPCache:
    """Ativações de um forward, uma entrada por camada, cada uma ``[lote, pos, d_model]``."""

    mlp_in: list[Tensor] = field(default_factory=list)  # h
    mlp_out: list[Tensor] = field(default_factory=list)  # m
    layer_out: list[Tensor] = field(default_factory=list)  # y

    @property
    def n_layers(self) -> int:
        return len(self.mlp_out)


@contextmanager
def capture_mlp(
    model: nn.Module, layers: list[int] | None = None, detach: bool = True
) -> Iterator[MLPCache]:
    """Grava ``h``, ``m`` e ``y`` das camadas pedidas durante os forwards do bloco.

    As listas do cache seguem a ordem de ``layers`` (todas, se ``None``). Cada
    forward dentro do bloco sobrescreve o anterior.
    """
    _check(model)
    all_layers = get_layers(model)
    idx = list(range(len(all_layers))) if layers is None else list(layers)
    cache = MLPCache(*([None] * len(idx) for _ in range(3)))
    keep = (lambda t: t.detach()) if detach else (lambda t: t)
    handles = []

    def saver(store: list, i: int):
        def hook(_module, _inputs, output):
            store[i] = keep(_first(output))

        return hook

    try:
        for i, l in enumerate(idx):
            layer = all_layers[l]
            handles.append(layer.attention.register_forward_hook(saver(cache.mlp_in, i)))
            handles.append(layer.output.dense.register_forward_hook(saver(cache.mlp_out, i)))
            handles.append(layer.register_forward_hook(saver(cache.layer_out, i)))
        yield cache
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_mlp_out(
    model: nn.Module, fn: Callable[[int, Tensor, Tensor], Tensor | None]
) -> Iterator[None]:
    """Troca a saída ``m`` de cada MLP por ``fn(camada, h, m)`` durante os forwards do bloco.

    ``fn`` devolve o novo ``m`` (mesmo formato) ou ``None`` para deixar como está.
    ``h`` é a entrada da MLP naquele forward, já com o efeito das trocas feitas
    nas camadas anteriores.
    """
    _check(model)
    handles = []
    current_h: dict[int, Tensor] = {}

    def save_h(l: int):
        def hook(_module, _inputs, output):
            current_h[l] = _first(output)

        return hook

    def replace(l: int):
        def hook(_module, _inputs, output):
            return fn(l, current_h[l], output)

        return hook

    try:
        for l, layer in enumerate(get_layers(model)):
            handles.append(layer.attention.register_forward_hook(save_h(l)))
            handles.append(layer.output.dense.register_forward_hook(replace(l)))
        yield
    finally:
        for h in handles:
            h.remove()


def recompose_layer(model: nn.Module, layer: int, h: Tensor, m: Tensor) -> Tensor:
    """``y = LN2(h + m)``: refaz a saída da camada a partir da entrada e da saída da MLP."""
    return get_layers(model)[layer].output.LayerNorm(h + m)
