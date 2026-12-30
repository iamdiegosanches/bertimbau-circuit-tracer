"""Modelo de substituição do BERT.

Duas peças:

1. ``replace_mlps``: troca as MLPs do modelo original pela reconstrução do
   transcoder (com ou sem os erros), sem congelar nada. Serve para medir a
   fidelidade (KL, top-1) e para conferir que, com os erros, os logits voltam.

2. ``record`` + ``frozen_forward``: o modelo de substituição *local*, para um
   texto. Os padrões de atenção e os denominadores dos LayerNorms ficam
   congelados nos valores do forward original, e a saída de cada MLP vira uma
   entrada livre. Assim, qualquer ativação é uma função afim das fontes
   (embeddings de token e saídas das MLPs), que é o que a atribuição precisa.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .hooks import get_encoder, get_layers, patch_mlp_out
from .transcoder import Transcoder

# ------------------------------------------------------------ troca das MLPs no modelo original


@contextmanager
def replace_mlps(
    model: nn.Module, tc: Transcoder, errors: Tensor | None = None, mean: Tensor | None = None
) -> Iterator[None]:
    """Troca ``m_l`` por ``m̂_l`` (+ ``errors[:, :, l]``) nas camadas do transcoder.

    ``errors``: ``[lote, pos, camadas do transcoder, d]`` ou ``None``.
    ``mean``: se dado (``[camadas do transcoder, d]``), ignora o transcoder e troca
    cada MLP pela sua média (o baseline).
    """
    index = {l: i for i, l in enumerate(tc.cfg.layers)}
    acts: dict[int, tuple[Tensor, Tensor]] = {}

    def fn(l: int, h: Tensor, m: Tensor) -> Tensor | None:
        if l not in index:
            return None
        li = index[l]
        if mean is not None:
            return mean[li].expand_as(m).to(m.dtype)
        vals, idx, _ = tc.encode_layer(li, h)
        acts[li] = (vals, idx)
        m_hat = tc.decode_layer(li, acts)
        if errors is not None:
            m_hat = m_hat + errors[:, :, li]
        return m_hat.to(m.dtype)

    with patch_mlp_out(model, fn):
        yield


# ------------------------------------------------------------ modelo local congelado


@dataclass
class Record:
    """Tudo o que o forward original produziu para um texto (uma sequência, sem padding)."""

    ids: Tensor  # [T]
    tok: Tensor  # [T, d]  embeddings de token (as fontes)
    posseg: Tensor  # [T, d]  embeddings de posição + segmento (entram como bias)
    sig_emb: Tensor  # [T, 1]  denominador do LayerNorm dos embeddings
    attn: list[Tensor]  # por camada, [cabeças, T, T]
    sig1: list[Tensor]  # por camada, [T, 1]
    sig2: list[Tensor]
    h: Tensor  # [L, T, d]  entradas das MLPs
    m: Tensor  # [L, T, d]  saídas das MLPs
    y: Tensor  # [T, d]     último estado oculto


def _lin(x: Tensor, layer: nn.Linear, dt) -> Tensor:
    return F.linear(x, layer.weight.to(dt), layer.bias.to(dt))


def _ln(z: Tensor, ln: nn.LayerNorm, dt, sigma: Tensor | None = None) -> tuple[Tensor, Tensor]:
    c = z - z.mean(-1, keepdim=True)
    if sigma is None:
        sigma = (c.pow(2).mean(-1, keepdim=True) + ln.eps).sqrt()
    return c / sigma * ln.weight.to(dt) + ln.bias.to(dt), sigma


def _attention(x: Tensor, layer: nn.Module, dt, A: Tensor | None = None) -> tuple[Tensor, Tensor]:
    sa = layer.attention.self
    H = sa.num_attention_heads
    T, d = x.shape
    dh = d // H
    v = _lin(x, sa.value, dt).view(T, H, dh).transpose(0, 1)
    if A is None:
        q = _lin(x, sa.query, dt).view(T, H, dh).transpose(0, 1)
        k = _lin(x, sa.key, dt).view(T, H, dh).transpose(0, 1)
        A = torch.softmax(q @ k.transpose(-1, -2) / dh**0.5, dim=-1)
    ctx = (A @ v).transpose(0, 1).reshape(T, d)
    return _lin(ctx, layer.attention.output.dense, dt), A


@torch.no_grad()
def record(model: nn.Module, ids: Tensor, dtype=torch.float32) -> Record:
    """Forward original, refeito à mão para guardar atenção e denominadores."""
    if model.training:
        raise RuntimeError("O modelo precisa estar em eval().")
    emb = get_encoder(model).embeddings
    T = ids.shape[0]
    tok = emb.word_embeddings.weight[ids].to(dtype)
    posseg = (emb.position_embeddings.weight[:T] + emb.token_type_embeddings.weight[0]).to(dtype)
    x, sig_emb = _ln(tok + posseg, emb.LayerNorm, dtype)
    attn, sig1, sig2, hs, ms = [], [], [], [], []
    for layer in get_layers(model):
        a, A = _attention(x, layer, dtype)
        h, s1 = _ln(x + a, layer.attention.output.LayerNorm, dtype)
        m = _lin(layer.intermediate.intermediate_act_fn(_lin(h, layer.intermediate.dense, dtype)), layer.output.dense, dtype)
        x, s2 = _ln(h + m, layer.output.LayerNorm, dtype)
        attn.append(A), sig1.append(s1), sig2.append(s2), hs.append(h), ms.append(m)
    return Record(ids, tok, posseg, sig_emb, attn, sig1, sig2, torch.stack(hs), torch.stack(ms), x)


def frozen_forward(model: nn.Module, rec: Record, E: Tensor, M: Tensor) -> tuple[list[Tensor], Tensor]:
    """Forward com atenção e LayerNorms congelados; afim em ``E [T, d]`` e ``M [L, T, d]``.

    Devolve as entradas das MLPs por camada e o último estado oculto. Com
    ``E = 0`` e ``M = 0`` sobra só a parte dos biases.
    """
    dt = E.dtype
    emb = get_encoder(model).embeddings
    x, _ = _ln(E + rec.posseg, emb.LayerNorm, dt, rec.sig_emb)
    hs = []
    for l, layer in enumerate(get_layers(model)):
        a, _ = _attention(x, layer, dt, rec.attn[l])
        h, _ = _ln(x + a, layer.attention.output.LayerNorm, dt, rec.sig1[l])
        hs.append(h)
        x, _ = _ln(h + M[l], layer.output.LayerNorm, dt, rec.sig2[l])
    return hs, x


def mlm_head(model: nn.Module, y: Tensor) -> Tensor:
    """Cabeça MLM (dense + GELU + LN + decoder) em qualquer precisão."""
    dt = y.dtype
    pred = model.cls.predictions
    z = pred.transform.transform_act_fn(_lin(y, pred.transform.dense, dt))
    z, _ = _ln(z, pred.transform.LayerNorm, dt)
    return _lin(z, pred.decoder, dt)


def output_direction(model: nn.Module, y_mask: Tensor, target_id: int) -> Tensor:
    """Gradiente do logit centrado (logit menos a média do vocabulário) em relação ao
    último estado oculto no ``[MASK]``. É uma aproximação local: a cabeça MLM não é linear."""
    y = y_mask.detach().clone().requires_grad_(True)
    logits = mlm_head(model, y)
    (logits[target_id] - logits.mean()).backward()
    return y.grad.detach()
