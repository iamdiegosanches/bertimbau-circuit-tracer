"""Intervenções: muda a ativação de features e mede o efeito no MODELO ORIGINAL.

Nada é congelado aqui. Para cada feature alterada, a diferença entre o novo
valor e a ativação original é multiplicada pelos seus decoders e somada à
saída de todas as MLPs em que ela escreve. O resto do modelo roda normalmente.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .hooks import capture_mlp, patch_mlp_out

Key = tuple[int, int, int]  # (camada do modelo, posição, feature)


@dataclass
class InterventionResult:
    before: list[tuple[str, float]]  # top previsões originais no [MASK]
    after: list[tuple[str, float]]
    logits_before: Tensor  # [vocabulário], no [MASK]
    logits_after: Tensor
    original: dict  # ativação original de cada feature alterada

    def prob(self, token_id: int) -> tuple[float, float]:
        return float(self.logits_before.softmax(-1)[token_id]), float(self.logits_after.softmax(-1)[token_id])

    def logit_diff(self, token_id: int) -> float:
        return float(self.logits_after[token_id] - self.logits_before[token_id])

    def kl(self) -> float:
        p, q = self.logits_before.log_softmax(-1), self.logits_after.log_softmax(-1)
        return float((p.exp() * (p - q)).sum())


@torch.no_grad()
def feature_activations(tracer, ids: Tensor, keys: list[Key]) -> dict:
    """Ativação original (0 se a feature não está entre as k maiores) de cada ``(camada, posição, feature)``."""
    tc = tracer.tc
    index = {l: i for i, l in enumerate(tc.cfg.layers)}
    with capture_mlp(tracer.model, tc.cfg.layers) as cache:
        tracer.model.bert(input_ids=ids[None].to(tracer.device))
    out = {}
    for layer, pos, feat in keys:
        if layer not in index:
            raise ValueError(f"A camada {layer} não é coberta pelo transcoder (camadas: {tc.cfg.layers}).")
        vals, idx, _ = tc.encode_layer(index[layer], cache.mlp_in[index[layer]][0, pos])
        hit = (idx == feat).nonzero()
        out[(layer, pos, feat)] = float(vals[hit[0, 0]]) if len(hit) else 0.0
    return out


@torch.no_grad()
def intervene(tracer, text: str, changes: dict, top_k: int = 10) -> InterventionResult:
    """``changes``: ``{(camada, posição, feature): novo valor}``. Zero desliga a feature."""
    tc, model, tok = tracer.tc, tracer.model, tracer.tokenizer
    ids, mask_pos = tracer.encode(text)
    index = {l: i for i, l in enumerate(tc.cfg.layers)}
    original = feature_activations(tracer, ids, list(changes))

    # soma, por camada de escrita, o que muda na saída da MLP em cada posição
    delta: dict[int, Tensor] = {}
    T, d = ids.shape[0], tc.cfg.d_model
    for (layer, pos, feat), value in changes.items():
        diff = float(value) - original[(layer, pos, feat)]
        if diff == 0.0:
            continue
        si = index[layer]
        for lj in range(si, si + tc.n_targets(si)):
            lw = tc.cfg.layers[lj]
            if lw not in delta:
                delta[lw] = torch.zeros(T, d, device=tracer.device)
            delta[lw][pos] += diff * tc.W_dec[si][feat, lj - si] * tc.out_scale[lj]

    x = ids[None].to(tracer.device)
    before = model(input_ids=x).logits[0, mask_pos]
    with patch_mlp_out(model, lambda l, h, m: m + delta[l].to(m.dtype) if l in delta else None):
        after = model(input_ids=x).logits[0, mask_pos]

    def top(logits: Tensor) -> list[tuple[str, float]]:
        t = logits.softmax(-1).topk(top_k)
        return [(tok.convert_ids_to_tokens(int(i)), float(p)) for p, i in zip(t.values, t.indices)]

    return InterventionResult(top(before), top(after), before.cpu(), after.cpu(), original)
