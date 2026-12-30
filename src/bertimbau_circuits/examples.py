"""Índice dos textos em que cada feature mais ativa.

Para cada feature guarda as ``n`` maiores ativações vistas em um corpus e uma
janela de tokens em volta de cada uma. Fica em ``examples.safetensors``, na
mesma pasta dos pesos do transcoder.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

FILE = "examples.safetensors"


class FeatureExamples:
    def __init__(self, acts: Tensor, windows: Tensor, center: int, layers: list[int]):
        self.acts, self.windows, self.center, self.layers = acts, windows, center, layers  # [L,F,n], [L,F,n,W]

    @classmethod
    def load(cls, path: str | Path, layers: list[int]) -> "FeatureExamples | None":
        f = Path(path) / FILE
        if not f.exists():
            return None
        d = load_file(str(f))
        return cls(d["acts"].float(), d["windows"].long(), int(d["center"]), layers)

    def save(self, path: str | Path) -> None:
        save_file(
            {"acts": self.acts.half().contiguous(), "windows": self.windows.to(torch.int16).contiguous(), "center": torch.tensor(self.center)},
            str(Path(path) / FILE),
        )

    def lookup(self, tokenizer, layer: int, feature: int, n: int = 6) -> list[dict]:
        li = self.layers.index(layer)
        out = []
        for a, win in zip(self.acts[li, feature], self.windows[li, feature]):
            if float(a) <= 0 or len(out) >= n:
                break
            keep = win != tokenizer.pad_token_id
            toks = tokenizer.convert_ids_to_tokens(win[keep].tolist())
            out.append({"tokens": toks, "centro": int(keep[: self.center].sum()), "ativacao": round(float(a), 2)})
        return out


@torch.no_grad()
def update_top(top_acts: Tensor, top_win: Tensor, vals: Tensor, idx: Tensor, windows: Tensor) -> None:
    """Junta um lote ao índice (uma candidata por feature por lote: a maior ativação do lote).

    ``top_acts [L,F,n]``, ``top_win [L,F,n,W]``; ``vals``/``idx`` ``[N,L,k]``; ``windows [N,W]``.
    """
    N, L, k = vals.shape
    F = top_acts.shape[1]
    tok = torch.arange(N, device=vals.device)[:, None].expand(N, k).reshape(-1)
    for l in range(L):
        v, f = vals[:, l].reshape(-1), idx[:, l].reshape(-1)
        best = torch.zeros(F, device=v.device, dtype=v.dtype).scatter_reduce_(0, f, v, "amax", include_self=True)
        winner = (v == best[f]) & (v > 0)
        who = torch.zeros(F, dtype=torch.long, device=v.device)
        who[f[winner]] = tok[winner]
        acts = torch.cat([top_acts[l], best[:, None].to(top_acts.dtype)], 1)  # [F, n+1]
        wins = torch.cat([top_win[l], windows[who][:, None].to(top_win.dtype)], 1)
        order = acts.argsort(1, descending=True)[:, :-1]
        top_acts[l] = acts.gather(1, order)
        top_win[l] = wins.gather(1, order[:, :, None].expand(-1, -1, wins.shape[-1]))
