"""Transcoder das MLPs do BERT: cross-layer (CLT) ou por camada (PLT).

Cada camada tem um encoder linear + bias com ativação TopK. A feature da camada
``s`` escreve, no CLT, na MLP de toda camada ``l >= s``::

    m̂_l = b_l + soma, para s <= l, de f_s · W_dec[s→l]

No PLT (``cross_layer=False``) só existe ``W_dec[s→s]``. Entrada e alvo são
divididos por um escalar por camada, guardado junto com os pesos.

Os índices de camada aqui dentro são posições em ``cfg.layers`` (que normalmente
é ``0..11``, mas pode ser um subconjunto, como no smoke test).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor, nn


@dataclass
class TranscoderConfig:
    layers: list[int] = field(default_factory=lambda: list(range(12)))
    d_model: int = 768
    d_features: int = 6144
    k: int = 32
    cross_layer: bool = True
    model_name: str = "neuralmind/bert-base-portuguese-cased"
    smoke: bool = False  # True em treinos de teste: nada que saia deles é resultado

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def kind(self) -> str:
        return "CLT" if self.cross_layer else "PLT"


class TranscoderOutput(NamedTuple):
    recon: Tensor  # [N, L, d]   reconstrução de m, na escala original
    vals: Tensor  # [N, L, k]   ativações (>= 0) das k features escolhidas por camada
    idx: Tensor  # [N, L, k]   índices dessas features
    pre: Tensor  # [N, L, F]   pré-ativações


class Transcoder(nn.Module):
    def __init__(self, cfg: TranscoderConfig):
        super().__init__()
        self.cfg = cfg
        L, d, nf = cfg.n_layers, cfg.d_model, cfg.d_features
        w = torch.randn(L, d, nf)
        w = w / w.norm(dim=1, keepdim=True)
        self.W_enc = nn.Parameter(w.clone())
        self.b_enc = nn.Parameter(torch.zeros(L, nf))
        # W_dec[s]: [F, alvos, d]. O alvo 0 é a própria camada s; começa como a
        # transposta do encoder. As escritas em camadas seguintes começam em zero.
        self.W_dec = nn.ParameterList()
        for s in range(L):
            dec = torch.zeros(nf, self.n_targets(s), d)
            dec[:, 0, :] = w[s].T
            self.W_dec.append(nn.Parameter(dec))
        self.b_dec = nn.Parameter(torch.zeros(L, d))
        self.register_buffer("in_scale", torch.ones(L))
        self.register_buffer("out_scale", torch.ones(L))

    # ---- estrutura -------------------------------------------------------
    def n_targets(self, s: int) -> int:
        return self.cfg.n_layers - s if self.cfg.cross_layer else 1

    def n_decoders(self) -> int:
        return sum(self.n_targets(s) for s in range(self.cfg.n_layers))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def decoder(self, s: int, t: int) -> Tensor:
        """``W_dec[s→t]``, ``[F, d]``, na escala normalizada do alvo."""
        if t < s or t - s >= self.n_targets(s):
            raise IndexError(f"A camada {s} não escreve na camada {t} neste {self.cfg.kind}.")
        return self.W_dec[s][:, t - s, :]

    # ---- normalização ----------------------------------------------------
    @torch.no_grad()
    def set_norm(self, h: Tensor, m: Tensor, clip: float = 4.0) -> None:
        """Estima os escalares por camada e o bias de saída com uma amostra ``[N, L, d]``.

        Usa a MEDIANA da norma por token, e não a média: em ``[CLS]`` e ``[SEP]`` a
        saída das MLPs do BERTimbau chega a ter 100 vezes a norma dos outros tokens,
        e a média seria puxada por eles. O bias sai só dos tokens de norma típica.
        """
        root = self.cfg.d_model**0.5
        self.in_scale.copy_(h.float().norm(dim=-1).median(0).values / root)
        self.out_scale.copy_(m.float().norm(dim=-1).median(0).values / root)
        y = self.norm_out(m.float())
        typical = (y.norm(dim=-1) <= clip * root).float().unsqueeze(-1)  # [N, L, 1]
        self.b_dec.copy_((y * typical).sum(0) / typical.sum(0).clamp_min(1))

    def norm_in(self, h: Tensor) -> Tensor:
        return h / self.in_scale[:, None]

    def norm_out(self, m: Tensor) -> Tensor:
        return m / self.out_scale[:, None]

    def denorm_out(self, m_n: Tensor) -> Tensor:
        return m_n * self.out_scale[:, None]

    # ---- encoder / decoder (escala normalizada) --------------------------
    def pre_acts(self, x_n: Tensor) -> Tensor:
        return torch.einsum("nld,ldf->nlf", x_n, self.W_enc) + self.b_enc

    def topk(self, pre: Tensor, k: int | None = None) -> tuple[Tensor, Tensor]:
        vals, idx = pre.topk(k or self.cfg.k, dim=-1)
        return F.relu(vals), idx

    def decode(self, vals: Tensor, idx: Tensor, bias: bool = True) -> Tensor:
        """``[N, L, k]`` ativações e índices -> ``[N, L, d]`` (normalizado)."""
        N, L, _ = vals.shape
        d = self.cfg.d_model
        out = vals.new_zeros(N, L, d)
        if bias:
            out = out + self.b_dec
        for s in range(L):
            T = self.n_targets(s)
            w = self.W_dec[s].flatten(1)  # [F, T*d]
            c = F.embedding_bag(idx[:, s], w, per_sample_weights=vals[:, s].to(w.dtype), mode="sum")
            c = c.view(N, T, d)
            out = out + F.pad(c, (0, 0, s, L - s - T))  # zeros nas camadas em que não escreve
        return out

    def decode_dense(self, acts: Tensor, bias: bool = True) -> Tensor:
        """Mesma conta com ativações densas ``[N, L, F]`` (referência para os testes)."""
        N, L, _ = acts.shape
        out = acts.new_zeros(N, L, self.cfg.d_model)
        if bias:
            out = out + self.b_dec
        for s in range(L):
            T = self.n_targets(s)
            out[:, s : s + T] = out[:, s : s + T] + torch.einsum("nf,ftd->ntd", acts[:, s], self.W_dec[s])
        return out

    def forward(self, h: Tensor) -> TranscoderOutput:
        """``h``: entradas das MLPs ``[N, L, d]`` na escala original."""
        pre = self.pre_acts(self.norm_in(h))
        vals, idx = self.topk(pre)
        return TranscoderOutput(self.denorm_out(self.decode(vals, idx)), vals, idx, pre)

    # ---- uma camada por vez (para trocar as MLPs dentro do forward do BERT) ----
    def encode_layer(self, li: int, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``h [..., d]`` (escala original) -> ``(vals, idx, pre)`` da camada ``li``."""
        pre = (h / self.in_scale[li]) @ self.W_enc[li] + self.b_enc[li]
        vals, idx = self.topk(pre)
        return vals, idx, pre

    def decode_layer(self, lj: int, acts: dict[int, tuple[Tensor, Tensor]]) -> Tensor:
        """Reconstrói ``m`` da camada ``lj`` (escala original) a partir das ativações das camadas ``s <= lj``."""
        sources = range(lj + 1) if self.cfg.cross_layer else [lj]
        out = None
        for s in sources:
            vals, idx = acts[s]
            c = (F.embedding(idx, self.W_dec[s][:, lj - s, :]) * vals.unsqueeze(-1)).sum(-2)
            out = c if out is None else out + c
        return (out + self.b_dec[lj]) * self.out_scale[lj]

    # ---- disco -----------------------------------------------------------
    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path / "transcoder.safetensors"))
        (path / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | torch.device = "cpu") -> "Transcoder":
        path = Path(path)
        if not (path / "config.json").exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(str(path), allow_patterns=["config.json", "transcoder.safetensors"]))
        cfg = TranscoderConfig(**json.loads((path / "config.json").read_text()))
        tc = cls(cfg)
        tc.load_state_dict(load_file(str(path / "transcoder.safetensors")))
        return tc.to(device).eval()
