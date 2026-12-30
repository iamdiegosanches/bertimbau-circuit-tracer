"""Frequência de cada feature: em que fração dos tokens ela fica ativa.

Uso: python scripts/feature_frequency.py --ckpt runs/base/ckpt
Grava feature_freq.safetensors na pasta do checkpoint ({"freq": [camadas, features]}).
Serve para separar features genéricas (ativas em quase todo token) das específicas.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from safetensors.torch import save_file

from bertimbau_circuits.data import mlp_activations
from bertimbau_circuits.train import TrainConfig, load_bert, wiki_batch_source
from bertimbau_circuits.transcoder import Transcoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    tc = Transcoder.from_pretrained(a.ckpt, a.device)
    model, tok = load_bert(tc.cfg.model_name, a.device)
    cfg = TrainConfig(layers=tc.cfg.layers, seed=a.seed)
    L, F = tc.cfg.n_layers, tc.cfg.d_features
    counts = torch.zeros(L, F, dtype=torch.float64, device=a.device)
    seen, t0 = 0, time.time()
    with torch.no_grad():
        for ids, attn in wiki_batch_source(cfg, tok)("train", 0):
            h, _m = mlp_activations(model, tc.cfg.layers, ids, attn, a.device)
            for i in range(0, h.shape[0], 4096):
                out = tc(h[i : i + 4096].float())
                active = (out.vals > 0).to(torch.float64)  # [n, camadas, k]
                for l in range(L):
                    counts[l].scatter_add_(0, out.idx[:, l].reshape(-1), active[:, l].reshape(-1))
            seen += h.shape[0]
            if seen >= a.tokens:
                break
    freq = (counts / seen).float().cpu()
    save_file({"freq": freq}, os.path.join(a.ckpt, "feature_freq.safetensors"), metadata={"tokens": str(seen), "seed": str(a.seed)})
    print(f"{seen} tokens em {time.time() - t0:.0f}s")
    for thr in (0.5, 0.2, 0.1, 0.05, 0.01):
        print(f"features ativas em mais de {thr:.0%} dos tokens: {int((freq > thr).sum())} de {L * F}  (por camada: {(freq > thr).sum(1).tolist()})")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
