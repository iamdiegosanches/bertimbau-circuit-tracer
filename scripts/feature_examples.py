"""Monta o índice de exemplos de maior ativação de cada feature.

Uso: python scripts/feature_examples.py --ckpt runs/base/ckpt [--tokens 3000000]
Grava examples.safetensors na pasta do checkpoint (cerca de 25 MB para o CLT padrão).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

from bertimbau_circuits.data import mlp_activations
from bertimbau_circuits.examples import FeatureExamples, update_top
from bertimbau_circuits.train import TrainConfig, load_bert, wiki_batch_source
from bertimbau_circuits.transcoder import Transcoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", type=int, default=3_000_000)
    ap.add_argument("--n", type=int, default=8, help="exemplos por feature")
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    tc = Transcoder.from_pretrained(a.ckpt, a.device)
    model, tok = load_bert(tc.cfg.model_name, a.device)
    cfg = TrainConfig(layers=tc.cfg.layers, seed=a.seed)
    L, F, half = tc.cfg.n_layers, tc.cfg.d_features, a.window // 2
    top_acts = torch.zeros(L, F, a.n, device=a.device)
    top_win = torch.full((L, F, a.n, a.window), tok.pad_token_id, dtype=torch.int16, device=a.device)
    seen, t0 = 0, time.time()
    with torch.no_grad():
        for ids, attn in wiki_batch_source(cfg, tok)("train", 0):
            h, _m = mlp_activations(model, tc.cfg.layers, ids, attn, a.device)
            padded = torch.nn.functional.pad(ids.masked_fill(attn == 0, tok.pad_token_id), (half, half), value=tok.pad_token_id)
            windows = padded.unfold(1, a.window, 1)[attn.bool()].to(a.device)  # [tokens, janela]
            for i in range(0, h.shape[0], 4096):
                out = tc(h[i : i + 4096].float())
                update_top(top_acts, top_win, out.vals, out.idx, windows[i : i + 4096])
            seen += h.shape[0]
            if seen >= a.tokens:
                break
    with_examples = float((top_acts[:, :, 0] > 0).float().mean())
    FeatureExamples(top_acts.cpu(), top_win.cpu(), half, tc.cfg.layers).save(a.ckpt)
    print(f"{seen} tokens em {time.time() - t0:.0f}s; {with_examples * 100:.1f}% das features com pelo menos um exemplo.")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
