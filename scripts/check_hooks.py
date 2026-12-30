"""Etapa 1: confere, no BERTimbau real, que LN2(h + m) reproduz a saída de cada camada.

Uso: python scripts/check_hooks.py [--device cpu|cuda] [--out logs/check_hooks.json]
Não baixa nada se o modelo já estiver no cache do Hugging Face.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForMaskedLM

from bertimbau_circuits.hooks import capture_mlp, recompose_layer

MODEL = "neuralmind/bert-base-portuguese-cased"
TOL = 1e-5
SENTENCES = [
    "A capital da França é [MASK].",
    "Oi.",
    "O médico pediu um exame de [MASK] para investigar a dor no peito do paciente, "
    "que havia começado três dias antes e piorava com o esforço.",
    "Tinha uma pedra no meio do [MASK].",
    "Em 1500, a esquadra de Pedro Álvares Cabral chegou ao litoral do que hoje é o [MASK], "
    "depois de semanas de viagem pelo Atlântico.",
    "Sim",
]


def run(device: str) -> dict:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = BertForMaskedLM.from_pretrained(MODEL).eval().to(device)
    assert next(model.parameters()).dtype == torch.float32
    enc = tok(SENTENCES, return_tensors="pt", padding=True).to(device)
    n_pad = int((enc["attention_mask"] == 0).sum())

    with torch.no_grad(), capture_mlp(model) as cache:
        out = model(**enc, output_hidden_states=True)

    rows = []
    for l in range(cache.n_layers):
        with torch.no_grad():
            y = recompose_layer(model, l, cache.mlp_in[l], cache.mlp_out[l])
        ref = out.hidden_states[l + 1]
        rows.append(
            {
                "camada": l,
                "erro_max": float((y - ref).abs().max()),
                "erro_max_no_pad": float((y - ref)[enc["attention_mask"] == 0].abs().max()),
                "norma_media_m": float(cache.mlp_out[l].norm(dim=-1).mean()),
                "norma_media_y": float(ref.norm(dim=-1).mean()),
            }
        )
    worst = max(r["erro_max"] for r in rows)
    return {
        "modelo": MODEL,
        "device": device,
        "dtype": "float32",
        "torch": torch.__version__,
        "lote": list(enc["input_ids"].shape),
        "posicoes_pad": n_pad,
        "tolerancia": TOL,
        "pior_erro": worst,
        "passou": worst < TOL,
        "camadas": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", nargs="+", default=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    ap.add_argument("--out", default="logs/check_hooks.json")
    args = ap.parse_args()

    results = []
    for dev in args.device:
        r = run(dev)
        results.append(r)
        print(f"\n== {dev} | lote {r['lote']} | {r['posicoes_pad']} posições de [PAD] ==")
        print(f"{'camada':>6} {'erro máx':>12} {'erro máx no PAD':>16} {'|m| médio':>10} {'|y| médio':>10}")
        for c in r["camadas"]:
            print(
                f"{c['camada']:>6} {c['erro_max']:>12.2e} {c['erro_max_no_pad']:>16.2e} "
                f"{c['norma_media_m']:>10.3f} {c['norma_media_y']:>10.3f}"
            )
        print(f"pior erro: {r['pior_erro']:.2e}  (tolerância {TOL:.0e})  ->  {'PASSOU' if r['passou'] else 'FALHOU'}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nsalvo em {args.out}")
    raise SystemExit(0 if all(r["passou"] for r in results) else 1)


if __name__ == "__main__":
    main()
