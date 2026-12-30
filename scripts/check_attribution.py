"""Etapa 3: confere a atribuição no BERTimbau real com um transcoder já treinado.

Uso: python scripts/check_attribution.py --ckpt runs/smoke/ckpt [--device cpu]
As três conferências não dependem da qualidade do transcoder: valem para qualquer um.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from bertimbau_circuits import CircuitTracer
from bertimbau_circuits.hooks import capture_mlp
from bertimbau_circuits.replacement import replace_mlps

SENTENCES = [
    ("A capital da França é [MASK].", "Paris"),
    ("Tinha uma pedra no meio do [MASK].", None),
    ("O médico pediu um exame de [MASK] para investigar a dor no peito do paciente.", None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="logs/check_attribution.json")
    args = ap.parse_args()

    tracer = CircuitTracer.from_pretrained(args.ckpt, args.device)
    model, tc, tok = tracer.model, tracer.tc, tracer.tokenizer
    if tracer.smoke:
        print("SMOKE TEST: não é resultado. O transcoder usado aqui é de um treino curto.")
    print(f"transcoder: {tc.cfg.kind}, camadas {tc.cfg.layers}, d_features {tc.cfg.d_features}, k {tc.cfg.k}\n")

    # 1. com os nós de erro, a substituição reproduz os logits originais
    enc = tok([s for s, _ in SENTENCES], return_tensors="pt", padding=True).to(args.device)
    with torch.no_grad():
        with capture_mlp(model, tc.cfg.layers) as cache:
            ref = model(**enc).logits
        h, m = torch.stack(cache.mlp_in, 2), torch.stack(cache.mlp_out, 2)
        err = m - tc(h.flatten(0, 1)).recon.view_as(m)
        with replace_mlps(model, tc, errors=err):
            com = model(**enc).logits
        with replace_mlps(model, tc):
            sem = model(**enc).logits
    real = enc["attention_mask"].bool()
    e_com, e_sem = float((com - ref)[real].abs().max()), float((sem - ref)[real].abs().max())
    print(f"1. logits com nós de erro:  erro máx {e_com:.2e}  (limite 1e-4)  -> {'PASSOU' if e_com < 1e-4 else 'FALHOU'}")
    print(f"   logits sem nós de erro:  diferença máx {e_sem:.2e}  (esperado: diferente de zero)\n")

    # 2 e 3. soma das arestas + biases = pré-ativação (todas as features) e = projeção de saída
    rows, ok = [], e_com < 1e-4
    for text, target in SENTENCES:
        for dtype in (torch.float64, torch.float32):
            t0 = time.time()
            g = tracer.attribute(text, target, dtype=dtype)
            ce = g.completeness_error()
            s = g.leaf_summary()
            row = {
                "texto": text,
                "alvo": g.target,
                "prob_alvo": g.target_prob,
                "dtype": str(dtype).replace("torch.", ""),
                "features_ativas": g.n_feat,
                "erro_rel_max_features": float(ce[:-1].max()),
                "erro_rel_saida": float(ce[-1]),
                "erro_rel_soma_folhas": s["erro_relativo_da_soma"],
                "influencia_erros": s["influencia_erros"],
                "influencia_tokens": s["influencia_tokens"],
                "influencia_bias": s["influencia_bias"],
                "segundos": time.time() - t0,
            }
            rows.append(row)
            if dtype == torch.float64:
                ok &= row["erro_rel_max_features"] < 1e-3 and row["erro_rel_saida"] < 1e-3
            print(
                f"{row['dtype']:8} | {text[:44]:44} -> {g.target:10} p={g.target_prob:.3f} | {g.n_feat:5} features | "
                f"erro rel. máx: features {row['erro_rel_max_features']:.1e}, saída {row['erro_rel_saida']:.1e}, "
                f"folhas {row['erro_rel_soma_folhas']:.1e} | influência dos erros {row['influencia_erros']:.2f} | {row['segundos']:.1f}s"
            )
    print(f"\n2 e 3. fechamento em float64 (limite 1e-3) -> {'PASSOU' if ok else 'FALHOU'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"smoke": tracer.smoke, "logits_com_erro": e_com, "logits_sem_erro": e_sem, "frases": rows, "passou": ok}, indent=2, ensure_ascii=False))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
