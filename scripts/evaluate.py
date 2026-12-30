"""Etapa 4: tabela de fidelidade do transcoder, gerada a partir dos checkpoints.

Uso:
    python scripts/evaluate.py --clt runs/base/ckpt --plt runs/base_plt/ckpt --out docs/data/metrics.json

Mede, na validação (documentos que o treino nunca viu):
  - FVU, L0 e % de features mortas por camada;
  - KL e concordância top-1 nos [MASK], trocando todas as MLPs juntas, SEM nós de erro;
  - o mesmo para o baseline de trocar cada MLP pela sua média.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from bertimbau_circuits.data import mlp_activations
from bertimbau_circuits.replacement import replace_mlps
from bertimbau_circuits.train import TrainConfig, evaluate, load_bert, wiki_batch_source
from bertimbau_circuits.transcoder import Transcoder


@torch.no_grad()
def mlp_means(model, layers, batches, device) -> torch.Tensor:
    total, n = None, 0
    for ids, attn in batches:
        _h, m = mlp_activations(model, layers, ids, attn, device)
        total = m.double().sum(0) if total is None else total + m.double().sum(0)
        n += m.shape[0]
    return (total / n).float()


@torch.no_grad()
def mask_fidelity(model, batches, mask_id, device, ctx) -> dict:
    """KL(original || trocado) e concordância top-1, só nas posições de [MASK]."""
    kl_sum, agree, n, correct_like = 0.0, 0, 0, 0.0
    for ids, attn in batches:
        ids, attn = ids.to(device), attn.to(device)
        at = ids == mask_id
        if not bool(at.any()):
            continue
        ref = model(input_ids=ids, attention_mask=attn).logits[at].log_softmax(-1)
        with ctx():
            new = model(input_ids=ids, attention_mask=attn).logits[at].log_softmax(-1)
        kl_sum += float((ref.exp() * (ref - new)).sum())
        agree += int((ref.argmax(-1) == new.argmax(-1)).sum())
        correct_like += float(new.exp().gather(1, ref.argmax(-1, keepdim=True)).sum())
        n += int(at.sum())
    return {"kl": kl_sum / n, "top1": agree / n, "prob_media_da_previsao_original": correct_like / n, "n_mask": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clt", required=True)
    ap.add_argument("--plt", default=None)
    ap.add_argument("--out", default="docs/data/metrics.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-val-docs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = {"CLT": Path(args.clt)}
    if args.plt:
        runs["PLT"] = Path(args.plt)
    first = Transcoder.from_pretrained(runs["CLT"], args.device)
    model, tok = load_bert(first.cfg.model_name, args.device)
    cfg = TrainConfig(layers=first.cfg.layers, n_val_docs=args.n_val_docs, seed=args.seed)
    batches = list(wiki_batch_source(cfg, tok)("val", 0))
    means = mlp_means(model, first.cfg.layers, batches, args.device)

    result = {
        "gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comando": " ".join(sys.argv),
        "seed": args.seed,
        "validacao": {"documentos": args.n_val_docs, "seq_len": cfg.seq_len, "mask_prob": cfg.mask_prob},
        "modelos": {},
    }
    for name, path in runs.items():
        tc = first if name == "CLT" else Transcoder.from_pretrained(path, args.device)
        assert tc.cfg.kind == name, f"{path} é um {tc.cfg.kind}, não um {name}."
        rows = evaluate(tc, model, batches, args.device, special_ids=(tok.cls_token_id, tok.sep_token_id))
        run_json = path.parent / "run.json"
        state = torch.load(path / "train_state.pt", map_location="cpu", weights_only=True) if (path / "train_state.pt").exists() else {}
        result["modelos"][name] = {
            "checkpoint": str(path),
            "smoke": tc.cfg.smoke,
            "d_features": tc.cfg.d_features,
            "k": tc.cfg.k,
            "n_decoders": tc.n_decoders(),
            "n_parametros": tc.n_params(),
            "tokens_de_treino": state.get("tokens"),
            "config_treino": json.loads(run_json.read_text())["config"] if run_json.exists() else None,
            "por_camada": rows[:-1],
            "fvu_medio": sum(r["fvu"] for r in rows[:-1]) / len(rows[:-1]),
            "fvu_medio_sem_especiais": sum(r["fvu_sem_especiais"] for r in rows[:-1]) / len(rows[:-1]),
            **rows[-1],
            "troca_das_mlps_sem_erro": mask_fidelity(model, batches, tok.mask_token_id, args.device, lambda tc=tc: replace_mlps(model, tc)),
        }
        del state
    result["baseline_media"] = mask_fidelity(
        model, batches, tok.mask_token_id, args.device, lambda: replace_mlps(model, first, mean=means)
    )
    smoke = any(m["smoke"] for m in result["modelos"].values())
    result["smoke"] = smoke

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    # tabela em Markdown, ao lado do JSON
    lines = []
    if smoke:
        lines.append("**SMOKE TEST: não é resultado.**\n")
    names = list(result["modelos"])
    lines.append("| Camada | " + " | ".join(f"FVU {n} | FVU {n}, todos os tokens | L0 {n} | Mortas % {n}" for n in names) + " |")
    lines.append("|---|" + "---|" * (4 * len(names)))
    for i, layer in enumerate(first.cfg.layers):
        cells = []
        for n in names:
            r = result["modelos"][n]["por_camada"][i]
            cells.append(f"{r['fvu_sem_especiais']:.3f} | {r['fvu']:.3f} | {r['l0']:.1f} | {r['mortas_pct']:.1f}")
        lines.append(f"| {layer} | " + " | ".join(cells) + " |")
    lines.append("\nA coluna FVU deixa de fora `[CLS]` e `[SEP]`; a coluna seguinte conta todos os tokens. Nesses dois tokens a saída das MLPs tem norma muito maior e domina a variância total.\n")
    lines.append("| Troca de todas as MLPs, sem nós de erro | KL | Concordância top-1 | Parâmetros | Tokens de treino |")
    lines.append("|---|---|---|---|---|")
    for n in names:
        m = result["modelos"][n]
        f = m["troca_das_mlps_sem_erro"]
        tokens = f"{m['tokens_de_treino'] / 1e6:.1f} M" if m["tokens_de_treino"] else "?"
        lines.append(f"| {n} (d_features {m['d_features']}, k {m['k']}) | {f['kl']:.3f} | {f['top1'] * 100:.1f}% | {m['n_parametros'] / 1e6:.0f} M | {tokens} |")
    b = result["baseline_media"]
    lines.append(f"| Baseline: cada MLP trocada pela sua média | {b['kl']:.3f} | {b['top1'] * 100:.1f}% | 0 | 0 |")
    if len(names) == 2:
        a, p = result["modelos"]["CLT"]["n_parametros"], result["modelos"]["PLT"]["n_parametros"]
        lines.append(f"\nO CLT tem {a / p:.1f} vezes mais parâmetros que o PLT ({a / 1e6:.0f} M contra {p / 1e6:.0f} M): a comparação fixa `d_features`, `k` e tokens de treino, não o tamanho.")
    lines.append(f"\nMedido em {b['n_mask']} posições de `[MASK]` de {args.n_val_docs} documentos de validação.")
    table = "\n".join(lines)
    out.with_suffix(".md").write_text(table + "\n")
    print(table)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
