"""Etapa 5: desligar as features mais influentes contra desligar features ativas sorteadas.

Uso: python scripts/intervention_experiment.py --ckpt runs/base/ckpt --out docs/data/interventions.json

Para cada frase: monta o grafo, zera as N features de maior influência no MODELO ORIGINAL e
mede a queda do logit da palavra prevista. O controle zera N features ativas sorteadas da
mesma frase, repetido R vezes. O resultado é gravado seja qual for.

Segunda seleção ("a_favor"): as N features com maior contribuição COM sinal a favor da palavra.
A influência usada na primeira seleção não tem sinal e mistura features a favor e contra; esta
segunda testa se o sinal que o grafo dá prevê o sentido da mudança. Ela foi acrescentada depois
de um ensaio com um checkpoint parcial (que não é resultado) e antes de rodar com o CLT final.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

from bertimbau_circuits import CircuitTracer


def key(g, j: int) -> tuple[int, int, int]:
    return int(g.feat_layer[j]), int(g.feat_pos[j]), int(g.feat_idx[j])


def effect(tracer, text: str, keys: list, target_id: int) -> dict:
    r = tracer.intervene(text, {k: 0.0 for k in keys})
    before, after = r.prob(target_id)
    return {"delta_logit": r.logit_diff(target_id), "prob_antes": before, "prob_depois": after, "kl": r.kl(), "previsao_depois": r.after[0][0], "top_depois": r.after[:5]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sentences", default="configs/sentences.yaml")
    ap.add_argument("--out", default="docs/data/interventions.json")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 10], help="quantas features desligar")
    ap.add_argument("--draws", type=int, default=20, help="sorteios do controle por frase")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    spec = yaml.safe_load(Path(a.sentences).read_text())
    seed = int(spec.get("seed", 0))
    tracer = CircuitTracer.from_pretrained(a.ckpt, a.device)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for text in spec["experimento"]:
        g = tracer.attribute(text)
        infl = g.influence()[g.sl_feat]
        order = infl.argsort(descending=True)
        contrib = g.contributions()[g.sl_feat]
        order_favor = contrib.argsort(descending=True)
        row = {"texto": text, "alvo": g.target, "prob_alvo": g.target_prob, "features_ativas": g.n_feat, "influencia_erros": g.leaf_summary()["influencia_erros"], "por_n": {}}
        for n in a.n:
            top = [int(j) for j in order[:n]]
            top_res = effect(tracer, text, [key(g, j) for j in top], g.target_id)
            favor = [int(j) for j in order_favor[:n] if contrib[j] > 0]
            favor_res = effect(tracer, text, [key(g, j) for j in favor], g.target_id)
            pool = torch.tensor([j for j in range(g.n_feat) if j not in set(top)])
            draws = []
            for _ in range(a.draws):
                pick = pool[torch.randperm(len(pool), generator=gen)[:n]]
                draws.append(effect(tracer, text, [key(g, int(j)) for j in pick], g.target_id))
            d = torch.tensor([x["delta_logit"] for x in draws])
            p = torch.tensor([x["prob_depois"] for x in draws])
            row["por_n"][str(n)] = {
                "features_top": [{"camada": k[0], "pos": k[1], "token": g.tokens[k[1]], "feature": k[2], "influencia": float(infl[j]), "contribuicao": float(contrib[j])} for j, k in ((j, key(g, j)) for j in top)],
                "top": top_res,
                "a_favor": favor_res,
                "features_a_favor": [{"camada": k[0], "pos": k[1], "token": g.tokens[k[1]], "feature": k[2], "contribuicao": float(contrib[j])} for j, k in ((j, key(g, j)) for j in favor)],
                "a_favor_maior_que_todos_os_sorteios": bool(favor_res["delta_logit"] < d.min()),
                "sorteio": {"delta_logit_media": float(d.mean()), "delta_logit_dp": float(d.std()), "delta_logit_min": float(d.min()), "prob_depois_media": float(p.mean()), "mudou_previsao_frac": sum(x["previsao_depois"] != g.target for x in draws) / len(draws)},
                "top_maior_que_todos_os_sorteios": bool(top_res["delta_logit"] < d.min()),
            }
        rows.append(row)
        r10 = row["por_n"][str(a.n[-1])]
        print(f"{text[:46]:46} -> {g.target:10} | top-{a.n[-1]}: Δlogit {r10['top']['delta_logit']:+.2f}, p {r10['top']['prob_antes']:.2f}->{r10['top']['prob_depois']:.2f} | a favor: Δlogit {r10['a_favor']['delta_logit']:+.2f} | sorteio: Δlogit {r10['sorteio']['delta_logit_media']:+.2f} ± {r10['sorteio']['delta_logit_dp']:.2f}", flush=True)

    summary = {}
    for n in a.n:
        t = torch.tensor([r["por_n"][str(n)]["top"]["delta_logit"] for r in rows])
        c = torch.tensor([r["por_n"][str(n)]["sorteio"]["delta_logit_media"] for r in rows])
        f = torch.tensor([r["por_n"][str(n)]["a_favor"]["delta_logit"] for r in rows])
        summary[str(n)] = {
            "delta_logit_top_media": float(t.mean()),
            "delta_logit_sorteio_media": float(c.mean()),
            "frases_em_que_top_caiu_mais_que_a_media_do_sorteio": int((t < c).sum()),
            "frases_em_que_top_caiu_mais_que_todos_os_sorteios": sum(r["por_n"][str(n)]["top_maior_que_todos_os_sorteios"] for r in rows),
            "frases_em_que_a_previsao_mudou_top": sum(r["por_n"][str(n)]["top"]["previsao_depois"] != r["alvo"] for r in rows),
            "delta_logit_a_favor_media": float(f.mean()),
            "frases_em_que_a_favor_derrubou_o_logit": int((f < 0).sum()),
            "frases_em_que_top_derrubou_o_logit": int((t < 0).sum()),
            "frases_em_que_a_favor_caiu_mais_que_todos_os_sorteios": sum(r["por_n"][str(n)]["a_favor_maior_que_todos_os_sorteios"] for r in rows),
            "frases_em_que_a_previsao_mudou_a_favor": sum(r["por_n"][str(n)]["a_favor"]["previsao_depois"] != r["alvo"] for r in rows),
            "prob_depois_a_favor_media": float(torch.tensor([r["por_n"][str(n)]["a_favor"]["prob_depois"] for r in rows]).mean()),
            "prob_antes_media": float(torch.tensor([r["por_n"][str(n)]["top"]["prob_antes"] for r in rows]).mean()),
            "prob_depois_top_media": float(torch.tensor([r["por_n"][str(n)]["top"]["prob_depois"] for r in rows]).mean()),
            "prob_depois_sorteio_media": float(torch.tensor([r["por_n"][str(n)]["sorteio"]["prob_depois_media"] for r in rows]).mean()),
        }
    out = {"gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "comando": " ".join(sys.argv), "seed": seed, "checkpoint": a.ckpt, "smoke": tracer.smoke, "n_frases": len(rows), "sorteios_por_frase": a.draws, "resumo": summary, "frases": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(("SMOKE TEST: não é resultado.\n" if tracer.smoke else "") + json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
