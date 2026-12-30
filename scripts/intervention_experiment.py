"""Etapa 5: desligar features apontadas pelo grafo contra desligar features sorteadas.

Uso: python scripts/intervention_experiment.py --ckpt runs/base/ckpt --out docs/data/interventions.json

Para cada frase, monta o grafo e zera N features no MODELO ORIGINAL, medindo a variação do
logit da palavra prevista. O resultado é gravado seja qual for.

Seleções (o que se desliga):
  top                  as N de maior influência (sem sinal: podem ser a favor ou contra a palavra);
  a_favor              as N de maior contribuição COM sinal a favor da palavra;
  top_especificas      como "top", mas sem as features frequentes;
  a_favor_especificas  como "a_favor", mas sem as features frequentes.
Uma feature é "frequente" quando fica ativa em mais de --freq-max dos tokens do corpus
(scripts/feature_frequency.py). Elas são poucas, aparecem em quase todo grafo e podem responder
pelo efeito sem dizer nada sobre a frase.

Controles (com o que se compara), cada um repetido R vezes:
  sorteio   N features ativas sorteadas ao acaso. É um controle fraco: a maioria das features
            ativas escreve pouco, então quase não muda nada.
  pareado   para cada feature desligada, sorteia uma de FORÇA parecida (ativação × norma do
            decoder, somada nas camadas de escrita) entre as --match-k mais próximas.

Histórico: "a_favor" entrou depois de um ensaio com checkpoint parcial; as seleções sem features
frequentes e o controle pareado entraram depois de uma revisão dos primeiros resultados com o CLT
final, que mostrou uma feature genérica (camada 0) no topo de quase todas as frases.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from bertimbau_circuits import CircuitTracer

SELECTIONS = ["top", "a_favor", "top_especificas", "a_favor_especificas"]


def key(g, j: int) -> tuple[int, int, int]:
    return int(g.feat_layer[j]), int(g.feat_pos[j]), int(g.feat_idx[j])


def effect(tracer, text: str, g, feats: list[int]) -> dict:
    r = tracer.intervene(text, {key(g, j): 0.0 for j in feats})
    before, after = r.prob(g.target_id)
    return {"delta_logit": r.logit_diff(g.target_id), "prob_antes": before, "prob_depois": after, "kl": r.kl(), "previsao_depois": r.after[0][0], "top_depois": r.after[:5]}


def draw_stats(draws: list[dict], target: str) -> dict:
    d = torch.tensor([x["delta_logit"] for x in draws])
    p = torch.tensor([x["prob_depois"] for x in draws])
    return {"delta_logit_media": float(d.mean()), "delta_logit_dp": float(d.std()), "delta_logit_min": float(d.min()), "prob_depois_media": float(p.mean()), "mudou_previsao_frac": sum(x["previsao_depois"] != target for x in draws) / len(draws)}


def matched_draw(sel: list[int], pool: list[int], strength: torch.Tensor, k: int, gen: torch.Generator) -> list[int]:
    """Para cada feature de ``sel``, sorteia uma de força parecida no ``pool``, sem repetir."""
    logs = strength.clamp_min(1e-9).log()
    free, out = set(pool), []
    for j in sel:
        cand = sorted(free, key=lambda q: abs(float(logs[q] - logs[j])))[:k]
        if not cand:
            break
        pick = cand[int(torch.randint(len(cand), (1,), generator=gen))]
        out.append(pick)
        free.discard(pick)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sentences", default="configs/sentences.yaml")
    ap.add_argument("--out", default="docs/data/interventions.json")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 10], help="quantas features desligar")
    ap.add_argument("--draws", type=int, default=20, help="sorteios de cada controle por frase")
    ap.add_argument("--freq-max", type=float, default=0.10, help="acima desta fração de tokens ativos, a feature conta como frequente")
    ap.add_argument("--match-k", type=int, default=10, help="vizinhas de força mais próxima entre as quais o controle pareado sorteia")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    spec = yaml.safe_load(Path(a.sentences).read_text())
    seed = int(spec.get("seed", 0))
    tracer = CircuitTracer.from_pretrained(a.ckpt, a.device)
    freq_file = Path(a.ckpt) / "feature_freq.safetensors"
    if not freq_file.exists():
        sys.exit(f"Falta {freq_file}. Rode antes: python scripts/feature_frequency.py --ckpt {a.ckpt}")
    freq = load_file(str(freq_file))["freq"]  # [camadas do transcoder, features]
    layer_row = {l: i for i, l in enumerate(tracer.tc.cfg.layers)}
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for text in spec["experimento"]:
        g = tracer.attribute(text)
        infl = g.influence()[g.sl_feat]
        contrib = g.contributions()[g.sl_feat]
        strength = g.write_norms.sum(1).float()
        f_freq = torch.tensor([float(freq[layer_row[int(g.feat_layer[j])], int(g.feat_idx[j])]) for j in range(g.n_feat)])
        frequent = f_freq > a.freq_max
        specific = [j for j in range(g.n_feat) if not frequent[j]]
        by_infl = [int(j) for j in infl.argsort(descending=True)]
        by_favor = [int(j) for j in contrib.argsort(descending=True) if contrib[j] > 0]
        infl_freq_share = float(infl[frequent].sum() / infl.sum())
        row = {
            "texto": text, "alvo": g.target, "prob_alvo": g.target_prob, "features_ativas": g.n_feat, "influencia_erros": g.leaf_summary()["influencia_erros"],
            "features_frequentes_ativas": int(frequent.sum()), "fracao_da_influencia_em_frequentes": infl_freq_share, "por_n": {},
        }
        for n in a.n:
            picks = {
                "top": by_infl[:n],
                "a_favor": by_favor[:n],
                "top_especificas": [j for j in by_infl if not frequent[j]][:n],
                "a_favor_especificas": [j for j in by_favor if not frequent[j]][:n],
            }
            cell = {}
            for name in SELECTIONS:
                sel = picks[name]
                res = effect(tracer, text, g, sel)
                base_pool = specific if name.endswith("especificas") else list(range(g.n_feat))
                pool = [j for j in base_pool if j not in set(sel)]
                uni, mat, ratio = [], [], []
                for _ in range(a.draws):
                    perm = torch.randperm(len(pool), generator=gen)[: len(sel)]
                    uni.append(effect(tracer, text, g, [pool[int(i)] for i in perm]))
                    m = matched_draw(sel, pool, strength, a.match_k, gen)
                    mat.append(effect(tracer, text, g, m))
                    ratio.append(float(strength[m].sum() / strength[sel].sum()))
                res["features"] = [{"camada": key(g, j)[0], "pos": key(g, j)[1], "token": g.tokens[key(g, j)[1]], "feature": key(g, j)[2], "influencia": float(infl[j]), "contribuicao": float(contrib[j]), "forca": float(strength[j]), "frequencia": float(f_freq[j])} for j in sel]
                res["n_frequentes"] = int(sum(bool(frequent[j]) for j in sel))
                res["sorteio"] = draw_stats(uni, g.target)
                res["pareado"] = draw_stats(mat, g.target)
                res["pareado"]["razao_de_forca_media"] = sum(ratio) / len(ratio)
                res["caiu_mais_que_todos_os_sorteios"] = bool(res["delta_logit"] < res["sorteio"]["delta_logit_min"])
                res["caiu_mais_que_todos_os_pareados"] = bool(res["delta_logit"] < res["pareado"]["delta_logit_min"])
                cell[name] = res
            # nomes antigos, usados pelo site e pelo README
            cell["sorteio"] = cell["top"]["sorteio"]
            cell["features_top"] = cell["top"]["features"]
            cell["top_maior_que_todos_os_sorteios"] = cell["top"]["caiu_mais_que_todos_os_sorteios"]
            row["por_n"][str(n)] = cell
        rows.append(row)
        c = row["por_n"][str(a.n[-1])]
        print(f"{text[:40]:40} -> {g.target:9} | top {c['top']['delta_logit']:+.2f} (freq. {c['top']['n_frequentes']}) | a favor {c['a_favor']['delta_logit']:+.2f} | top espec. {c['top_especificas']['delta_logit']:+.2f} | a favor espec. {c['a_favor_especificas']['delta_logit']:+.2f} | sorteio {c['top']['sorteio']['delta_logit_media']:+.2f} | pareado {c['top']['pareado']['delta_logit_media']:+.2f}", flush=True)

    summary = {}
    N = len(rows)
    for n in a.n:
        s = {}
        for name in SELECTIONS:
            cells = [r["por_n"][str(n)][name] for r in rows]
            d = torch.tensor([c["delta_logit"] for c in cells])
            s[name] = {
                "delta_logit_media": float(d.mean()),
                "frases_em_que_o_logit_caiu": int((d < 0).sum()),
                "prob_depois_media": float(torch.tensor([c["prob_depois"] for c in cells]).mean()),
                "frases_em_que_a_previsao_mudou": sum(c["previsao_depois"] != r["alvo"] for c, r in zip(cells, rows)),
                "frequentes_por_frase_media": sum(c["n_frequentes"] for c in cells) / N,
                "sorteio_delta_logit_media": sum(c["sorteio"]["delta_logit_media"] for c in cells) / N,
                "pareado_delta_logit_media": sum(c["pareado"]["delta_logit_media"] for c in cells) / N,
                "pareado_prob_depois_media": sum(c["pareado"]["prob_depois_media"] for c in cells) / N,
                "pareado_razao_de_forca_media": sum(c["pareado"]["razao_de_forca_media"] for c in cells) / N,
                "frases_em_que_caiu_mais_que_todos_os_sorteios": sum(c["caiu_mais_que_todos_os_sorteios"] for c in cells),
                "frases_em_que_caiu_mais_que_todos_os_pareados": sum(c["caiu_mais_que_todos_os_pareados"] for c in cells),
                "frases_em_que_caiu_mais_que_a_media_dos_pareados": sum(c["delta_logit"] < c["pareado"]["delta_logit_media"] for c in cells),
            }
        t, f = s["top"], s["a_favor"]
        s.update({  # nomes antigos
            "delta_logit_top_media": t["delta_logit_media"], "delta_logit_sorteio_media": t["sorteio_delta_logit_media"],
            "frases_em_que_top_caiu_mais_que_todos_os_sorteios": t["frases_em_que_caiu_mais_que_todos_os_sorteios"],
            "frases_em_que_a_previsao_mudou_top": t["frases_em_que_a_previsao_mudou"], "frases_em_que_top_derrubou_o_logit": t["frases_em_que_o_logit_caiu"],
            "delta_logit_a_favor_media": f["delta_logit_media"], "frases_em_que_a_favor_derrubou_o_logit": f["frases_em_que_o_logit_caiu"],
            "frases_em_que_a_favor_caiu_mais_que_todos_os_sorteios": f["frases_em_que_caiu_mais_que_todos_os_sorteios"],
            "frases_em_que_a_previsao_mudou_a_favor": f["frases_em_que_a_previsao_mudou"], "prob_depois_a_favor_media": f["prob_depois_media"],
            "prob_antes_media": float(torch.tensor([r["por_n"][str(n)]["top"]["prob_antes"] for r in rows]).mean()),
            "prob_depois_top_media": t["prob_depois_media"],
            "prob_depois_sorteio_media": sum(r["por_n"][str(n)]["top"]["sorteio"]["prob_depois_media"] for r in rows) / N,
        })
        summary[str(n)] = s
    frequentes = {
        "limiar": a.freq_max, "tokens_medidos": int(load_file(str(freq_file)) and __import__("safetensors").safe_open(str(freq_file), "pt").metadata()["tokens"]),
        "n_features_frequentes": int((freq > a.freq_max).sum()), "n_features": int(freq.numel()),
        "fracao_da_influencia_media": sum(r["fracao_da_influencia_em_frequentes"] for r in rows) / N,
        "ativas_por_frase_media": sum(r["features_frequentes_ativas"] for r in rows) / N,
    }
    out = {"gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "comando": " ".join(sys.argv), "seed": seed, "checkpoint": a.ckpt, "smoke": tracer.smoke, "n_frases": N, "sorteios_por_frase": a.draws, "vizinhas_do_pareado": a.match_k, "frequentes": frequentes, "resumo": summary, "frases": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    show = {k: v for k, v in summary[str(a.n[-1])].items() if k in SELECTIONS}
    print(("SMOKE TEST: não é resultado.\n" if tracer.smoke else "") + json.dumps({"frequentes": frequentes, "resumo": show}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
