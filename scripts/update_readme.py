"""Escreve no README os blocos de métricas e de pesos, a partir dos JSON de docs/data/.

Uso: python scripts/update_readme.py [--hub-repo usuario/nome]
Recusa dados de smoke test.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def block(text: str, name: str, body: str) -> str:
    return re.sub(rf"(<!-- {name}:INICIO -->).*?(<!-- {name}:FIM -->)", lambda m: f"{m.group(1)}\n{body.strip()}\n{m.group(2)}", text, flags=re.S)


def metrics(M: dict, I: dict, G: dict) -> str:
    md = (ROOT / "docs/data/metrics.md").read_text().strip()
    n = sorted(I["resumo"], key=int)[-1]
    s = I["resumo"][n]
    errs = sorted(r["influencia_erros"] for r in I["frases"])
    med = errs[len(errs) // 2] if len(errs) % 2 else (errs[len(errs) // 2 - 1] + errs[len(errs) // 2]) / 2
    FQ = I["frequentes"]
    cov = [f["resumo"]["cobertura_nos"] for f in G["frases"]]
    clt = M["modelos"]["CLT"]
    cfg = clt.get("config_treino") or {}
    out = [
        '<p align="center"><picture>',
        '  <source media="(prefers-color-scheme: dark)" srcset="assets/metricas-escuro.png">',
        '  <img src="assets/metricas-claro.png" alt="Dois gráficos. À esquerda, a variância não explicada (FVU) por camada, do CLT e do PLT. À direita, a concordância top-1 nos [MASK] ao trocar todas as MLPs pelo CLT, pelo PLT e pela média." width="900">',
        "</picture></p>",
        '<p align="center"><em>FVU por camada e concordância top-1, CLT contra PLT.</em></p>',
        "",
        f"**Reconstrução e fidelidade** (`scripts/evaluate.py`, {M['gerado_em']}; treino com seed {cfg.get('seed', '?')}, lr {cfg.get('lr', '?')}, lote de {cfg.get('batch_tokens', '?')} tokens):",
        "",
        md,
        "",
        f"**Intervenções** (`scripts/intervention_experiment.py`, seed {I['seed']}, {I['n_frases']} frases, {I['sorteios_por_frase']} sorteios por frase e por controle). Variação média do logit da palavra prevista ao desligar {n} features no modelo original:",
        "",
        "| O que se desliga | Variação média do logit | Probabilidade média depois | Frases em que o logit caiu | Caiu mais que todos os sorteios de força parecida |",
        "|---|---|---|---|---|",
        *[f"| {label} | {s[k]['delta_logit_media']:+.2f} | {s[k]['prob_depois_media'] * 100:.1f}% | {s[k]['frases_em_que_o_logit_caiu']} de {I['n_frases']} | {s[k]['frases_em_que_caiu_mais_que_todos_os_pareados']} de {I['n_frases']} |" for k, label in (
            ("top", f"As {n} de maior influência (sem sinal)"), ("a_favor", f"As {n} mais a favor da palavra"),
            ("top_especificas", f"As {n} de maior influência, fora as features frequentes"), ("a_favor_especificas", f"As {n} mais a favor, fora as features frequentes"))],
        f"| Controle: {n} sorteadas de força parecida | {s['top']['pareado_delta_logit_media']:+.2f} | {s['top']['pareado_prob_depois_media'] * 100:.1f}% | | |",
        f"| Controle: {n} sorteadas ao acaso | {s['top']['sorteio_delta_logit_media']:+.2f} | {s['prob_depois_sorteio_media'] * 100:.1f}% | | |",
        "",
        f"Antes da intervenção, a probabilidade média da palavra prevista era {s['prob_antes_media'] * 100:.1f}%. Três cuidados na leitura:",
        "",
        f"- **A influência não tem sinal.** Entre as {n} mais influentes há features que empurram contra a palavra; por isso o logit só caiu em {s['top']['frases_em_que_o_logit_caiu']} das {I['n_frases']} frases. As frases em que o teste falhou estão no site, na seção “Quanto confiar”.",
        f"- **Features frequentes.** {FQ['n_features_frequentes']} das {FQ['n_features']} features ficam ativas em mais de {FQ['limiar'] * 100:.0f}% dos tokens (medido em {FQ['tokens_medidos'] / 1e6:.1f} milhões de tokens por `scripts/feature_frequency.py`). Em média, {s['top']['frequentes_por_frase_media']:.1f} das {n} mais influentes de cada frase são dessas, e elas concentram {FQ['fracao_da_influencia_media'] * 100:.0f}% da influência das features. Sem elas o efeito diminui, mas continua bem acima do controle.",
        f"- **Controle.** Sortear features ao acaso é um controle fraco, porque a maioria escreve pouco. O controle de força parecida sorteia, para cada feature desligada, uma entre as {I['vizinhas_do_pareado']} de ativação × norma do decoder mais próxima (em média, {s['top']['pareado_razao_de_forca_media'] * 100:.0f}% da força das desligadas).",
        "",
        f"**Quanto do grafo aparece no desenho:** nas {len(G['frases'])} frases de demonstração, os nós desenhados cobrem de {min(cov) * 100:.0f}% a {max(cov) * 100:.0f}% da influência das features e dos erros (teto de {G['frases'][0]['resumo']['teto_nos']} nós).",
        "",
        f"**Nós de erro:** nas mesmas {I['n_frases']} frases, a fração da influência sobre a previsão que passa por nós de erro vai de {errs[0] * 100:.0f}% a {errs[-1] * 100:.0f}%, com mediana de {med * 100:.0f}%. Essa parte do grafo não está explicada por features.",
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-repo", default=None)
    a = ap.parse_args()
    G, I, M = (json.loads((ROOT / f"docs/data/{n}.json").read_text()) for n in ("graphs", "interventions", "metrics"))
    if G["smoke"] or I["smoke"] or M["smoke"]:
        raise SystemExit("Os dados em docs/data/ são de SMOKE TEST: não vão para o README.")
    readme = (ROOT / "README.md").read_text()
    readme = block(readme, "METRICAS", metrics(M, I, G))
    if a.hub_repo:
        pesos = f"**Pesos prontos:** [`{a.hub_repo}`](https://huggingface.co/{a.hub_repo}) no Hugging Face Hub. Use `CircuitTracer.from_pretrained(\"{a.hub_repo}\")`."
    else:
        pesos = "**Pesos:** ainda não publicados no Hugging Face Hub. Por enquanto, treine com `bash scripts/train_all.sh` e passe a pasta `runs/base/ckpt` para `CircuitTracer.from_pretrained`. A pasta pronta para publicação, com model card, sai de `python scripts/export_hub.py --clt runs/base/ckpt --plt runs/base_plt/ckpt`."
    readme = block(readme, "PESOS", pesos)
    (ROOT / "README.md").write_text(readme)
    print("README.md atualizado.")


if __name__ == "__main__":
    main()
