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
        f"**Intervenções** (`scripts/intervention_experiment.py`, seed {I['seed']}, {I['n_frases']} frases, {I['sorteios_por_frase']} sorteios por frase):",
        "",
        f"| Desligando {n} features no modelo original | Variação média do logit | Probabilidade média depois |",
        "|---|---|---|",
        f"| As {n} de maior influência no grafo | {s['delta_logit_top_media']:+.2f} | {s['prob_depois_top_media'] * 100:.1f}% |",
        f"| As {n} que o grafo aponta como mais a favor da palavra | {s['delta_logit_a_favor_media']:+.2f} | {s['prob_depois_a_favor_media'] * 100:.1f}% |",
        f"| {n} features ativas sorteadas | {s['delta_logit_sorteio_media']:+.2f} | {s['prob_depois_sorteio_media'] * 100:.1f}% |",
        "",
        f"Antes da intervenção, a probabilidade média da palavra prevista era {s['prob_antes_media'] * 100:.1f}%. Em {s['frases_em_que_top_caiu_mais_que_todos_os_sorteios']} das {I['n_frases']} frases, desligar as {n} mais influentes derrubou o logit mais do que todos os sorteios; em {s['frases_em_que_a_previsao_mudou_top']}, a palavra prevista mudou. A influência não tem sinal: desligar as {n} mais influentes baixou o logit em {s['frases_em_que_top_derrubou_o_logit']} frases e subiu nas demais; desligar as {n} mais a favor baixou em {s['frases_em_que_a_favor_derrubou_o_logit']}. As frases em que isso não aconteceu estão no site, na seção “Quanto confiar”.",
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
