"""Prepara a pasta que vai para o Hugging Face Hub: pesos, config, exemplos e model card.

Uso: python scripts/export_hub.py --clt runs/base/ckpt [--plt runs/base_plt/ckpt] --out export/hub
NÃO publica nada. Os arquivos grandes entram como hard links (não ocupam disco de novo).
O model card é escrito a partir de docs/data/metrics.json e interventions.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

FILES = ["config.json", "transcoder.safetensors", "examples.safetensors", "feature_freq.safetensors"]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def card(M: dict, I: dict | None, has_plt: bool, repo: str = "<este repositório>") -> str:
    clt = M["modelos"]["CLT"]
    f, base = clt["troca_das_mlps_sem_erro"], M["baseline_media"]
    tokens = f"{clt['tokens_de_treino'] / 1e6:.0f} milhões" if clt["tokens_de_treino"] else "?"
    rows = "\n".join(f"| {r['camada']} | {r['fvu_sem_especiais']:.3f} | {r['fvu']:.3f} | {r['l0']:.1f} | {r['mortas_pct']:.1f}% |" for r in clt["por_camada"])
    plt_line = ""
    if has_plt and "PLT" in M["modelos"]:
        p = M["modelos"]["PLT"]
        pf = p["troca_das_mlps_sem_erro"]
        plt_line = f"| PLT (em `plt/`) | {p['fvu_medio_sem_especiais']:.3f} | {pf['kl']:.3f} | {pf['top1'] * 100:.1f}% | {p['n_parametros'] / 1e6:.0f} M |\n"
    inter = ""
    if I:
        n = sorted(I["resumo"], key=int)[-1]
        s = I["resumo"][n]
        st, sf, se = s["top"], s["a_favor"], s["a_favor_especificas"]
        fq = I["frequentes"]
        inter = (
            f"\n## Intervenções\n\nEm {I['n_frases']} frases, desligar no BERTimbau original as {n} features de maior influência no grafo mudou o logit da palavra prevista em "
            f"{st['delta_logit_media']:+.2f}, em média; as {n} mais a favor da palavra, em {sf['delta_logit_media']:+.2f}. O controle, {n} features sorteadas de força parecida, mudou em {st['pareado_delta_logit_media']:+.2f}. "
            f"{fq['n_features_frequentes']} das {fq['n_features']} features ficam ativas em mais de {fq['limiar'] * 100:.0f}% dos tokens e entram em quase todo grafo; sem elas, as {n} mais a favor mudam o logit em {se['delta_logit_media']:+.2f} "
            f"(queda maior que todos os {I['sorteios_por_frase']} sorteios de força parecida em {se['frases_em_que_caiu_mais_que_todos_os_pareados']} das {I['n_frases']} frases).\n"
        )
    return f"""---
license: mit
language: pt
base_model: neuralmind/bert-base-portuguese-cased
tags: [interpretability, transcoder, cross-layer-transcoder, bertimbau, circuit-tracing]
---

# Cross-layer transcoder para o BERTimbau base

Transcoder treinado sobre as 12 MLPs do [BERTimbau base](https://huggingface.co/neuralmind/bert-base-portuguese-cased), para montar grafos de atribuição com o [bertimbau-circuit-tracer](https://github.com/iamdiegosanches/bertimbau-circuit-tracer). Os pesos do BERTimbau não foram alterados e não estão neste repositório.

```python
from bertimbau_circuits import CircuitTracer

tracer = CircuitTracer.from_pretrained("{repo}")
graph = tracer.attribute("A capital da França é [MASK].", target="Paris")
graph.save_html("paris.html")
```

## O que é

- Cada feature lê a entrada da MLP de uma camada (a saída de `layer.attention`, depois do LayerNorm) e escreve na saída da MLP (`layer.output.dense`) daquela camada e de todas as seguintes.
- {clt['d_features']} features por camada, TopK com k = {clt['k']}, {clt['n_decoders']} decoders, {clt['n_parametros'] / 1e6:.0f} milhões de parâmetros.
- Treinado com {tokens} de tokens da Wikipédia em português (`wikimedia/wikipedia`, `20231101.pt`, CC BY-SA 3.0 e GFDL), com cerca de 15% dos tokens trocados por `[MASK]`.
- Entrada e alvo são divididos por um escalar por camada, guardado junto com os pesos.

## Fidelidade

Medida em documentos de validação que o treino não viu ({M['validacao']['documentos']} documentos, {f['n_mask']} posições de `[MASK]`). Gerado por `scripts/evaluate.py` em {M['gerado_em']}.

| Modelo | FVU médio | KL | Concordância top-1 | Parâmetros |
|---|---|---|---|---|
| CLT (este) | {clt['fvu_medio_sem_especiais']:.3f} | {f['kl']:.3f} | {f['top1'] * 100:.1f}% | {clt['n_parametros'] / 1e6:.0f} M |
{plt_line}| Cada MLP trocada pela sua média | | {base['kl']:.3f} | {base['top1'] * 100:.1f}% | 0 |

KL e concordância: todas as MLPs trocadas ao mesmo tempo, sem nós de erro. O FVU médio deixa de fora `[CLS]` e `[SEP]`.

| Camada | FVU | FVU com `[CLS]` e `[SEP]` | L0 | Features mortas |
|---|---|---|---|---|
{rows}
{inter}
## Limites

- CLTs podem aprender circuitos infiéis ao modelo original: uma feature pode escrever em camadas distantes de um jeito que o modelo não faz. Por isso há um PLT para comparar e intervenções no modelo original.
- O grafo descreve um modelo substituto local (atenção e LayerNorms congelados para a frase), e não o BERTimbau.
- A parte da previsão que passa por nós de erro não está explicada por features.
- Poucas features muito frequentes aparecem em quase todo grafo e respondem por parte do efeito das intervenções.
- As features não têm rótulo automático.

## Créditos e licenças

- BERTimbau: Souza, Nogueira e Lotufo, "BERTimbau: pretrained BERT models for Brazilian Portuguese", BRACIS 2020. Licença MIT.
- Método: grafos de atribuição com cross-layer transcoders (Anthropic, 2025) e a biblioteca [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) (MIT), usada como referência do algoritmo.
- Estes pesos: licença MIT.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clt", required=True)
    ap.add_argument("--plt", default=None)
    ap.add_argument("--out", default="export/hub")
    ap.add_argument("--data", default="docs/data")
    ap.add_argument("--repo", default="<este repositório>", help="nome do repositório no Hub, para o exemplo do model card")
    a = ap.parse_args()
    out = Path(a.out)
    M = json.loads((Path(a.data) / "metrics.json").read_text())
    if M["smoke"]:
        raise SystemExit("docs/data/metrics.json é de SMOKE TEST: não exporto pesos de teste.")
    ip = Path(a.data) / "interventions.json"
    I = json.loads(ip.read_text()) if ip.exists() else None
    if I and I["smoke"]:
        I = None
    for name in FILES:
        src = Path(a.clt) / name
        if src.exists():
            link(src, out / name)
    if a.plt:
        for name in FILES[:2]:
            link(Path(a.plt) / name, out / "plt" / name)
    (out / "README.md").write_text(card(M, I, bool(a.plt), a.repo))
    (out / "metrics.json").write_text(json.dumps(M, indent=2, ensure_ascii=False))
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {total / 1e9:.2f} GB em {sum(1 for f in out.rglob('*') if f.is_file())} arquivos (hard links). Nada foi publicado.")


if __name__ == "__main__":
    main()
