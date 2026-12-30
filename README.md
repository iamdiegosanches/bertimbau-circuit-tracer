<p align="center">
  <img src="assets/hero.gif" alt="Animação do modo construção: a frase “A capital da França é [MASK].” é dividida em tokens, as camadas 0 a 11 acendem uma a uma com suas features, o [MASK] é preenchido com a palavra prevista e a poda deixa só o circuito final." width="800">
</p>
<p align="center"><em>O grafo de uma previsão do BERTimbau sendo montado, camada por camada.</em></p>

# bertimbau-circuit-tracer

**Mostra de onde vem a palavra que o BERTimbau coloca no `[MASK]`:** troca as 12 MLPs do modelo por features esparsas (um *cross-layer transcoder*) e desenha, para uma frase, o caminho dos tokens até a previsão.

[Site do projeto](https://iamdiegosanches.github.io/bertimbau-circuit-tracer/) · [Abrir no Colab](https://colab.research.google.com/github/iamdiegosanches/bertimbau-circuit-tracer/blob/main/notebooks/demo.ipynb) · [Como funciona](#como-funciona) · [Métricas](#métricas) · [Limitações](#limitações)

> **In English.** Circuit tracing for BERTimbau base (`neuralmind/bert-base-portuguese-cased`), a Portuguese BERT. The repo trains a cross-layer transcoder (CLT) on the 12 MLPs, builds an attribution graph for a masked-token prediction, renders it as a self-contained HTML page with an animated "build mode", and tests features with interventions on the original model. A per-layer transcoder (PLT) is trained as a baseline. The graph describes a local replacement model, not BERTimbau itself; reconstruction error and the share of influence going through error nodes are always reported.

```python
from bertimbau_circuits import CircuitTracer

tracer = CircuitTracer.from_pretrained("iamdiegosanches/bertimbau-clt")
graph = tracer.attribute("A capital da França é [MASK].", target="Paris")
graph.save_html("paris.html")   # abre sem servidor e sem internet
```

## Como funciona

<p align="center">
  <img src="assets/clt.gif" alt="Ilustração animada: as 12 MLPs do BERTimbau são trocadas, uma a uma, por features; cada feature tem um círculo na camada em que lê e uma faixa vertical que sobe até a última camada, mostrando onde escreve." width="800">
</p>
<p align="center"><em>Ilustração: uma feature do CLT lê em uma camada e escreve naquela e em todas as seguintes.</em></p>

1. **Transcoder.** O BERT é post-LN: em cada camada, `h = LN1(x + Attn(x))`, `m = MLP(h)` e `y = LN2(h + m)`. O transcoder lê `h` e reconstrói `m` com features esparsas (TopK). No CLT, a feature da camada `s` escreve em toda camada `l >= s`; no PLT de comparação, só na própria camada.
2. **Modelo de substituição local.** Para uma frase, cada MLP vira `reconstrução + erro`, e os padrões de atenção e os denominadores dos LayerNorms ficam congelados. Com isso, a pré-ativação de cada feature é uma função afim das fontes.
3. **Grafo.** Os nós são os embeddings de token, as features ativas, os erros e a saída. A aresta é `valor da fonte × gradiente da pré-ativação do alvo`. A soma das arestas mais os biases fecha com o valor do alvo, e os testes conferem isso.
4. **Poda e visualização.** Para caber na tela, o desenho fica com no máximo 70 nós e 300 arestas, os de maior influência sobre a previsão. Isso é uma parte pequena do grafo: a fração coberta aparece junto de cada grafo e na seção de métricas, assim como a parte que passa por nós de erro.

O nó de saída é a projeção do último estado oculto no `[MASK]` sobre o gradiente do logit centrado da palavra-alvo. A cabeça de previsão do BERT tem `dense + GELU + LayerNorm` e não é linear, então essa direção é uma aproximação local, e o valor da projeção não é o logit.

## O que dá para fazer

<p align="center">
  <img src="assets/texto.gif" alt="Animação: com o grafo pronto, um clique em uma palavra destaca os caminhos que saem dela até a saída; um clique em uma feature marca no texto as posições em que ela ativou e abre um painel com os textos em que ela mais ativa." width="800">
</p>
<p align="center"><em>Clicar em uma palavra destaca os caminhos que saem dela; clicar em uma feature mostra onde ela ativou e em que textos mais ativa.</em></p>

<p align="center">
  <img src="assets/intervencao.gif" alt="Animação com três barras da probabilidade da palavra prevista: antes, depois de desligar as features mais influentes, as mais a favor (com e sem as features frequentes) e a mesma quantidade de features sorteadas de força parecida." width="800">
</p>
<p align="center"><em>O teste: desligar no BERTimbau original as features apontadas pelo grafo, ao lado de um controle sorteado de força parecida.</em></p>

- **Grafo de uma frase:** `tracer.attribute(texto, target=...)` devolve o grafo; `graph.save_html(...)` gera a página.
- **Modo construção:** `python -m bertimbau_circuits.app --checkpoint <pasta ou repo>` abre um app local em que você digita a frase e assiste ao grafo ser montado. A animação reproduz um grafo já calculado.
- **Intervenções:** `tracer.intervene(texto, {(camada, posição, feature): valor})` soma a diferença ao que a feature escreve, no modelo original e sem congelar nada, e devolve as novas previsões.

## Instalação

```bash
git clone https://github.com/iamdiegosanches/bertimbau-circuit-tracer
cd bertimbau-circuit-tracer
pip install -e .
```

Usar transcoders prontos funciona em CPU. O treino foi feito em uma RTX 5070 Ti (16 GB).

<!-- PESOS:INICIO -->
**Pesos prontos:** [`iamdiegosanches/bertimbau-clt`](https://huggingface.co/iamdiegosanches/bertimbau-clt) no Hugging Face Hub. Use `CircuitTracer.from_pretrained("iamdiegosanches/bertimbau-clt")`.
<!-- PESOS:FIM -->

## Métricas

Todos os números abaixo saem de scripts do repositório e ficam em `docs/data/*.json`, com config, seed e comando registrados. Este bloco é escrito por `scripts/update_readme.py`.

<!-- METRICAS:INICIO -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/metricas-escuro.png">
  <img src="assets/metricas-claro.png" alt="Dois gráficos. À esquerda, a variância não explicada (FVU) por camada, do CLT e do PLT. À direita, a concordância top-1 nos [MASK] ao trocar todas as MLPs pelo CLT, pelo PLT e pela média." width="900">
</picture></p>
<p align="center"><em>FVU por camada e concordância top-1, CLT contra PLT.</em></p>

**Reconstrução e fidelidade** (`scripts/evaluate.py`, 2026-12-30 04:40:21; treino com seed 0, lr 0.0004, lote de 4096 tokens):

| Camada | FVU CLT | FVU CLT, todos os tokens | L0 CLT | Mortas % CLT | FVU PLT | FVU PLT, todos os tokens | L0 PLT | Mortas % PLT |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.054 | 0.016 | 31.9 | 2.9 | 0.037 | 0.011 | 32.0 | 1.9 |
| 1 | 0.082 | 0.045 | 32.0 | 4.8 | 0.084 | 0.046 | 32.0 | 3.7 |
| 2 | 0.120 | 0.074 | 32.0 | 4.6 | 0.140 | 0.086 | 32.0 | 3.9 |
| 3 | 0.133 | 0.056 | 32.0 | 8.9 | 0.160 | 0.067 | 32.0 | 8.1 |
| 4 | 0.145 | 0.026 | 32.0 | 11.4 | 0.187 | 0.034 | 32.0 | 11.6 |
| 5 | 0.157 | 0.022 | 32.0 | 10.1 | 0.205 | 0.029 | 32.0 | 11.0 |
| 6 | 0.178 | 0.075 | 32.0 | 10.1 | 0.232 | 0.097 | 32.0 | 9.8 |
| 7 | 0.188 | 0.181 | 32.0 | 14.6 | 0.246 | 0.237 | 32.0 | 19.3 |
| 8 | 0.184 | 0.026 | 32.0 | 20.9 | 0.235 | 0.034 | 32.0 | 20.4 |
| 9 | 0.146 | 0.001 | 32.0 | 34.9 | 0.185 | 0.001 | 32.0 | 22.8 |
| 10 | 0.147 | 0.002 | 32.0 | 32.6 | 0.199 | 0.003 | 32.0 | 8.5 |
| 11 | 0.138 | 0.131 | 32.0 | 41.1 | 0.199 | 0.188 | 32.0 | 9.5 |

A coluna FVU deixa de fora `[CLS]` e `[SEP]`; a coluna seguinte conta todos os tokens. Nesses dois tokens a saída das MLPs tem norma muito maior e domina a variância total.

| Troca de todas as MLPs, sem nós de erro | KL | Concordância top-1 | Parâmetros | Tokens de treino |
|---|---|---|---|---|
| CLT (d_features 6144, k 32) | 0.247 | 76.7% | 425 M | 100.0 M |
| PLT (d_features 6144, k 32) | 0.379 | 71.5% | 113 M | 100.0 M |
| Baseline: cada MLP trocada pela sua média | 5.708 | 6.9% | 0 | 0 |

O CLT tem 3.7 vezes mais parâmetros que o PLT (425 M contra 113 M): a comparação fixa `d_features`, `k` e tokens de treino, não o tamanho.

Medido em 16697 posições de `[MASK]` de 300 documentos de validação.

**Intervenções** (`scripts/intervention_experiment.py`, seed 0, 26 frases, 20 sorteios por frase e por controle). Variação média do logit da palavra prevista ao desligar 10 features no modelo original:

| O que se desliga | Variação média do logit | Probabilidade média depois | Frases em que o logit caiu | Caiu mais que todos os sorteios de força parecida |
|---|---|---|---|---|
| As 10 de maior influência (sem sinal) | -2.51 | 27.2% | 17 de 26 | 15 de 26 |
| As 10 mais a favor da palavra | -6.81 | 11.8% | 26 de 26 | 26 de 26 |
| As 10 de maior influência, fora as features frequentes | -1.58 | 37.8% | 19 de 26 | 15 de 26 |
| As 10 mais a favor, fora as features frequentes | -4.30 | 19.7% | 26 de 26 | 25 de 26 |
| Controle: 10 sorteadas de força parecida | -0.10 | 61.1% | | |
| Controle: 10 sorteadas ao acaso | -0.01 | 62.0% | | |

Antes da intervenção, a probabilidade média da palavra prevista era 62.0%. Três cuidados na leitura:

- **A influência não tem sinal.** Entre as 10 mais influentes há features que empurram contra a palavra; por isso o logit só caiu em 17 das 26 frases. As frases em que o teste falhou estão no site, na seção “Quanto confiar”.
- **Features frequentes.** 300 das 73728 features ficam ativas em mais de 10% dos tokens (medido em 2.0 milhões de tokens por `scripts/feature_frequency.py`). Em média, 3.1 das 10 mais influentes de cada frase são dessas, e elas concentram 12% da influência das features. Sem elas o efeito diminui, mas continua bem acima do controle.
- **Controle.** Sortear features ao acaso é um controle fraco, porque a maioria escreve pouco. O controle de força parecida sorteia, para cada feature desligada, uma entre as 10 de ativação × norma do decoder mais próxima (em média, 90% da força das desligadas).

**Quanto do grafo aparece no desenho:** nas 5 frases de demonstração, os nós desenhados cobrem de 26% a 32% da influência das features e dos erros (teto de 70 nós).

**Nós de erro:** nas mesmas 26 frases, a fração da influência sobre a previsão que passa por nós de erro vai de 9% a 13%, com mediana de 12%. Essa parte do grafo não está explicada por features.
<!-- METRICAS:FIM -->

## Reproduzir

```bash
python scripts/smoke.py                              # teste rápido com o BERTimbau real (não é resultado)
bash scripts/train_all.sh                            # CLT, PLT e a tabela de avaliação
python scripts/feature_examples.py --ckpt runs/base/ckpt
python scripts/intervention_experiment.py --ckpt runs/base/ckpt
python scripts/build_site.py --ckpt runs/base/ckpt   # grafos do site
python scripts/make_media.py                         # GIFs e imagens do README
python scripts/update_readme.py                      # este README
pytest -q                                            # smoke tests do CI, sem baixar modelo
```

As configs estão em `configs/`. A mídia exige Playwright (`pip install playwright imageio-ffmpeg && playwright install chromium-headless-shell`).

## Limitações

- **CLTs podem aprender circuitos infiéis ao modelo original.** Uma feature que escreve em várias camadas pode resumir, em um salto, uma conta que o modelo faz em etapas, ou que não faz. Por isso existem o PLT de comparação e as intervenções no modelo original.
- **O grafo descreve um modelo substituto local**, com atenção e LayerNorms congelados para aquela frase, e não o BERTimbau.
- **Os padrões de atenção entram como dados.** O grafo não diz por que o modelo prestou atenção em uma palavra (a atribuição pelo circuito QK ficou fora desta versão).
- **A saída é uma aproximação local** da cabeça de previsão, como descrito acima. Como essa cabeça normaliza a entrada, a projeção total fica perto de zero e os biases compensam boa parte das outras parcelas; o que se lê no grafo é a parcela de cada fonte.
- **`[CLS]` e `[SEP]` são casos à parte.** Neles a saída das MLPs tem norma até cem vezes maior que nos outros tokens. A loss do treino limita o peso desses tokens, e o FVU é reportado com e sem eles.
- **Poucas features genéricas aparecem em quase todo grafo.** Algumas features ficam ativas em quase todos os tokens (uma delas, na camada 0, entra entre as mais influentes de todas as frases testadas). Elas respondem por parte do efeito das intervenções sem dizer nada sobre a frase; por isso o experimento também é reportado sem elas.
- **O desenho mostra uma parte pequena do grafo.** Os nós que cabem na tela cobrem perto de um terço da influência; o resto está espalhado por milhares de features fracas.
- **Sem rótulos automáticos.** O significado de uma feature é lido, por quem olha, nos exemplos de maior ativação.
- Só o BERTimbau base, sem fine-tuning.

## Créditos

- **BERTimbau:** Souza, Nogueira e Lotufo, *BERTimbau: pretrained BERT models for Brazilian Portuguese*, BRACIS 2020. Modelo [`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased), licença MIT. Os pesos do BERTimbau nunca são alterados aqui.
- **Corpus:** Wikipédia em português, pelo conjunto [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.pt`), sob CC BY-SA 3.0 e GFDL. Trechos aparecem como exemplos de ativação das features.
- **Método:** grafos de atribuição com cross-layer transcoders, da Anthropic (*Circuit Tracing: Revealing Computational Graphs in Language Models*, 2025).
- **Referências de implementação:** [`circuit-tracer`](https://github.com/decoderesearch/circuit-tracer) (MIT), para o algoritmo de atribuição, e [`dschlesinger/small-molecule-circuits`](https://github.com/dschlesinger/small-molecule-circuits) (MIT, segundo o README), para a leitura das MLPs em um modelo post-LN. Nenhum trecho de código foi copiado; nenhum dos dois é dependência.

## Licença

Código sob licença MIT (arquivo `LICENSE`).
