#!/usr/bin/env bash
# Pós-treino: tudo o que depende dos checkpoints finais, em ordem. Uso: bash scripts/after_train.sh
# Não publica nada, não faz commit. Cada passo grava a própria saída; um erro não esconde os seguintes.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
CLT=runs/base/ckpt
PLT=runs/base_plt/ckpt
step() { echo; echo "### $(date '+%F %T') $1"; shift; "$@" || echo "### ERRO no passo acima (código $?)"; }

if [ "${1:-}" = "--wait" ]; then
  echo "### $(date '+%F %T') esperando o treino (logs/treino.log)"
  until grep -q "^### .* FIM" logs/treino.log 2>/dev/null; do sleep 60; done
fi
if grep -q "terminou com erro\|Traceback" logs/treino.log 2>/dev/null; then
  echo "### PARADO: o log do treino registra erro. Veja logs/treino.log."
  echo "### FIM pos-treino (com erro)"
  exit 1
fi
if ! $PY -c "import json,sys; m=json.load(open('docs/data/metrics.json')); sys.exit(0 if (not m['smoke'] and 'PLT' in m['modelos']) else 1)"; then
  echo "### PARADO: docs/data/metrics.json não veio dos checkpoints finais (CLT e PLT). Nada foi gerado."
  echo "### FIM pos-treino (com erro)"
  exit 1
fi
step "exemplos de maior ativação" $PY -u scripts/feature_examples.py --ckpt $CLT
step "frequência das features" $PY -u scripts/feature_frequency.py --ckpt $CLT
step "intervenções" $PY -u scripts/intervention_experiment.py --ckpt $CLT --device cuda
step "grafos do site (CPU, para medir o tempo sem GPU)" env CUDA_VISIBLE_DEVICES= $PY -u scripts/build_site.py --ckpt $CLT
step "mídia do README" $PY -u scripts/make_media.py
step "README" $PY -u scripts/update_readme.py
step "pasta para o Hub (sem publicar)" $PY -u scripts/export_hub.py --clt $CLT --plt $PLT
step "quadros dos GIFs" $PY scripts/contact_sheet.py assets logs/shots
mkdir -p logs/shots
PORT=8739
$PY -m http.server $PORT --bind 127.0.0.1 --directory docs > /dev/null 2>&1 &
SRV=$!
sleep 2
step "telas: computador, claro" $PY scripts/shot.py http://127.0.0.1:$PORT/?lang=pt logs/shots/final_1280_claro.png --width 1280 --height 900
step "telas: computador, escuro" $PY scripts/shot.py http://127.0.0.1:$PORT/?lang=pt logs/shots/final_1280_escuro.png --width 1280 --height 900 --dark
step "telas: celular, claro" $PY scripts/shot.py http://127.0.0.1:$PORT/?lang=pt logs/shots/final_360_claro.png --width 360 --height 780
step "telas: celular, escuro" $PY scripts/shot.py http://127.0.0.1:$PORT/?lang=pt logs/shots/final_360_escuro.png --width 360 --height 780 --dark
kill $SRV
step "smoke test local (não é resultado)" $PY -u scripts/smoke.py
step "testes" $PY -m pytest -q
step "disco" df -h /
echo "### $(date '+%F %T') FIM pos-treino"
