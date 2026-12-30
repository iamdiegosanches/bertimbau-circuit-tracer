#!/usr/bin/env bash
# Treino completo: CLT, depois o PLT de comparação, depois a tabela de avaliação.
# Retoma de onde parou se já houver checkpoint. Uso: bash scripts/train_all.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p logs
for name in base base_plt; do
  if [ -d "runs/$name/ckpt" ] || [ -d "runs/$name/ckpt.old" ]; then extra="--resume"; else extra=""; fi
  echo "### $(date '+%F %T') treino $name $extra"
  $PY -u scripts/train.py --config "configs/$name.yaml" $extra || echo "### treino $name terminou com erro"
done
echo "### $(date '+%F %T') avaliação"
$PY -u scripts/evaluate.py --clt runs/base/ckpt --plt runs/base_plt/ckpt --out docs/data/metrics.json
echo "### $(date '+%F %T') FIM"
