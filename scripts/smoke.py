"""Smoke test local com o BERTimbau real. NADA do que sai daqui é resultado.

Uso: python scripts/smoke.py
Treina pouco um CLT de 2 camadas (0 e 1), monta o grafo de "A capital da França é [MASK]."
usando só essas camadas (as outras MLPs entram como nós de erro) e salva o HTML.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from bertimbau_circuits import CircuitTracer
from bertimbau_circuits.train import TrainConfig, train

AVISO = "SMOKE TEST: não é resultado"


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    cfg = TrainConfig.from_yaml("configs/smoke.yaml")
    assert cfg.smoke, "configs/smoke.yaml precisa ter smoke: true"
    shutil.rmtree(cfg.out_dir, ignore_errors=True)
    print(f"=== {AVISO} ===")
    out = train(cfg)
    tracer = CircuitTracer.from_pretrained(out / "ckpt", "cpu")
    g = tracer.attribute("A capital da França é [MASK].", target="Paris")
    html = Path(cfg.out_dir) / "paris_smoke.html"
    g.save_html(html)
    last = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if '"val"' in l][-1]
    print(f"\n=== {AVISO} ===")
    for r in last["por_camada"]:
        print(f"camada {r['camada']}: FVU {r['fvu_sem_especiais']:.3f} (todos os tokens: {r['fvu']:.3f}) | L0 {r['l0']:.1f} | mortas {r['mortas_pct']:.1f}%")
    s = g.leaf_summary()
    print(f"grafo: {g.n_feat} features ativas | fechamento: erro relativo máx {float(g.completeness_error().max()):.1e} | influência dos nós de erro {s['influencia_erros']:.2f}")
    print(f"HTML: {html}")
    print(f"=== {AVISO} ===")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
