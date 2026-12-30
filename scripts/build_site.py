"""Gera os dados do site: grafos das frases de demonstração e cópia do componente visual.

Uso: python scripts/build_site.py --ckpt runs/base/ckpt
Escreve docs/data/graphs.json e copia circuit.js / circuit.css para docs/assets/.
As métricas e as intervenções vêm de scripts/evaluate.py e scripts/intervention_experiment.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

from bertimbau_circuits import CircuitTracer
from bertimbau_circuits.viz import STATIC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sentences", default="configs/sentences.yaml")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    docs = Path(a.docs)
    (docs / "assets").mkdir(parents=True, exist_ok=True)
    (docs / "data").mkdir(parents=True, exist_ok=True)
    for name in ("circuit.js", "circuit.css"):
        shutil.copy(STATIC / name, docs / "assets" / name)

    spec = yaml.safe_load(Path(a.sentences).read_text())
    tracer = CircuitTracer.from_pretrained(a.ckpt, a.device)
    graphs = []
    for text in spec["demo"]:
        t0 = time.time()
        g = tracer.attribute(text)
        d = g.to_dict()
        d["meta"] = {"segundos_cpu": round(time.time() - t0, 2)}
        graphs.append(d)
        r = d["resumo"]
        print(f"{text:46} -> {d['alvo']:10} | {r['features_no_grafo']:3d} features no grafo | influência dos erros {r['influencia_erros']:.2f} | {d['meta']['segundos_cpu']}s")
    out = {
        "gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comando": " ".join(sys.argv),
        "checkpoint": a.ckpt,
        "seed": spec.get("seed", 0),
        "smoke": tracer.smoke,
        "tem_exemplos": tracer.examples is not None,
        "frases": graphs,
    }
    (docs / "data" / "graphs.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"{docs / 'data' / 'graphs.json'}: {(docs / 'data' / 'graphs.json').stat().st_size / 1e3:.0f} kB" + (" | SMOKE TEST: não é resultado" if tracer.smoke else ""))


if __name__ == "__main__":
    main()
