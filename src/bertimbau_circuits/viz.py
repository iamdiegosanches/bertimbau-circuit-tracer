"""HTML do grafo: um arquivo só, que abre sem servidor e sem internet."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

STATIC = Path(__file__).parent / "static"

PAGE_CSS = """
:root { color-scheme: light dark; }
body { margin: 0; padding: 24px 16px 48px; background: #fbfbfc; color: #191919;
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) body { background: #121212; color: #efefef; } }
:root[data-theme="dark"] body { background: #121212; color: #efefef; }
.page { max-width: 1180px; margin: 0 auto; }
.page h1 { font-size: 22px; margin: 0 0 4px; }
.page .sub { color: #6b7076; margin: 0 0 18px; font-size: 14px; }
.page footer { color: #6b7076; font-size: 12px; margin-top: 16px; }
"""


def assets() -> tuple[str, str]:
    return (STATIC / "circuit.css").read_text(encoding="utf-8"), (STATIC / "circuit.js").read_text(encoding="utf-8")


def embed_json(data: dict) -> str:
    """JSON seguro para colocar dentro de <script>."""
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def render_html(data: dict, title: str | None = None, autoplay: bool = True) -> str:
    css, js = assets()
    title = title or f"{data['texto']} → {data['alvo']}"
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{PAGE_CSS}{css}</style>
</head>
<body>
<div class="page">
<h1>Grafo de atribuição: {escape(data['texto'])}</h1>
<p class="sub">BERTimbau base + {escape(data['tipo_transcoder'])}. O grafo descreve um modelo substituto, e não o BERTimbau em si.</p>
<div id="grafo"></div>
<footer>Gerado por bertimbau-circuit-tracer. A animação reproduz, camada por camada, um grafo já calculado.</footer>
</div>
<script>{js}</script>
<script>
const DADOS = {embed_json(data)};
BertimbauCircuit.mount(document.getElementById("grafo"), DADOS, {{ autoplay: {str(autoplay).lower()} }});
</script>
</body>
</html>
"""
