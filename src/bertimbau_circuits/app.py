"""App local do modo construção: digite uma frase com [MASK] e veja o grafo ser montado.

    python -m bertimbau_circuits.app --checkpoint <pasta ou repo do HF>

Só usa a biblioteca padrão do Python para servir a página. Em um Hugging Face
Space (Docker), basta rodar com ``--host 0.0.0.0 --port 7860``.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .viz import PAGE_CSS, assets

EXAMPLES = [
    "A capital da França é [MASK].",
    "Tinha uma pedra no meio do [MASK].",
    "O contrário de quente é [MASK].",
    "Segunda, terça, quarta, quinta e [MASK].",
]
MAX_TOKENS = 40

APP_CSS = """
.app-form { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 8px; }
.app-form input[type=text] { flex: 1 1 260px; min-width: 0; font: inherit; font-size: 16px; padding: 10px 12px; border-radius: 10px;
  border: 1px solid #c9cdd3; background: transparent; color: inherit; }
.app-form input.alvo { flex: 0 1 170px; }
.app-form button, .chips button { font: inherit; border-radius: 10px; border: 1px solid #c9cdd3; background: transparent; color: inherit; cursor: pointer; }
.app-form button { padding: 10px 16px; font-weight: 600; background: #191919; color: #fff; border-color: #191919; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.chips button { padding: 5px 10px; font-size: 13px; }
.msg { padding: 10px 12px; border-radius: 10px; border: 1px solid #dc3c3d; margin: 10px 0; }
.msg::before { content: "⚠ "; }
.wait { color: #6b7076; margin: 10px 0; }
@media (prefers-color-scheme: dark) { .app-form button { background: #efefef; color: #191919; border-color: #efefef; } .app-form input[type=text], .chips button { border-color: #45484e; } }
"""

APP_JS = """
const form = document.getElementById("f"), texto = document.getElementById("texto"), alvo = document.getElementById("alvo");
const out = document.getElementById("grafo"), msg = document.getElementById("msg");
async function montar() {
  msg.innerHTML = '<p class="wait">calculando o grafo…</p>';
  out.innerHTML = ""; out.className = "";
  try {
    const r = await fetch("api/graph", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ texto: texto.value, alvo: alvo.value }) });
    const d = await r.json();
    if (!r.ok) { msg.innerHTML = ""; const p = document.createElement("p"); p.className = "msg"; p.setAttribute("role", "alert"); p.textContent = d.erro; msg.appendChild(p); return; }
    msg.innerHTML = "";
    window.vista = BertimbauCircuit.mount(out, d, { autoplay: true });
  } catch (e) { msg.innerHTML = '<p class="msg" role="alert">Não consegui falar com o servidor local.</p>'; }
}
form.addEventListener("submit", (ev) => { ev.preventDefault(); montar(); });
document.querySelectorAll(".chips button").forEach((b) => b.addEventListener("click", () => { texto.value = b.textContent; alvo.value = ""; montar(); }));
"""


def page(tracer) -> str:
    css, js = assets()
    chips = "".join(f'<button type="button">{escape(e)}</button>' for e in EXAMPLES)
    smoke = '<p class="msg">SMOKE TEST: não é resultado. O transcoder carregado é de teste.</p>' if tracer.smoke else ""
    return f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>bertimbau-circuit-tracer: modo construção</title><style>{PAGE_CSS}{APP_CSS}{css}</style></head>
<body><div class="page">
<h1>Modo construção</h1>
<p class="sub">Digite uma frase com um <code>[MASK]</code>. O grafo é calculado e depois reproduzido camada por camada. Ele descreve um modelo substituto ({escape(tracer.tc.cfg.kind)}), e não o BERTimbau em si.</p>
{smoke}
<form id="f" class="app-form">
<input id="texto" type="text" aria-label="Frase com [MASK]" value="{escape(EXAMPLES[0])}" maxlength="300" required>
<input id="alvo" class="alvo" type="text" aria-label="Palavra a explicar (opcional)" placeholder="alvo (opcional)" maxlength="40">
<button type="submit">Montar o grafo</button>
</form>
<div class="chips" aria-label="Exemplos">{chips}</div>
<div id="msg" aria-live="polite"></div>
<div id="grafo"></div>
</div>
<script>{js}</script><script>{APP_JS}</script></body></html>"""


def make_handler(tracer, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, page(tracer).encode(), "text/html; charset=utf-8")
            else:
                self._send(404, b"nao encontrado", "text/plain")

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/api/graph":
                return self._send(404, b"nao encontrado", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 10_000:
                    return self._json(400, {"erro": "Texto grande demais."})
                req = json.loads(self.rfile.read(n) or b"{}")
                text = str(req.get("texto", "")).strip()
                target = str(req.get("alvo", "")).strip() or None
                with lock:
                    ids, _pos = tracer.encode(text)
                    if ids.shape[0] > MAX_TOKENS:
                        raise ValueError(f"A frase tem {ids.shape[0]} tokens; nesta demonstração o limite é {MAX_TOKENS}.")
                    data = tracer.attribute(text, target).to_dict()
                self._json(200, data)
            except ValueError as e:
                self._json(400, {"erro": str(e)})
            except Exception as e:  # noqa: BLE001
                self._json(500, {"erro": f"Erro interno: {type(e).__name__}"})

        def log_message(self, fmt, *args):  # silencioso
            pass

    return Handler


def serve(tracer, host: str = "127.0.0.1", port: int = 7860) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(tracer, threading.Lock()))


def main() -> None:
    from .attribution import CircuitTracer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.environ.get("BERTIMBAU_CIRCUITS_CKPT", "runs/base/ckpt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    tracer = CircuitTracer.from_pretrained(a.checkpoint, a.device)
    server = serve(tracer, a.host, a.port)
    print(f"Abra http://{a.host}:{a.port} no navegador (Ctrl+C para sair).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
