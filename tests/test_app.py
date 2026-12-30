import json
import threading
import urllib.error
import urllib.request

import torch

from bertimbau_circuits.app import serve
from bertimbau_circuits.attribution import CircuitTracer
from test_attribution import make_tc


class Tok:
    """Tokenizer de mentira: uma palavra por token, ids pelo tamanho."""

    mask_token, mask_token_id, pad_token_id = "[MASK]", 4, 0

    def _ids(self, text):
        return [2] + [4 if w == "[MASK]" else 10 + len(w) for w in text.replace("[MASK]", " [MASK] ").split()] + [3]

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([self._ids(text)])}

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, t):
        return 10 + len(t)

    def convert_ids_to_tokens(self, i):
        return [f"t{x}" for x in i] if isinstance(i, list) else f"t{i}"


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/graph", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_app_monta_grafo_e_recusa_frases_invalidas(tiny_model):
    tracer = CircuitTracer(tiny_model, Tok(), make_tc(True))
    server = serve(tracer, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30).read().decode()
        assert "Modo construção" in html and "BertimbauCircuit" in html

        code, d = post(port, {"texto": "um dois [MASK] quatro"})
        assert code == 200 and d["tokens"][d["mask_pos"]] == "t4"
        assert d["resumo"]["erro_relativo_da_soma"] < 1e-3  # tokens + erros + biases = projeção de saída
        assert "influencia_erros" in d["resumo"]

        code, d = post(port, {"texto": "frase sem máscara"})
        assert code == 400 and "[MASK]" in d["erro"]
        code, d = post(port, {"texto": "[MASK] e [MASK]"})
        assert code == 400 and "2" in d["erro"]
        code, d = post(port, {"texto": "um [MASK]", "alvo": "duas palavras"})
        assert code == 400 and "subtokens" in d["erro"]
    finally:
        server.shutdown()
