"""Etapa 7: gera os GIFs e as imagens do README a partir dos resultados reais.

Uso: python scripts/make_media.py            (recria tudo em assets/)
     python scripts/make_media.py --only hero clt

Abre o componente visual em um Chromium automatizado (Playwright), captura os quadros e
converte para GIF com ffmpeg. Recusa dados de smoke test: nenhum GIF sai de modelo de teste.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
BG = "#191919"  # fundo próprio dos GIFs: um cartão escuro, que funciona no tema claro e no escuro do GitHub

MEDIA_CSS = f"""
html, body {{ margin: 0; background: {BG}; }}
body {{ padding: 0; font-family: "Inter", "Segoe UI", system-ui, sans-serif; color: #efefef; }}
#palco {{ width: W_PX; padding: 18px 18px 14px; box-sizing: border-box; background: {BG}; }}
.titulo {{ font-size: 15px; color: #a2a6ad; margin: 0 0 10px; display: flex; justify-content: space-between; gap: 12px; }}
.titulo b {{ color: #efefef; font-weight: 600; }}
.bc-root {{ border: 0 !important; padding: 0 !important; }}
.bc-legend, .bc-btn, .bc-speed {{ display: none !important; }}
.bc-controls {{ margin: 0 0 4px !important; }}
.bc-status {{ margin: 0 !important; font-size: 15px !important; }}
.bc-main {{ grid-template-columns: minmax(0, 1fr) 232px !important; }}
.bc-summary {{ display: none !important; }}
.bc-ex li:nth-child(n+4) {{ display: none; }}
.rotulo {{ display: inline-block; font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: #a2a6ad; border: 1px solid #3a3c41; border-radius: 999px; padding: 2px 10px; }}
"""


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def to_gif(frames: list[bytes], out: Path, fps: int, max_mb: float = 5.0) -> dict:
    """Converte quadros PNG em GIF com paleta própria; reduz cores se passar do limite de tamanho."""
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            (Path(tmp) / f"f{i:04d}.png").write_bytes(f)
        for colors in (128, 64, 32):  # sem dithering: a interface é de cores chapadas, e o arquivo fica bem menor
            vf = f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
            subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%04d.png", "-vf", vf, "-loop", "0", str(out)], check=True)
            if out.stat().st_size <= max_mb * 1e6:
                break
    return {"arquivo": out.name, "quadros": len(frames), "segundos": round(len(frames) / fps, 1), "MB": round(out.stat().st_size / 1e6, 2)}


class Recorder:
    def __init__(self, page, selector: str, fps: int):
        self.page, self.sel, self.fps, self.frames = page, selector, fps, []

    def shot(self) -> bytes:
        return self.page.locator(self.sel).screenshot(animations="allow")

    def run(self, seconds: float) -> None:
        """Captura em tempo real, para pegar as transições."""
        n = max(1, round(seconds * self.fps))
        t0 = time.time()
        for i in range(n):
            self.frames.append(self.shot())
            wait = t0 + (i + 1) / self.fps - time.time()
            if wait > 0:
                self.page.wait_for_timeout(wait * 1000)

    def hold(self, seconds: float) -> None:
        """Repete o último quadro (imagem parada)."""
        self.frames += [self.frames[-1]] * round(seconds * self.fps)


def fix_height(page, states: list[str]) -> None:
    """Trava a altura do palco na maior altura entre os estados, para todos os quadros terem o mesmo tamanho."""
    h = 0
    for js in states:
        page.evaluate(js)
        page.wait_for_timeout(120)
        h = max(h, page.evaluate('document.getElementById("palco").scrollHeight'))
    h += h % 2
    page.evaluate(f'document.getElementById("palco").style.height = "{h}px"; document.getElementById("palco").style.overflow = "hidden"')


def page_with_graph(data: dict, width: int, title: str) -> str:
    css = (ROOT / "docs/assets/circuit.css").read_text()
    js = (ROOT / "docs/assets/circuit.js").read_text()
    return f"""<!DOCTYPE html><html lang="pt-BR" data-theme="dark"><head><meta charset="utf-8"><style>{css}{MEDIA_CSS.replace('W_PX', str(width) + 'px')}</style></head>
<body><div id="palco"><p class="titulo"><b>{title}</b><span>bertimbau-circuit-tracer</span></p><div id="g"></div></div>
<script>{js}</script><script>window.vista = BertimbauCircuit.mount(document.getElementById("g"), {json.dumps(data, ensure_ascii=False).replace("</", "<\\/")}, {{ autoplay: false }});</script></body></html>"""


def make_hero(ctx, cfg, G, out: Path) -> dict:
    d = G["frases"][cfg["frase_hero"]]
    page = ctx.new_page()
    page.set_content(page_with_graph(d, cfg["largura"], "Modo construção: o grafo é montado camada por camada").replace("</style>", ".bc-panel { display: none !important; } .bc-main { grid-template-columns: minmax(0, 1fr) 200px !important; }</style>", 1))
    page.wait_for_timeout(400)
    rec = Recorder(page, "#palco", cfg["fps"])
    last = page.evaluate("vista.lastStep")
    fix_height(page, ["vista.goTo(vista.lastStep)"])
    page.evaluate("vista.goTo(0)")
    page.wait_for_timeout(600)
    rec.run(0.9)
    for s in range(1, last + 1):
        page.evaluate(f"vista.goTo({s})")
        rec.run(0.5 if s <= d["n_camadas"] else 1.3)
    rec.hold(2.0)  # último quadro parado por 2 segundos, para dar tempo de ler
    page.close()
    return to_gif(rec.frames, out, cfg["fps"])


def make_texto(ctx, cfg, G, out: Path) -> dict:
    d = G["frases"][cfg["frase_texto"]]
    feats = sorted((n for n in d["nos"] if n["tipo"] == "feature"), key=lambda n: -n["influencia"])
    words = [i for i, w in enumerate(d["palavras"]) if not w["especial"] and d["mask_pos"] not in w["posicoes"]]
    best_word = max(words, key=lambda i: abs(sum(d["contrib_tokens"][p] for p in d["palavras"][i]["posicoes"])))
    page = ctx.new_page()
    page.set_content(page_with_graph(d, cfg["largura"], "Clique em uma palavra ou em uma feature"))
    page.wait_for_timeout(300)
    page.evaluate("vista.goTo(vista.lastStep)")
    fix_height(page, [f"vista.select({json.dumps(n['id'])})" for n in feats[:2]] + [f"vista.selectWord({best_word})", f"vista.selectWord({best_word})"])
    page.wait_for_timeout(500)
    rec = Recorder(page, "#palco", cfg["fps"])
    rec.run(1.4)
    page.evaluate(f"vista.selectWord({best_word})")
    rec.run(0.8)
    rec.hold(2.2)
    for n in feats[:2]:
        page.evaluate(f"vista.select({json.dumps(n['id'])})")
        rec.run(0.8)
        rec.hold(2.6)
    if feats:
        page.evaluate(f"vista.select({json.dumps(feats[min(1, len(feats) - 1)]['id'])})")  # desfaz a seleção
    else:
        page.evaluate(f"vista.selectWord({best_word})")
    rec.run(0.8)
    rec.hold(1.0)
    page.close()
    return to_gif(rec.frames, out, cfg["fps"])


def make_intervencao(ctx, cfg, G, I, out: Path) -> dict:
    text = G["frases"][cfg["frase_intervencao"]]["texto"]
    row = next(r for r in I["frases"] if r["texto"] == text)
    n = sorted(row["por_n"], key=int)[-1]
    d = row["por_n"][n]
    pct = lambda x: f"{100 * x:.1f}%".replace(".", ",")  # noqa: E731
    bars = [("antes", d["top"]["prob_antes"], "#9887ef", ""), (f"sem as {n} features mais influentes", d["top"]["prob_depois"], "#00a888", ""),
            (f"sem as {n} mais a favor, fora as frequentes", d["a_favor_especificas"]["prob_depois"], "#e76624", ""),
            (f"sem {n} sorteadas de força parecida (média de {I['sorteios_por_frase']} sorteios)", d["top"]["pareado"]["prob_depois_media"], "", "hollow")]
    rows = "".join(f'<div class="linha" id="l{i}"><span class="nome">{name}</span><span class="trilho"><i class="{cls}" style="background-color:{color}" data-w="{100 * v:.1f}"></i></span><span class="v">{pct(v)}</span></div>' for i, (name, v, color, cls) in enumerate(bars))
    after = ", ".join(f"{t} ({pct(p)})" for t, p in d["top"]["top_depois"][:3])
    html = f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><style>{MEDIA_CSS.replace('W_PX', str(cfg['largura']) + 'px')}
.frase {{ font-size: 26px; margin: 6px 0 4px; }} .frase b {{ color: #9887ef; }}
.sub {{ color: #a2a6ad; font-size: 15px; margin: 0 0 22px; }}
.linha {{ display: grid; grid-template-columns: 330px 1fr 74px; gap: 14px; align-items: center; margin: 14px 0; font-size: 17px; opacity: 0; transition: opacity .4s; }}
.linha.on {{ opacity: 1; }} .trilho {{ height: 26px; }}
.trilho i {{ display: block; height: 100%; width: 0; border-radius: 0 6px 6px 0; transition: width .8s ease; min-width: 2px; }}
.trilho i.hollow {{ background: repeating-linear-gradient(135deg, #a2a6ad 0 2px, transparent 2px 7px); outline: 2px solid #a2a6ad; outline-offset: -2px; }}
.v {{ text-align: right; font-variant-numeric: tabular-nums; }}
.depois {{ color: #a2a6ad; font-size: 15px; margin: 20px 0 0; min-height: 22px; opacity: 0; transition: opacity .4s; }} .depois.on {{ opacity: 1; }}
</style></head><body><div id="palco"><p class="titulo"><b>O teste: desligar features no BERTimbau original</b><span>bertimbau-circuit-tracer</span></p>
<p class="frase">{text.replace('[MASK]', f'<b>{row["alvo"]}</b>')}</p><p class="sub">Probabilidade de “{row['alvo']}” no lugar do [MASK]</p>{rows}
<p class="depois" id="dep">Sem as {n} mais influentes, o modelo passa a prever: {after}.</p></div>
<script>function mostra(i) {{ const l = document.getElementById("l" + i); l.classList.add("on"); const b = l.querySelector("i"); b.style.width = b.dataset.w + "%"; }}</script></body></html>"""
    page = ctx.new_page()
    page.set_content(html)
    page.wait_for_timeout(300)
    fix_height(page, ['document.getElementById("dep").classList.add("on")', 'document.getElementById("dep").classList.remove("on")'])
    page.wait_for_timeout(500)
    rec = Recorder(page, "#palco", cfg["fps"])
    rec.run(0.6)
    for i in range(4):
        page.evaluate(f"mostra({i})")
        rec.run(1.1)
        rec.hold(0.7)
    page.evaluate('document.getElementById("dep").classList.add("on")')
    rec.run(0.6)
    rec.hold(2.4)
    page.close()
    return to_gif(rec.frames, out, cfg["fps"])


def make_clt(ctx, cfg, base_url: str, out: Path) -> dict:
    page = ctx.new_page()
    page.set_viewport_size({"width": cfg["largura"] + 80, "height": 900})
    page.goto(base_url + "?lang=pt")  # a mídia do README é em português
    page.wait_for_selector("body[data-pronto]", timeout=20000)
    page.add_style_tag(content=f"#clt figure.card {{ background: {BG} !important; border: 0 !important; border-radius: 0 !important; width: {cfg['largura']}px; }} #clt-replay {{ display: none; }} html {{ scroll-behavior: auto !important; }}")
    page.evaluate("document.documentElement.dataset.theme = 'dark'; document.querySelector('#clt figure').scrollIntoView(); window.dispatchEvent(new Event('resize'))")
    page.wait_for_timeout(500)
    page.evaluate("cltPlay()")
    rec = Recorder(page, "#clt figure.card", cfg["fps"])
    rec.run(6.2)
    rec.hold(2.0)
    page.close()
    return to_gif(rec.frames, out, cfg["fps"])


def make_metricas(browser, base_url: str, out_dir: Path) -> list[dict]:
    res = []
    for name, scheme in (("metricas-claro.png", "light"), ("metricas-escuro.png", "dark")):
        ctx = browser.new_context(viewport={"width": 1180, "height": 900}, color_scheme=scheme, reduced_motion="reduce", device_scale_factor=2)
        page = ctx.new_page()
        page.goto(base_url + "?lang=pt")  # a mídia do README é em português
        page.wait_for_selector("body[data-pronto]", timeout=20000)
        page.add_style_tag(content="details.tbl { display: none; } #confiar .grid2 { padding: 16px; background: var(--bg); }")
        page.locator("#confiar .grid2").first.screenshot(path=str(out_dir / name))
        ctx.close()
        res.append({"arquivo": name, "MB": round((out_dir / name).stat().st_size / 1e6, 2)})
    return res


def make_social(browser, cfg, G, out: Path) -> dict:
    d = G["frases"][cfg["frase_hero"]]
    css = (ROOT / "docs/assets/circuit.css").read_text()
    js = (ROOT / "docs/assets/circuit.js").read_text()
    html = f"""<!DOCTYPE html><html lang="pt-BR" data-theme="dark"><head><meta charset="utf-8"><style>{css}
html, body {{ margin: 0; background: {BG}; color: #efefef; font-family: "Inter", "Segoe UI", system-ui, sans-serif; }}
#palco {{ width: 1280px; height: 640px; display: grid; grid-template-columns: 500px 1fr; gap: 28px; padding: 56px 48px 40px 64px; box-sizing: border-box; overflow: hidden; }}
h1 {{ font-size: 50px; line-height: 1.08; letter-spacing: -.02em; margin: 0 0 22px; }} h1 span {{ color: #9887ef; font-family: ui-monospace, Menlo, monospace; font-size: .8em; }}
p {{ font-size: 23px; line-height: 1.4; color: #a2a6ad; margin: 0 0 18px; }} .rep {{ font-family: ui-monospace, Menlo, monospace; font-size: 20px; color: #efefef; }}
.bc-root {{ border: 0 !important; padding: 0 !important; transform: scale(.8); transform-origin: top left; width: 820px; }}
.bc-legend, .bc-controls, .bc-progress, .bc-panel, .bc-preds, .bc-summary {{ display: none !important; }} .bc-main {{ grid-template-columns: 1fr !important; }} .bc-scroll {{ border: 0 !important; overflow: hidden !important; }}
</style></head><body><div id="palco"><div><p class="rep">bertimbau-circuit-tracer</p><h1>De onde vem a palavra que o BERTimbau põe no <span>[MASK]</span>?</h1>
<p>Grafos de atribuição com cross-layer transcoders, em português.</p></div><div id="g"></div></div>
<script>{js}</script><script>BertimbauCircuit.mount(document.getElementById("g"), {json.dumps(d, ensure_ascii=False).replace("</", "<\\/")}, {{ startAtEnd: true }});</script></body></html>"""
    ctx = browser.new_context(viewport={"width": 1280, "height": 640}, color_scheme="dark", reduced_motion="reduce")
    page = ctx.new_page()
    page.set_content(html)
    page.wait_for_timeout(500)
    page.screenshot(path=str(out), clip={"x": 0, "y": 0, "width": 1280, "height": 640})
    ctx.close()
    return {"arquivo": out.name, "MB": round(out.stat().st_size / 1e6, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/media.yaml")
    ap.add_argument("--only", nargs="*", default=None, choices=["hero", "texto", "intervencao", "clt", "metricas", "social"])
    ap.add_argument("--allow-smoke", action="store_true", help="só para desenvolvimento: grava em logs/media_smoke/, nunca em assets/")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    data = ROOT / cfg["dados"]
    G, I, M = (json.loads((data / f"{n}.json").read_text()) for n in ("graphs", "interventions", "metrics"))
    smoke = G["smoke"] or I["smoke"] or M["smoke"]
    out_dir = ROOT / cfg["saida"]
    if smoke:
        if not a.allow_smoke:
            sys.exit("Os dados em docs/data/ são de SMOKE TEST. A mídia do README só pode sair de resultados reais.")
        out_dir = ROOT / "logs" / "media_smoke"
        print("SMOKE TEST: não é resultado. Gravando em logs/media_smoke/.")
    elif G["checkpoint"] != cfg["checkpoint"] or G["seed"] != cfg["seed"]:
        sys.exit(f"docs/data/graphs.json veio de {G['checkpoint']} (seed {G['seed']}), mas a config pede {cfg['checkpoint']} (seed {cfg['seed']}).")
    want = set(a.only or ["hero", "texto", "intervencao", "clt", "metricas", "social"])
    if not a.only:
        shutil.rmtree(out_dir, ignore_errors=True)  # recria tudo do zero
    out_dir.mkdir(parents=True, exist_ok=True)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(ROOT / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"

    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": cfg["largura"], "height": 1000}, color_scheme="dark", device_scale_factor=1)
        if "hero" in want:
            report.append(make_hero(ctx, cfg, G, out_dir / "hero.gif"))
        if "texto" in want:
            report.append(make_texto(ctx, cfg, G, out_dir / "texto.gif"))
        if "intervencao" in want:
            report.append(make_intervencao(ctx, cfg, G, I, out_dir / "intervencao.gif"))
        if "clt" in want:
            report.append(make_clt(ctx, cfg, url, out_dir / "clt.gif"))
        if "metricas" in want:
            report += make_metricas(browser, url, out_dir)
        if "social" in want:
            report.append(make_social(browser, cfg, G, out_dir / "social.png"))
        browser.close()
    server.shutdown()
    for r in report:
        ok = "" if "segundos" not in r else ("  OK" if 6 <= r["segundos"] <= 15 and r["MB"] <= 5 else "  FORA DO LIMITE (6 a 15 s, até 5 MB)")
        print(r, ok)
    (out_dir / "media.json").write_text(json.dumps({"gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg, "smoke": smoke, "arquivos": report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
