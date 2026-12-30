"""Captura de tela de uma página local (para conferir o visual). Uso interno.

python scripts/shot.py arquivo.html saida.png [--width 1280] [--dark] [--step N] [--full]
"""
import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("page")
ap.add_argument("out")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=900)
ap.add_argument("--dark", action="store_true")
ap.add_argument("--reduced", action="store_true")
ap.add_argument("--js", default=None, help="JavaScript a rodar antes da captura")
ap.add_argument("--wait", type=int, default=800)
ap.add_argument("--clip", action="store_true", help="só a janela, e não a página inteira")
a = ap.parse_args()
url = a.page if "://" in a.page else Path(a.page).resolve().as_uri()
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": a.width, "height": a.height}, color_scheme="dark" if a.dark else "light",
                        reduced_motion="reduce" if a.reduced else "no-preference", device_scale_factor=1)
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_timeout(a.wait)
    if a.js:
        page.evaluate(a.js)
        page.wait_for_timeout(a.wait)
    page.screenshot(path=a.out, full_page=not a.clip)
    sw = page.evaluate("document.documentElement.scrollWidth")
    print(f"{a.out}: largura da página {sw}px (janela {a.width}px){' ROLAGEM HORIZONTAL' if sw > a.width else ''}; erros no console: {errors or 'nenhum'}")
    b.close()
    sys.exit(1 if errors else 0)
