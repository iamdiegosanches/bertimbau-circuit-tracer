"""Folha de conferência: quadros do começo, do meio e do fim de cada GIF, lado a lado.

Uso: python scripts/contact_sheet.py assets logs/shots
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for gif in sorted(src.glob("*.gif")):
        im = Image.open(gif)
        n, frames = im.n_frames, []
        for q in (0.0, 0.5, 1.0):
            im.seek(min(n - 1, int(q * (n - 1))))
            frames.append(im.convert("RGB").copy())
        w, h = frames[0].size
        sheet = Image.new("RGB", (w * 3 + 16, h), (90, 90, 90))
        for i, f in enumerate(frames):
            sheet.paste(f, (i * (w + 8), 0))
        out = dst / f"quadros_{gif.stem}.png"
        sheet.save(out)
        print(f"{gif.name}: {n} quadros, {w}x{h}, {gif.stat().st_size / 1e6:.2f} MB -> {out}")


if __name__ == "__main__":
    main()
