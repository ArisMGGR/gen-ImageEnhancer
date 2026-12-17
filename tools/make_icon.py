"""Draws assets/app.ico (run once; the .ico is committed).

A black tile with a red diamond: jagged pixels on the left half, smooth on the
right, which is what the app does.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.export import save  # noqa: E402

S = 1024
RED, BLACK, EDGE = (211, 47, 47, 255), (13, 13, 13, 255), (46, 46, 46, 255)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((32, 32, S - 32, S - 32), radius=180, fill=BLACK, outline=EDGE, width=16)

diamond = [(S / 2, 190), (S - 190, S / 2), (S / 2, S - 190), (190, S / 2)]
smooth = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(smooth).polygon(diamond, fill=RED)

small = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
ImageDraw.Draw(small).polygon([(x * 16 / S, y * 16 / S) for x, y in diamond], fill=RED)
jagged = small.resize((S, S), Image.Resampling.NEAREST)

left = jagged.crop((0, 0, S // 2, S))
img.alpha_composite(left, (0, 0))
img.alpha_composite(smooth.crop((S // 2, 0, S, S)), (S // 2, 0))
d = ImageDraw.Draw(img)
d.line([(S / 2, 150), (S / 2, S - 150)], fill=(242, 242, 242, 255), width=14)

out = save(img, ROOT / "assets" / "app.ico", "ICO")
img.resize((256, 256), Image.Resampling.LANCZOS).save(ROOT / "assets" / "app.png")
print("Wrote", out)
