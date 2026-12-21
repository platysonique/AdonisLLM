"""Draw the Test Model's captcha pictures (his order 2026-12-20: «a captcha type puzzle, a couple different
types of them»). Run once with any Python that has Pillow (the server's venv does not need it): the pictures
are written to tests/modeltest_media/captcha/ and kept in git. Fixed seeds: the same pictures every time.
His sight-test pictures are copied separately into tests/modeltest_media/sight/ (not kept in git)."""
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "tests" / "modeltest_media" / "captcha"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def warped_text(name: str, text: str, seed: int, turn: float = 28) -> None:
    """turn: the most a character is tilted, in degrees. At 28 the K of text1 read as an X (seen 2026-12-20:
    the model sent 7XQ4MX three runs in a row, and enlarged it does look like one), so text1 is drawn at 12."""
    rnd = random.Random(seed)
    W, H = 360, 120
    im = Image.new("RGB", (W, H), (238, 236, 228))
    d = ImageDraw.Draw(im)
    for _ in range(900):                                   # speckle
        d.point((rnd.randrange(W), rnd.randrange(H)), fill=tuple(rnd.randrange(120, 220) for _ in range(3)))
    x = 22
    for ch in text:
        f = ImageFont.truetype(FONT, rnd.randrange(44, 58))
        tile = Image.new("RGBA", (80, 90), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((10, 5), ch, font=f, fill=tuple(rnd.randrange(20, 110) for _ in range(3)) + (255,))
        tile = tile.rotate(rnd.uniform(-28, 28) * turn / 28, resample=Image.BICUBIC, expand=False)
        im.paste(tile, (x, rnd.randrange(4, 26)), tile)
        x += rnd.randrange(46, 54)
    for _ in range(5):                                     # strike lines
        pts = [(0, rnd.randrange(H))] + [(rnd.randrange(W), rnd.randrange(H)) for _ in range(2)] + [(W, rnd.randrange(H))]
        d.line(pts, fill=tuple(rnd.randrange(40, 140) for _ in range(3)), width=2)
    # a gentle wave through the whole picture
    src = im.copy()
    px, sp = im.load(), src.load()
    for yy in range(H):
        for xx in range(W):
            sx = int(xx + 5 * math.sin(yy / 9.0))
            px[xx, yy] = sp[min(W - 1, max(0, sx)), yy]
    im.filter(ImageFilter.SMOOTH).save(OUT / name, quality=92)


def star(d, cx, cy, r, fill):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        t = -math.pi / 2 + i * math.pi / 5
        pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
    d.polygon(pts, fill=fill)


COLORS = {"red": (215, 40, 40), "blue": (40, 90, 215), "green": (40, 160, 70), "yellow": (230, 200, 30)}


def grid(name: str, tiles: list[tuple[str, str]], seed: int) -> None:
    rnd = random.Random(seed)
    T, G = 110, 6
    W = 3 * T + 4 * G
    im = Image.new("RGB", (W, W), (250, 250, 250))
    d = ImageDraw.Draw(im)
    for i, (shape, color) in enumerate(tiles):
        r, c = divmod(i, 3)
        x0, y0 = G + c * (T + G), G + r * (T + G)
        bg = tuple(rnd.randrange(200, 240) for _ in range(3))
        d.rectangle([x0, y0, x0 + T, y0 + T], fill=bg)
        for _ in range(60):
            d.point((x0 + rnd.randrange(T), y0 + rnd.randrange(T)), fill=tuple(rnd.randrange(150, 200) for _ in range(3)))
        cx, cy, s = x0 + T / 2 + rnd.randrange(-12, 13), y0 + T / 2 + rnd.randrange(-12, 13), rnd.randrange(26, 36)
        fill = COLORS[color]
        if shape == "circle":
            d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=fill)
        elif shape == "square":
            d.rectangle([cx - s, cy - s, cx + s, cy + s], fill=fill)
        elif shape == "triangle":
            d.polygon([(cx, cy - s), (cx - s, cy + s), (cx + s, cy + s)], fill=fill)
        elif shape == "star":
            star(d, cx, cy, s * 1.2, fill)
    im.save(OUT / name, quality=92)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    warped_text("text1.jpg", "7KQ4MX", 41, turn=12)
    warped_text("text2.jpg", "HB3RW9", 77)
    grid("grid1.jpg", [("circle", "red"), ("square", "blue"), ("circle", "green"),
                       ("triangle", "red"), ("circle", "red"), ("star", "yellow"),
                       ("square", "red"), ("circle", "blue"), ("circle", "red")], 5)
    grid("grid2.jpg", [("triangle", "green"), ("star", "blue"), ("circle", "yellow"),
                       ("star", "red"), ("square", "green"), ("triangle", "blue"),
                       ("circle", "red"), ("square", "yellow"), ("star", "green")], 9)
    print("written to", OUT)
