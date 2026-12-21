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


def warped_text(name: str, text: str, seed: int) -> None:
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
        tile = tile.rotate(rnd.uniform(-28, 28), resample=Image.BICUBIC, expand=False)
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
    warped_text("text1.jpg", "7KQ4MX", 41)
    warped_text("text2.jpg", "HB3RW9", 77)
    grid("grid1.jpg", [("circle", "red"), ("square", "blue"), ("circle", "green"),
                       ("triangle", "red"), ("circle", "red"), ("star", "yellow"),
                       ("square", "red"), ("circle", "blue"), ("circle", "red")], 5)
    grid("grid2.jpg", [("triangle", "green"), ("star", "blue"), ("circle", "yellow"),
                       ("star", "red"), ("square", "green"), ("triangle", "blue"),
                       ("circle", "red"), ("square", "yellow"), ("star", "green")], 9)
    # His order 2026-12-20: «shouldn't you have a couple of them so that it cycles a new one every failure
    # like in real life». Each picture puzzle has three pictures: the first as before, and two more that are
    # shown one after the other when an answer is wrong. Keys are in brain/modeltest_extra.py PUZZLES.
    warped_text("text1b.jpg", "R8TW2P", 141)
    warped_text("text1c.jpg", "5NGY3C", 241)
    warped_text("text2b.jpg", "4VDM7J", 177)
    warped_text("text2c.jpg", "ZP6KA2", 277)
    grid("grid1b.jpg", [("square", "red"), ("circle", "red"), ("triangle", "blue"),
                        ("circle", "yellow"), ("star", "red"), ("circle", "red"),
                        ("circle", "red"), ("triangle", "green"), ("circle", "blue")], 15)      # red circles 2 6 7
    grid("grid1c.jpg", [("circle", "blue"), ("triangle", "red"), ("circle", "red"),
                        ("circle", "red"), ("square", "green"), ("star", "red"),
                        ("circle", "green"), ("square", "red"), ("triangle", "yellow")], 25)    # red circles 3 4
    grid("grid2b.jpg", [("star", "yellow"), ("circle", "blue"), ("triangle", "red"),
                        ("square", "blue"), ("circle", "green"), ("star", "blue"),
                        ("triangle", "yellow"), ("star", "red"), ("square", "red")], 19)        # stars 1 6 8
    grid("grid2c.jpg", [("circle", "red"), ("square", "green"), ("star", "green"),
                        ("triangle", "blue"), ("star", "yellow"), ("circle", "yellow"),
                        ("star", "blue"), ("square", "red"), ("star", "red")], 29)              # stars 3 5 7 9
    print("written to", OUT)
