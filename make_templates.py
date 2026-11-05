#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
make_templates.py

Builds the 'geometry' templates for animal (or object) classes automatically, without
downloading anything: each class is drawn from the emoji fonts already installed on the
computer (Windows: Segoe UI Emoji + Segoe UI Symbol) and saved as a black silhouette on white.

Files are named <variant>_<font>.png, e.g. body_seguiemj.png and face_seguiemj.png.
geometry_to_weights.py treats each variant (body / face) as a separate prototype (*_mp methods).

You can add your own images to any folder (e.g. templates\\cow\\body_mine1.png).

Usage
  python make_templates.py --classes cat,dog,cow,horse,pig,sheep,rabbit,elephant,giraffe,lion --out templates
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# class -> {variant: emoji}
EMOJI = {
    "cat": {"body": "\U0001F408", "face": "\U0001F431"},
    "dog": {"body": "\U0001F415", "face": "\U0001F436"},
    "cow": {"body": "\U0001F404", "face": "\U0001F42E"},
    "horse": {"body": "\U0001F40E", "face": "\U0001F434"},
    "pig": {"body": "\U0001F416", "face": "\U0001F437"},
    "sheep": {"body": "\U0001F411"},
    "rabbit": {"body": "\U0001F407", "face": "\U0001F430"},
    "elephant": {"body": "\U0001F418"},
    "giraffe": {"face": "\U0001F992"},
    "lion": {"face": "\U0001F981"},
    "tiger": {"body": "\U0001F405", "face": "\U0001F42F"},
    "monkey": {"body": "\U0001F412", "face": "\U0001F435"},
    "mouse": {"body": "\U0001F401", "face": "\U0001F42D"},
    "bear": {"face": "\U0001F43B"},
    "camel": {"body": "\U0001F42B"},
    "zebra": {"face": "\U0001F993"},
    "kangaroo": {"body": "\U0001F998"},
    "rhinoceros": {"body": "\U0001F98F"},
    "hippopotamus": {"body": "\U0001F99B"},
    "squirrel": {"body": "\U0001F43F"},
    "hedgehog": {"body": "\U0001F994"},
    "raccoon": {"face": "\U0001F99D"},
    "bird": {"body": "\U0001F426"},
    "duck": {"body": "\U0001F986"},
    "owl": {"body": "\U0001F989"},
    "penguin": {"body": "\U0001F427"},
    "parrot": {"body": "\U0001F99C"},
    "flamingo": {"body": "\U0001F9A9"},
    "swan": {"body": "\U0001F9A2"},
    "fish": {"body": "\U0001F41F"},
    "whale": {"body": "\U0001F40B"},
    "dolphin": {"body": "\U0001F42C"},
    "shark": {"body": "\U0001F988"},
    "octopus": {"body": "\U0001F419"},
    "crab": {"body": "\U0001F980"},
    "lobster": {"body": "\U0001F99E"},
    "snail": {"body": "\U0001F40C"},
    "snake": {"body": "\U0001F40D"},
    "frog": {"face": "\U0001F438"},
    "crocodile": {"body": "\U0001F40A"},
    "sea turtle": {"body": "\U0001F422"},
    "butterfly": {"body": "\U0001F98B"},
    "bee": {"body": "\U0001F41D"},
    "ant": {"body": "\U0001F41C"},
    "spider": {"body": "\U0001F577"},
    "scorpion": {"body": "\U0001F982"},
    "bat": {"body": "\U0001F987"},
    "dragon": {"body": "\U0001F409"},
}


def find_emoji_fonts(extra):
    cands = list(extra)
    if os.name == "nt":
        fd = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        cands += [os.path.join(fd, n) for n in ("seguiemj.ttf", "seguisym.ttf")]
    else:
        for d in ("/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"), "/Library/Fonts"):
            cands += glob.glob(os.path.join(d, "**", "*moji*.*tf"), recursive=True)
            cands += glob.glob(os.path.join(d, "**", "*Symbol*.*tf"), recursive=True)
    return [f for f in cands if os.path.exists(f)]


def silhouette(ch, font_path, size=160):
    """Returns a black-on-white silhouette (PIL 'L') or None if the font lacks the glyph."""
    try:
        font = ImageFont.truetype(font_path, size)
    except Exception:
        return None

    def draw(c, color):
        if color:
            img = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
            ImageDraw.Draw(img).text((size // 2, size // 2), c, font=font, embedded_color=True)
            return np.asarray(img)[..., 3] > 20
        img = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(img).text((size // 2, size // 2), c, fill=255, font=font)
        return np.asarray(img) > 60

    for color in (False, True):
        try:
            m = draw(ch, color)
            miss = draw("\uffff", color)
        except Exception:
            continue
        if m.sum() < 200 or (miss.shape == m.shape and (m == miss).all()):
            continue
        ys, xs = np.where(m)
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out = np.full((m.shape[0] + 20, m.shape[1] + 20), 255, np.uint8)
        out[10:-10, 10:-10][m] = 0
        return Image.fromarray(out)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classes", default="cat,dog,cow,horse,pig,sheep,rabbit,elephant,giraffe,lion")
    p.add_argument("--out", default="templates")
    p.add_argument("--font", action="append", default=[], help="extra emoji font file (can repeat)")
    a = p.parse_args()

    fonts = find_emoji_fonts(a.font)
    if not fonts:
        raise SystemExit("no emoji font found; give one with --font path\\to\\font.ttf")
    print("emoji fonts:", ", ".join(os.path.basename(f) for f in fonts))
    missing = []
    for cls in [c.strip() for c in a.classes.split(",")]:
        if cls not in EMOJI:
            missing.append(cls)
            print(f"  {cls:<12s} no emoji known -> put your own images in {os.path.join(a.out, cls)}")
            continue
        os.makedirs(os.path.join(a.out, cls), exist_ok=True)
        n = 0
        for var, ch in EMOJI[cls].items():
            for f in fonts:
                img = silhouette(ch, f)
                if img is not None:
                    img.save(os.path.join(a.out, cls, f"{var}_{os.path.splitext(os.path.basename(f))[0]}.png"))
                    n += 1
        print(f"  {cls:<12s} {n} template image(s)")
        if n == 0:
            missing.append(cls)
    if missing:
        print("\nclasses without templates:", ", ".join(missing))
    print(f"\ndone. look at the images in '{a.out}' before running geometry_to_weights.py")


if __name__ == "__main__":
    main()
