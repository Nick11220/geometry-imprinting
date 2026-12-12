#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
geometry_to_weights.py  (v3)

Question: a model was trained on all classes EXCEPT some (e.g. letters A, J, D, M).
Can we build the classifier weights of the missing classes WITHOUT any real example of
them and WITHOUT retraining, only from
   (1) the weights the model already has for the other classes, and
   (2) the GEOMETRY of the missing classes (a clean rendering of the shape)?

Geometry descriptors
  fonts      letters / digits rendered with the system fonts (EMNIST, MNIST)
  shapes     exact mathematical drawings: circle, square, triangle, hexagon, ... (QuickDraw)
  templates  your own clean images per class, e.g. silhouettes of cat / dog / cow (QuickDraw)

Methods for the missing rows (zero real samples of missing classes)
  random           random unit vectors (lower bound)
  glyph_imprint    feature of the geometry rendering used directly as weight
  geo_mix          weight = mix of KNOWN weights, mixed by geometric similarity
  geo_shift        weight = geometry feature + similarity-weighted (geometry -> real) shift of known classes
  geo_ridge        linear map  geometry feature -> weight, fitted on known classes
  geo_meta         small network meta-trained on known classes to map geometry -> weight
  *_mp             MULTI-PROTOTYPE: one weight row per shape variant (e.g. 'A' and 'a'),
                   class score = max over its rows
References (use real samples of missing classes, NOT zero-shot)
  real_1shot, real_5shot, oracle_imprint (all real data)

Hyperparameters of geo_* are chosen ONLY on known classes (leave-classes-out CV).

Extended experiments (v3)
  --dataset emnist_balanced   47 classes (digits, upper case, 11 lower case); class names are case-sensitive
  --known-subset K            train the backbone on K known classes only (nested random subsets)
  --font-sweep 1,2,5,10       effect of the number of fonts (random font subsets, one process)
  --arch resnet18             second backbone
  --save-embed                store features / prototypes / retrieved samples for the atlas figures

Examples
  python geometry_to_weights.py --dataset emnist --missing A,J,D,M
  python geometry_to_weights.py --dataset mnist  --missing 3,7
  python geometry_to_weights.py --dataset quickdraw --missing triangle,hexagon
  python geometry_to_weights.py --dataset quickdraw --qd-classes cat,dog,cow,horse,pig,sheep,rabbit,elephant,giraffe,lion ^
         --missing cow,dog --templates-dir templates
"""
import argparse
import functools
import glob
import json
import math
import os
import random
import time
import urllib.parse
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
# EMNIST Balanced: 47 classes. For these 15 letters upper and lower case share one class,
# the 11 lower-case letters below have their own class.
MERGED = set("CIJKLMOPSUVWXYZ")
BALANCED = list(DIGITS) + list(LETTERS) + list("abdefghnqrt")
FAKE_BALANCED = list("0123") + list("ABCDEJKM") + list("abde")
FONT_SETS = ("emnist", "mnist", "fake", "emnist_balanced", "fake_balanced")
CASE_SETS = ("emnist_balanced", "fake_balanced")


def glyph_variants(name, dataset):
    """Geometric variants of one class: dict variant name -> character to render."""
    if not name.isalpha():
        return {"glyph": name}
    if dataset in CASE_SETS:
        if name.islower():
            return {"lower": name}
        return {"upper": name, "lower": name.lower()} if name in MERGED else {"upper": name}
    return {"upper": name, "lower": name.lower()}


def find_class(names, m):
    """Exact match first (case-sensitive), then a unique case-insensitive match."""
    m = m.strip()
    if m in names:
        return names.index(m)
    low = [n.lower() for n in names]
    if low.count(m.lower()) == 1:
        return low.index(m.lower())
    raise SystemExit(f"class '{m}' not found (or ambiguous) in {names}")


def safe_name(n):
    """File-system safe class tag (Windows does not distinguish 'a' from 'A')."""
    return n + "_" if (len(n) == 1 and n.islower()) else n[:3]
SHAPES = ["circle", "square", "triangle", "hexagon", "octagon", "star", "diamond", "line", "zigzag", "moon"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def harmonic(a, b):
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


# =========================================================================== image formatting


def to_28(img, style):
    """PIL 'L' image (white drawing on black) -> 28x28 float array in [0,1].
    style 'mnist': 20x20 box centred by centre of mass (MNIST / EMNIST convention)
    style 'quickdraw': 24x24 box centred by bounding box (QuickDraw convention)"""
    bb = img.getbbox()
    if bb is None:
        return None
    crop = img.crop(bb)
    w, h = crop.size
    box = 20.0 if style == "mnist" else 24.0
    s = box / max(w, h)
    crop = crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    a = np.asarray(crop, dtype=np.float32) / 255.0
    if a.sum() < 1e-3:
        return None
    out = np.zeros((28, 28), np.float32)
    if style == "mnist":
        ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        cy, cx = (a * ys).sum() / a.sum(), (a * xs).sum() / a.sum()
        oy, ox = int(round(14 - cy)), int(round(14 - cx))
    else:
        oy, ox = (28 - a.shape[0]) // 2, (28 - a.shape[1]) // 2
    oy = min(max(oy, 0), 28 - a.shape[0])
    ox = min(max(ox, 0), 28 - a.shape[1])
    out[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    return out


# =========================================================================== fonts

BAD_FONT_WORDS = ("wing", "symbol", "marlett", "webding", "holomdl", "mdl2", "emoji", "mtextra", "bssym",
                  "seguisym", "segmdl", "fluent", "math", "ipa", "gfs", "dingbat")


def find_fonts(user_dir=""):
    dirs = [user_dir] if user_dir else []
    if os.name == "nt":
        dirs.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
        dirs.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"))
    else:
        dirs += ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"), "/Library/Fonts"]
    files = []
    for d in dirs:
        if d and os.path.isdir(d):
            for ext in ("ttf", "otf", "TTF", "OTF"):
                files += glob.glob(os.path.join(d, "**", f"*.{ext}"), recursive=True)
    return sorted(set(f for f in files if not any(w in os.path.basename(f).lower() for w in BAD_FONT_WORDS)))


@functools.lru_cache(maxsize=4096)
def _font(font_path, size):
    try:
        return ImageFont.truetype(font_path, size)
    except Exception:
        return None


def render_glyph(ch, font_path, stroke=0, rot=0.0, size=96, style="mnist"):
    font = _font(font_path, size)
    if font is None:
        return None
    img = Image.new("L", (size * 3, size * 3), 0)
    try:
        ImageDraw.Draw(img).text((size, size // 2), ch, fill=255, font=font, stroke_width=stroke, stroke_fill=255)
    except Exception:  # some system fonts are broken for some glyphs: skip them
        return None
    if rot:
        img = img.rotate(rot, resample=Image.BILINEAR)
    return to_28(img, style)


def usable_fonts(fonts, chars, max_fonts, seed):
    """Keep fonts that really contain every character (not the 'missing glyph' box)."""
    rng = random.Random(seed)
    fonts = fonts[:]
    rng.shuffle(fonts)
    good = []
    for f in fonts:
        miss = render_glyph("\uffff", f)
        ok, imgs = True, []
        for c in chars:
            g = render_glyph(c, f)
            if g is None or (miss is not None and np.abs(g - miss).max() < 1e-3):
                ok = False
                break
            imgs.append(g)
        if ok and len(imgs) > 1 and np.abs(imgs[0] - imgs[1]).max() < 1e-3:
            ok = False
        if ok:
            good.append(f)
        if len(good) >= max_fonts:
            break
    return good


# =========================================================================== mathematical shapes


def _poly(n, r=1.0, start=np.pi / 2):
    t = start + 2 * np.pi * np.arange(n + 1) / n
    return [np.stack([r * np.cos(t), r * np.sin(t)], 1)]


def shape_polylines(name):
    """Unit-size outline(s) of each shape, as list of [k,2] arrays (y up)."""
    if name == "circle":
        return _poly(64, start=0)
    if name == "square":
        return [np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)]
    if name == "triangle":
        return _poly(3)
    if name == "hexagon":
        return _poly(6, start=0)
    if name == "octagon":
        return _poly(8, start=np.pi / 8)
    if name == "star":
        t = np.pi / 2 + np.pi * np.arange(11) / 5
        r = np.where(np.arange(11) % 2 == 0, 1.0, 0.4)
        return [np.stack([r * np.cos(t), r * np.sin(t)], 1)]
    if name == "diamond":
        return [np.array([[0, 1], [0.6, 0], [0, -1], [-0.6, 0], [0, 1]], float)]
    if name == "line":
        return [np.array([[-1, 0], [1, 0]], float)]
    if name == "zigzag":
        x = np.linspace(-1, 1, 6)
        return [np.stack([x, np.where(np.arange(6) % 2 == 0, -0.5, 0.5)], 1)]
    if name == "moon":
        th = np.linspace(0.75, 2 * np.pi - 0.75, 48)
        outer = np.stack([np.cos(th), np.sin(th)], 1)
        ph = np.linspace(2 * np.pi - 1.083, 1.083, 40)
        inner = np.stack([0.3696 + 0.7696 * np.cos(ph), 0.7696 * np.sin(ph)], 1)
        return [np.concatenate([outer, inner, outer[:1]])]
    raise KeyError(name)


def render_shape(name, stroke=12, rot=0.0, aspect=1.0, wobble=0.0, rng=None, style="quickdraw"):
    """Draw a shape outline. wobble>0 imitates a hand-drawn stroke (used only for the fake test data)."""
    rng = rng or np.random
    img = Image.new("L", (256, 256), 0)
    d = ImageDraw.Draw(img)
    a = np.deg2rad(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for pl in shape_polylines(name):
        if wobble > 0:  # densify + smooth random displacement
            seg = [np.linspace(pl[i], pl[i + 1], 12, endpoint=False) for i in range(len(pl) - 1)] + [pl[-1:]]
            pl = np.concatenate(seg)
            noise = np.cumsum(rng.randn(*pl.shape), 0) * wobble * 0.02
            noise -= np.linspace(0, 1, len(pl))[:, None] * noise[-1]
            pl = pl + noise + rng.randn(1, 2) * 0.0
        p = (pl * np.array([aspect, 1.0])) @ R.T
        pts = [(128 + 95 * x, 128 - 95 * y) for x, y in p]
        d.line(pts, fill=255, width=int(stroke), joint="curve")
    return to_28(img, style)


# =========================================================================== template images


def load_templates(tdir, cls, style):
    """Clean images of one class (silhouette, clipart, drawing), converted to outline sketches.
    Returns dict variant -> list of 28x28 arrays. Variant = file-name prefix before '_'
    (e.g. body_x.png, face_x.png); files without '_' go to variant 'template'."""
    files = []
    for ext in ("png", "jpg", "jpeg", "bmp", "PNG", "JPG", "JPEG"):
        files += glob.glob(os.path.join(tdir, cls, f"*.{ext}"))
    groups = {}
    for f in sorted(set(files)):
        b = os.path.basename(f)
        groups.setdefault(b.split("_")[0] if "_" in b else "template", []).append(f)
    return {g: _template_images(fs, style) for g, fs in groups.items()}


def _template_images(files, style):
    out = []
    for f in files:
        im = Image.open(f).convert("L")
        im.thumbnail((256, 256))
        a = np.asarray(im, np.float32)
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()
        if border > 127:  # dark object on light background -> invert
            a = 255 - a
        mask = Image.fromarray(((a > 60) * 255).astype(np.uint8))
        for img in (mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5)), mask):
            for rot in (0, -8, 8):
                for flip in (False, True):
                    x = img.rotate(rot, resample=Image.BILINEAR, expand=True)
                    if flip:
                        x = x.transpose(Image.FLIP_LEFT_RIGHT)
                    g = to_28(x, style)
                    if g is not None:
                        out.append(g)
    return out


# =========================================================================== hi-res descriptor images (figures only)


def to_square(img, size=160, margin=0.12):
    """PIL 'L' image (white on black) -> size x size float array in [0,1], drawing centred."""
    bb = img.getbbox()
    if bb is None:
        return np.zeros((size, size), np.float32)
    crop = img.crop(bb)
    w, h = crop.size
    s = size * (1 - 2 * margin) / max(w, h)
    crop = crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    out = Image.new("L", (size, size), 0)
    out.paste(crop, ((size - crop.size[0]) // 2, (size - crop.size[1]) // 2))
    return np.asarray(out, np.float32) / 255.0


def hires_glyph(ch, font_path, size=160):
    font = _font(font_path, 220)
    if font is None:
        return np.zeros((size, size), np.float32)
    img = Image.new("L", (660, 660), 0)
    try:
        ImageDraw.Draw(img).text((220, 110), ch, fill=255, font=font)
    except Exception:
        return np.zeros((size, size), np.float32)
    return to_square(img, size)


def hires_shape(name, size=160):
    img = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(img)
    for pl in shape_polylines(name):
        d.line([(256 + 190 * x, 256 - 190 * y) for x, y in pl], fill=255, width=16, joint="curve")
    return to_square(img, size)


def hires_templates(tdir, cls, size=160):
    """dict variant -> filled silhouette of the first template file of that variant."""
    files = []
    for ext in ("png", "jpg", "jpeg", "bmp", "PNG", "JPG", "JPEG"):
        files += glob.glob(os.path.join(tdir, cls, f"*.{ext}"))
    out = {}
    for f in sorted(set(files)):
        b = os.path.basename(f)
        var = b.split("_")[0] if "_" in b else "template"
        if var in out:
            continue
        im = Image.open(f).convert("L")
        im.thumbnail((512, 512))
        arr = np.asarray(im, np.float32)
        if np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]]).mean() > 127:
            arr = 255 - arr
        out[var] = to_square(Image.fromarray(((arr > 60) * 255).astype(np.uint8)), size)
    return out


# =========================================================================== data


def download(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log(f"downloading {url}")
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def load_quickdraw(a, names):
    xs_tr, ys_tr, xs_te, ys_te = [], [], [], []
    rng = np.random.RandomState(a.seed)
    for ci, n in enumerate(names):
        path = os.path.join(a.data_root, "quickdraw", f"{n}.npy")
        download("https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/" + urllib.parse.quote(n) + ".npy", path)
        arr = np.load(path, mmap_mode="r")
        idx = rng.choice(len(arr), min(len(arr), a.qd_train + a.qd_test), replace=False)
        x = np.asarray(arr[np.sort(idx)], dtype=np.float32).reshape(-1, 28, 28) / 255.0
        x = x[rng.permutation(len(x))]
        xs_tr.append(x[: a.qd_train]); ys_tr += [ci] * len(x[: a.qd_train])
        xs_te.append(x[a.qd_train:]); ys_te += [ci] * len(x[a.qd_train:])
    trx, tex = torch.tensor(np.concatenate(xs_tr)), torch.tensor(np.concatenate(xs_te))
    border = torch.cat([trx[:2000, 0], trx[:2000, -1]]).mean()
    if border > 0.5:  # make sure drawing is white on black
        trx, tex = 1 - trx, 1 - tex
    return trx, torch.tensor(ys_tr), tex, torch.tensor(ys_te)


def load_data(a, fonts):
    """Returns train_x [N,28,28] in [0,1], train_y, test_x, test_y, class names, image style."""
    if a.dataset in ("fake", "fake_balanced"):  # smoke test: 'handwriting' = other fonts + distortion
        names = list(LETTERS[: a.fake_classes]) if a.dataset == "fake" else list(FAKE_BALANCED)
        hw_fonts = fonts[len(fonts) // 2:]
        xs, ys = [], []
        rng = np.random.RandomState(0)
        for ci, c in enumerate(names):
            chars = list(glyph_variants(c, a.dataset).values())
            for _ in range(a.fake_per_class):
                ch = c if rng.rand() < 0.5 else c.lower()
                if a.dataset == "fake_balanced":
                    ch = chars[rng.randint(len(chars))]
                g = None
                while g is None:
                    g = render_glyph(ch, hw_fonts[rng.randint(len(hw_fonts))], int(rng.randint(2, 9)), float(rng.uniform(-15, 15)))
                xs.append(g)
                ys.append(ci)
        style = "mnist"
    elif a.dataset == "fake_shapes":  # smoke test: 'hand-drawn' = wobbly shapes
        names = a.qd_classes.split(",") if a.qd_classes else SHAPES
        xs, ys = [], []
        rng = np.random.RandomState(0)
        for ci, n in enumerate(names):
            for _ in range(a.fake_per_class):
                xs.append(render_shape(n, rng.uniform(6, 22), rng.uniform(-25, 25), rng.uniform(0.7, 1.3), 1.0, rng))
                ys.append(ci)
        style = "quickdraw"
    elif a.dataset == "quickdraw":
        names = a.qd_classes.split(",") if a.qd_classes else SHAPES
        names = [n.strip() for n in names]
        trx, tr_y, tex, te_y = load_quickdraw(a, names)
        return trx, tr_y, tex, te_y, names, "quickdraw"
    else:
        import torchvision
        if a.dataset == "emnist_balanced":
            tr = torchvision.datasets.EMNIST(a.data_root, split="balanced", train=True, download=True)
            te = torchvision.datasets.EMNIST(a.data_root, split="balanced", train=False, download=True)
            fix = lambda d: d.transpose(1, 2).contiguous().float() / 255.0  # EMNIST is stored transposed
            return fix(tr.data), tr.targets.clone(), fix(te.data), te.targets.clone(), list(BALANCED), "mnist"
        if a.dataset == "emnist":
            tr = torchvision.datasets.EMNIST(a.data_root, split="letters", train=True, download=True)
            te = torchvision.datasets.EMNIST(a.data_root, split="letters", train=False, download=True)
            fix = lambda d: d.transpose(1, 2).contiguous().float() / 255.0  # EMNIST is stored transposed
            return fix(tr.data), tr.targets - 1, fix(te.data), te.targets - 1, list(LETTERS), "mnist"
        tr = torchvision.datasets.MNIST(a.data_root, train=True, download=True)
        te = torchvision.datasets.MNIST(a.data_root, train=False, download=True)
        return tr.data.float() / 255.0, tr.targets, te.data.float() / 255.0, te.targets, [str(d) for d in range(10)], "mnist"
    x, y = torch.tensor(np.stack(xs)), torch.tensor(ys)
    p = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    x, y = x[p], y[p]
    n_te = len(y) // 5
    return x[n_te:], y[n_te:], x[:n_te], y[:n_te], names, style


def build_descriptors(a, names, fonts, style):
    """Geometry descriptors: dict class -> dict variant -> tensor [n,28,28].
    Variants (e.g. 'upper' / 'lower') become separate prototypes in the *_mp methods."""
    kind = a.descriptor
    if kind == "auto":
        if a.dataset in FONT_SETS:
            kind = "fonts"
        elif all(n in SHAPES for n in names):
            kind = "shapes"
        else:
            kind = "templates"
    out = {}
    for ci, n in enumerate(names):
        if kind == "fonts":
            groups = glyph_variants(n, a.dataset)
            out[ci] = {}
            for gname, ch in groups.items():
                g = [render_glyph(ch, f, s, 0.0, style=style) for f in fonts for s in (0, 3, 6)]
                out[ci][gname] = torch.tensor(np.stack([x for x in g if x is not None]))
        elif kind == "shapes":
            g = [render_shape(n, s, r, asp, 0.0, None, style) for s in (8, 14, 20) for r in (-10, 0, 10, 45, 90)
                 for asp in (0.8, 1.0, 1.25)]
            out[ci] = {"shape": torch.tensor(np.stack([x for x in g if x is not None]))}
        else:
            if not a.templates_dir:
                raise SystemExit(f"class '{n}' has no mathematical shape: give --templates-dir with one folder per class")
            g = {k: v for k, v in load_templates(a.templates_dir, n, style).items() if v}
            if not g:
                raise SystemExit(f"no template images found in {os.path.join(a.templates_dir, n)} "
                                 f"(run: python make_templates.py --classes {','.join(names)})")
            out[ci] = {k: torch.tensor(np.stack(v)) for k, v in g.items()}
    return out, kind


def augment(x, strength=1.0):
    """GPU random affine on [B,1,28,28] images in [0,1]."""
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) - 0.5) * 2 * np.deg2rad(10) * strength
    sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2 * strength
    sh = (torch.rand(B, device=x.device) - 0.5) * 0.3 * strength
    tx = (torch.rand(B, 2, device=x.device) - 0.5) * 0.2 * strength
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0] = torch.cos(ang) / sc
    th[:, 0, 1] = -torch.sin(ang) / sc + sh
    th[:, 1, 0] = torch.sin(ang) / sc
    th[:, 1, 1] = torch.cos(ang) / sc
    th[:, :, 2] = tx
    grid = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


# =========================================================================== model


class Backbone(nn.Module):
    def __init__(self, width=64, feat_dim=256):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        w = width
        self.net = nn.Sequential(blk(1, w), blk(w, w), nn.MaxPool2d(2),
                                 blk(w, 2 * w), blk(2 * w, 2 * w), nn.MaxPool2d(2),
                                 blk(2 * w, 4 * w), blk(4 * w, 4 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(4 * w, feat_dim)

    def forward(self, x):
        return self.proj(self.net(x))


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(o)
        self.sc = None
        if stride != 1 or i != o:
            self.sc = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)), inplace=True)


class ResNet18(nn.Module):
    """ResNet-18 for 28x28 grey images (3x3 stem, no max-pooling, 4 stages of 2 basic blocks)."""

    def __init__(self, width=64, feat_dim=256):
        super().__init__()
        w = width
        layers = [nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
        i = w
        for o, stride in ((w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)):
            layers += [BasicBlock(i, o, stride), BasicBlock(o, o, 1)]
            i = o
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(8 * w, feat_dim)

    def forward(self, x):
        return self.proj(self.net(x))


def make_backbone(arch, width, feat_dim):
    return ResNet18(width, feat_dim) if arch == "resnet18" else Backbone(width, feat_dim)


def cos_logits(f, W, s):
    return s * F.normalize(f, dim=-1) @ F.normalize(W, dim=-1).T


def class_logits(f, R, owner, n_cls, s, rbias=None):
    """Rows R [M,D] each owned by a class; class score = max over its rows (multi-prototype).
    rbias [M]: optional per-row offset subtracted from the logits (calibration of new rows)."""
    l = cos_logits(f, R, s)
    if rbias is not None:
        l = l - rbias.unsqueeze(0)
    out = torch.full((f.shape[0], n_cls), -1e9, device=f.device)
    return out.scatter_reduce(1, owner.unsqueeze(0).expand(f.shape[0], -1), l, reduce="amax", include_self=True)


class Net(nn.Module):
    def __init__(self, n_cls, width, feat_dim, arch="cnn"):
        super().__init__()
        self.backbone = make_backbone(arch, width, feat_dim)
        self.W = nn.Parameter(torch.randn(n_cls, feat_dim) * 0.01)
        self.log_s = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    @property
    def scale(self):
        return self.log_s.exp()

    def forward(self, x):
        return cos_logits(self.backbone(x), self.W, self.scale)


class Normalizer:
    def __init__(self, mean, std):
        self.m, self.s = mean, std

    def __call__(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return (x - self.m) / self.s


def train_base(model, x, y, norm, epochs, lr, bs, dev, amp=False):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    amp = bool(amp) and dev.type == "cuda"
    scaler = None
    if amp:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:
            scaler = torch.cuda.amp.GradScaler()
    steps = epochs * (len(y) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=dev)
        tot, cor, ls = 0, 0, 0.0
        for i in range(len(y) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            if amp:
                with torch.autocast("cuda"):
                    f = model.backbone(norm(augment(x[idx].unsqueeze(1))))
                out = cos_logits(f.float(), model.W, model.scale)
                loss = F.cross_entropy(out, y[idx])
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                out = model(norm(augment(x[idx].unsqueeze(1))))
                loss = F.cross_entropy(out, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            ls += loss.item() * len(idx)
            cor += (out.argmax(1) == y[idx]).sum().item()
            tot += len(idx)
        if epochs <= 12 or (ep + 1) % max(1, epochs // 8) == 0 or ep + 1 == epochs:
            log(f"  base epoch {ep + 1}/{epochs}  loss {ls / tot:.4f}  train acc {cor / tot:.4f}")


@torch.no_grad()
def feats(backbone, x, norm, bs=2048, aug=False):
    backbone.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].unsqueeze(1)
        if aug:
            xb = augment(xb, 0.7)
        out.append(F.normalize(backbone(norm(xb)), dim=-1))
    return torch.cat(out)


# =========================================================================== geometry -> weight methods
# Wk [nk,D] known weight rows, Gk [nk,D] geometry prototypes of known classes, Gm [m,D] queries. All unit-norm.


def geo_mix(Wk, Gk, Gm, tau):
    a = torch.softmax(tau * Gm @ Gk.T, dim=-1)
    return F.normalize(a @ Wk, dim=-1), a


def geo_shift(Wk, Gk, Gm, tau):
    a = torch.softmax(tau * Gm @ Gk.T, dim=-1)
    return F.normalize(Gm + a @ (Wk - Gk), dim=-1), a


def fit_ridge(Xk_list, Wk, lam):
    X = torch.cat(Xk_list)
    Y = torch.cat([Wk[i].expand(len(x), -1) for i, x in enumerate(Xk_list)])
    D = X.shape[1]
    return torch.linalg.solve(X.T @ X + lam * len(X) / D * torch.eye(D, device=X.device), X.T @ Y)


def geo_ridge(Xk_list, Wk, Gm, lam):
    return F.normalize(Gm @ fit_ridge(Xk_list, Wk, lam), dim=-1)


class GeoMeta(nn.Module):
    """w = normalize( g + beta * attention-shift(g) + MLP(g) )"""

    def __init__(self, D, hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, D))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.log_tau = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, Wk, Gk, Gm):
        a = torch.softmax(self.log_tau.exp() * Gm @ Gk.T, dim=-1)
        return F.normalize(Gm + self.beta * (a @ (Wk - Gk)) + self.mlp(Gm), dim=-1)


def proto(x):
    return F.normalize(F.normalize(x, dim=-1).mean(0), dim=-1)


def train_geo_meta(W, Ginst, tr_f, tr_y, known, n_fake, scale, steps, dev):
    D = W.shape[1]
    net = GeoMeta(D).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    by = {c: torch.where(tr_y == c)[0] for c in known}
    kidx = {c: i for i, c in enumerate(known)}
    for st in range(steps):
        fake = random.sample(known, n_fake)
        rest = [c for c in known if c not in fake]
        sub = lambda c: Ginst[c][torch.randperm(len(Ginst[c]), device=dev)[: max(2, len(Ginst[c]) // 2)]]
        Gm = torch.stack([proto(sub(c)) for c in fake])
        Gk = torch.stack([proto(Ginst[c]) for c in rest])
        Wall = W.clone()
        Wall[[kidx[c] for c in fake]] = net(W[[kidx[c] for c in rest]], Gk, Gm)
        q = torch.cat([by[c][torch.randint(len(by[c]), (64,), device=dev)] for c in known])
        yq = torch.tensor([kidx[int(c)] for c in tr_y[q].tolist()], device=dev)
        loss = F.cross_entropy(cos_logits(tr_f[q], Wall, scale), yq)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (st + 1) % max(1, steps // 4) == 0:
            log(f"  geo_meta step {st + 1}/{steps} loss {loss.item():.4f}")
    net.eval()
    return net


# =========================================================================== evaluation


def evaluate(R, owner, te_f, te_y, scale, n_cls, missing, rbias=None):
    logit = class_logits(te_f, R, owner, n_cls, scale, rbias)
    pred = logit.argmax(1)
    mt = torch.tensor(missing, device=te_f.device)
    is_m = torch.isin(te_y, mt)
    acc_k = (pred[~is_m] == te_y[~is_m]).float().mean().item()
    acc_m = (pred[is_m] == te_y[is_m]).float().mean().item()
    acc_id = (mt[logit[is_m][:, mt].argmax(1)] == te_y[is_m]).float().mean().item()  # A vs J vs D vs M only
    return dict(acc_known=acc_k, acc_missing=acc_m, H=harmonic(acc_k, acc_m), acc_missing_only=acc_id)


def class_vector(R, owner, c):
    return F.normalize(F.normalize(R[owner == c], dim=-1).sum(0), dim=-1)


def cv_select(name, grid, fn, Wk_all, known, n_fake, tr_f, tr_y, scale, reps, dev):
    """Leave-classes-out CV on KNOWN classes only.
    fn(rest, fake, param) -> (rows [m,D], owner [m] with values in `fake`)."""
    kidx = {c: i for i, c in enumerate(known)}
    kt = torch.tensor(known, device=dev)
    sel = torch.cat([torch.where(tr_y == c)[0][:300] for c in known])
    f, y = tr_f[sel], tr_y[sel]
    rng = random.Random(123)
    draws = [rng.sample(known, n_fake) for _ in range(reps)]
    scores = {}
    for g in grid:
        hs = []
        for fake in draws:
            rest = [c for c in known if c not in fake]
            rows, own = fn(rest, fake, g)
            R = torch.cat([Wk_all[[kidx[c] for c in rest]], rows])
            owner = torch.cat([torch.tensor(rest, device=dev), own])
            n_all = int(max(known)) + 1
            pred = class_logits(f, R, owner, n_all, scale)[:, kt].argmax(1)
            pred = kt[pred]
            isf = torch.isin(y, torch.tensor(fake, device=dev))
            hs.append(harmonic((pred[~isf] == y[~isf]).float().mean().item(), (pred[isf] == y[isf]).float().mean().item()))
        scores[g] = float(np.mean(hs))
    best = max(scores, key=scores.get)
    log(f"  CV {name}: " + "  ".join(f"{k}:{v:.3f}" for k, v in scores.items()) + f"  -> {best}")
    return best, scores


def cv_calibration(name, fn, Wk_all, known, n_fake, tr_f, tr_y, scale, reps, dev,
                   grid=(-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30)):
    """Choose a logit offset gamma (in cosine units) subtracted from the NEW rows,
    by leave-classes-out CV on known classes. fn(rest, fake, draw_index) -> (rows, owner)."""
    kidx = {c: i for i, c in enumerate(known)}
    kt = torch.tensor(known, device=dev)
    sel = torch.cat([second_half(torch.where(tr_y == c)[0]) for c in known])  # disjoint from samples used by fn
    f, y = tr_f[sel], tr_y[sel]
    rng = random.Random(321)
    draws = [rng.sample(known, n_fake) for _ in range(reps)]
    n_all = int(max(known)) + 1
    scores = {g: [] for g in grid}
    for di, fake in enumerate(draws):
        rest = [c for c in known if c not in fake]
        rows, own = fn(rest, fake, di)
        R = torch.cat([Wk_all[[kidx[c] for c in rest]], rows])
        owner = torch.cat([torch.tensor(rest, device=dev), own])
        isf = torch.isin(y, torch.tensor(fake, device=dev))
        for g in grid:
            rb = torch.cat([torch.zeros(len(rest), device=dev), torch.full((len(rows),), g * float(scale), device=dev)])
            pred = kt[class_logits(f, R, owner, n_all, scale, rb)[:, kt].argmax(1)]
            scores[g].append(harmonic((pred[~isf] == y[~isf]).float().mean().item(), (pred[isf] == y[isf]).float().mean().item()))
    scores = {g: float(np.mean(v)) for g, v in scores.items()}
    best = max(scores, key=scores.get)
    log(f"  CV {name}: " + "  ".join(f"{k}:{v:.3f}" for k, v in scores.items()) + f"  -> {best}")
    return best, scores


def first_half(idx, cap=300):
    return idx[: min(cap, len(idx) // 2)]


def second_half(idx, cap=300):
    return idx[len(idx) // 2: len(idx) // 2 + cap]


def spherical_kmeans(x, k, iters=30, seed=0):
    x = F.normalize(x, dim=-1)
    if k <= 1 or len(x) <= k:
        return F.normalize(x.mean(0, keepdim=True), dim=-1) if k <= 1 else x[:k]
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = x[torch.randperm(len(x), generator=g)[:1].to(x.device)]
    for _ in range(1, k):  # k-means++ style init
        d = 1 - (x @ C.T).max(1).values
        C = torch.cat([C, x[torch.multinomial(d.clamp_min(1e-8).cpu(), 1, generator=g).to(x.device)]])
    for _ in range(iters):
        a = (x @ C.T).argmax(1)
        C = torch.stack([F.normalize(x[a == j].mean(0), dim=-1) if (a == j).any() else C[j] for j in range(k)])
    return C


# =========================================================================== linear pixel model (visual)


def train_linear(x, y, n_cls, norm, steps, dev, l2=1e-3):
    lin = nn.Linear(784, n_cls).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(len(y), (1024,), device=dev)
        loss = F.cross_entropy(lin(norm(x[idx]).reshape(len(idx), -1)), y[idx]) + l2 * lin.weight.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lin


def linear_pixel(a, trx, tr_y, tex, te_y, desc, kmask, remap, known, missing, n_cls, norm, tau, dev):
    """Linear classifier on raw pixels: the missing rows are predicted from the mean geometry image."""
    T = lambda cs: torch.tensor(cs, device=dev)
    lin_k = train_linear(trx[kmask], remap[tr_y[kmask]], len(known), norm, 3000, dev, a.lin_l2)
    lin_all = train_linear(trx, tr_y, n_cls, norm, 3000, dev, a.lin_l2)
    with torch.no_grad():
        Pk = lin_k.weight.detach()
        gpix = torch.stack([norm(torch.cat(list(desc[c].values())).to(dev)).reshape(-1, 784).mean(0) for c in range(n_cls)])
        gpix = gpix - gpix.mean(0, keepdim=True)
        gn = F.normalize(gpix, dim=-1) * Pk.norm(dim=1).mean()
        a_pix = torch.softmax(tau * F.normalize(gpix[missing], dim=-1) @ F.normalize(gpix[known], dim=-1).T, -1)
        Pm = gn[missing] + a_pix @ (Pk - gn[known])
        Wlin = torch.zeros(n_cls, 784, device=dev)
        blin = torch.zeros(n_cls, device=dev)
        Wlin[known], blin[known] = Pk, lin_k.bias.detach()
        Wlin[missing], blin[missing] = Pm, lin_k.bias.detach().mean()
        pred = (norm(tex).reshape(len(te_y), -1) @ Wlin.T + blin).argmax(1)
        ism = torch.isin(te_y, T(missing))
        lin_res = dict(acc_known=(pred[~ism] == te_y[~ism]).float().mean().item(),
                       acc_missing=(pred[ism] == te_y[ism]).float().mean().item())
        lin_res["H"] = harmonic(lin_res["acc_known"], lin_res["acc_missing"])
        true_m = lin_all.weight.detach()[missing]
        lin_res["cos_pred_vs_true"] = F.cosine_similarity(Pm, true_m, dim=1).mean().item()
    return lin_res, Pk, Pm, true_m, gpix


# =========================================================================== CLIP baselines (foundation model)

PROMPTS = {"emnist": ['a handwritten letter "{}"'], "mnist": ["a handwritten digit {}"],
           "emnist_balanced": ['a handwritten character "{}"'], "fake_balanced": ['a character "{}"'],
           "quickdraw": ["a hand-drawn sketch of a {}"], "fake": ['a letter "{}"'], "fake_shapes": ["a drawing of a {}"]}


def clip_baselines(a, names, desc, trx, tr_y, tex, te_y, known, missing, dev):
    from transformers import CLIPModel, CLIPTokenizer
    log(f"CLIP baselines with {a.clip_model}")
    model = CLIPModel.from_pretrained(a.clip_model).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(a.clip_model)
    mean = torch.tensor([0.4815, 0.4578, 0.4082], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.2686, 0.2613, 0.2758], device=dev).view(1, 3, 1, 1)

    def emb(o):  # transformers <5 returns a tensor, >=5 an output object
        if isinstance(o, torch.Tensor):
            return o
        for k in ("image_embeds", "text_embeds", "pooler_output"):
            if getattr(o, k, None) is not None:
                return getattr(o, k)
        return o[0]

    @torch.no_grad()
    def img_feats(x, bs=256):
        out = []
        for i in range(0, len(x), bs):
            xb = x[i:i + bs].to(dev).unsqueeze(1)
            xb = 1 - xb  # dark drawing on white background, like normal images
            xb = F.interpolate(xb, size=224, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                f = model.get_image_features(pixel_values=(xb - mean) / std)
            out.append(F.normalize(emb(f).float(), dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def text_feats(texts):
        t = tok(texts, padding=True, return_tensors="pt").to(dev)
        return F.normalize(emb(model.get_text_features(**t)).float(), dim=-1)

    n_cls = len(names)
    te_c = img_feats(tex)
    sub = torch.cat([torch.where(tr_y == c)[0][:500] for c in range(n_cls)])
    tr_c, tr_yc = img_feats(trx[sub]), tr_y[sub]
    real_mean = torch.stack([F.normalize(tr_c[tr_yc == c].mean(0), dim=-1) for c in range(n_cls)])
    s = torch.tensor(100.0, device=dev)
    T = lambda cs: torch.tensor(cs, device=dev)
    out = {}

    # (1) CLIP text zero-shot for ALL classes (pure foundation model, no training data at all)
    rows, own = [], []
    for c, n in enumerate(names):
        variants = [n, n.lower()] if (a.dataset in ("emnist", "fake") and n.isalpha()) else [n]
        for v in variants:
            for ptn in PROMPTS.get(a.dataset, ["a {}"]):
                rows.append(text_feats([ptn.format(v)])[0])
                own.append(c)
    r = evaluate(torch.stack(rows), T(own), te_c, te_y, s, n_cls, missing)
    r["zero_shot"] = True
    out["clip_text"] = r

    # (2) CLIP image features: known classes from real data, missing classes imprinted from geometry renderings
    gm = [(F.normalize(img_feats(imgs).mean(0), dim=-1), c) for c in missing for imgs in desc[c].values()]
    R = torch.cat([real_mean[known], torch.stack([g for g, _ in gm])])
    owner = torch.cat([T(known), T([c for _, c in gm])])
    r = evaluate(R, owner, te_c, te_y, s, n_cls, missing)
    r["zero_shot"] = True
    out["clip_geo_imprint_mp"] = r

    # (3) CLIP oracle: missing classes from real data
    r = evaluate(real_mean, T(list(range(n_cls))), te_c, te_y, s, n_cls, missing)
    r["zero_shot"] = False
    out["clip_oracle"] = r
    for k, v in out.items():
        log(f"  {k:<20s} known {v['acc_known']:.3f} missing {v['acc_missing']:.3f} H {v['H']:.3f}")
    return out


# =========================================================================== main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="emnist",
                   choices=["emnist", "emnist_balanced", "mnist", "quickdraw", "fake", "fake_shapes", "fake_balanced"])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--missing", default="", help="classes never seen in training, e.g. A,J,D,M or triangle,hexagon")
    p.add_argument("--descriptor", default="auto", choices=["auto", "fonts", "shapes", "templates"])
    p.add_argument("--templates-dir", default="", help="folder with one sub-folder of clean images per class")
    p.add_argument("--qd-classes", default="", help="QuickDraw classes, default = the 10 geometric shapes")
    p.add_argument("--qd-train", type=int, default=6000)
    p.add_argument("--qd-test", type=int, default=1000)
    p.add_argument("--fonts-dir", default="")
    p.add_argument("--max-fonts", type=int, default=40)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--feat-dim", type=int, default=256)
    p.add_argument("--base-epochs", type=int, default=0, help="0 = auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--meta-steps", type=int, default=2000)
    p.add_argument("--cv-reps", type=int, default=20)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--base-cache", default="")
    p.add_argument("--lin-l2", type=float, default=1e-3)
    p.add_argument("--fake-classes", type=int, default=12)
    p.add_argument("--fake-per-class", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="./results_geo")
    p.add_argument("--clip", action="store_true", help="also run CLIP baselines (needs: pip install transformers)")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--no-figures", action="store_true")
    # ---- extended experiments
    p.add_argument("--arch", default="cnn", choices=["cnn", "resnet18"])
    p.add_argument("--no-amp", action="store_true", help="resnet18 is trained with mixed precision unless this is given")
    p.add_argument("--known-subset", type=int, default=0, help="keep only K known classes (0 = all)")
    p.add_argument("--known-seed", type=int, default=0, help="seed of the nested known-class subsets")
    p.add_argument("--min-steps", type=int, default=0, help="train the backbone for at least this many steps")
    p.add_argument("--font-seed", type=int, default=-1, help="seed of the font selection (-1 = --seed)")
    p.add_argument("--font-sweep", default="", help="e.g. 1,2,5,10,20,40: evaluate random font subsets of these sizes")
    p.add_argument("--font-reps", type=int, default=10)
    p.add_argument("--font-pool", type=int, default=80, help="number of usable fonts the subsets are drawn from")
    p.add_argument("--skip-learned", action="store_true", help="skip geo_mix / geo_ridge / geo_meta / calibration")
    p.add_argument("--no-linear", action="store_true", help="skip the linear pixel model")
    p.add_argument("--save-embed", action="store_true", help="save embed.npz for the atlas / gallery figures")
    p.add_argument("--embed-per-class", type=int, default=400)
    p.add_argument("--embed-topk", type=int, default=16)
    a = p.parse_args()
    set_seed(a.seed)
    dev = torch.device(a.device)

    # ---------------- fonts (only needed for letters / digits)
    fonts, font_pool = [], []
    fake_fonts = a.dataset in ("fake", "fake_balanced")
    if a.dataset in FONT_SETS or a.descriptor == "fonts":
        probe = LETTERS + LETTERS.lower()
        if a.dataset == "mnist":
            probe = DIGITS
        elif a.dataset in CASE_SETS:
            probe = DIGITS + probe
        all_fonts = find_fonts(a.fonts_dir)
        n_need = a.max_fonts * (2 if fake_fonts else 1)
        n_pool = max(n_need, a.font_pool) if (a.font_sweep and not fake_fonts) else n_need
        font_pool = usable_fonts(all_fonts, probe, n_pool, a.seed if a.font_seed < 0 else a.font_seed)
        fonts = font_pool[:n_need]
        if len(fonts) < (2 if fake_fonts else 1):
            raise SystemExit(f"only {len(fonts)} usable fonts found; use --fonts-dir")
        log(f"{len(fonts)} usable fonts (of {len(all_fonts)} found)")
    desc_fonts = fonts[: len(fonts) // 2] if fake_fonts else fonts

    # ---------------- data
    trx, tr_y, tex, te_y, names, style = load_data(a, fonts)
    n_cls = len(names)
    if not a.missing:
        a.missing = {"emnist": "A,J,D,M", "emnist_balanced": "A,J,D,M", "mnist": "3,7", "fake": "B,E,H",
                     "fake_balanced": "B,J,a"}.get(a.dataset, ",".join(names[2:4]))
    missing = sorted(find_class(names, m) for m in a.missing.split(","))
    known = [c for c in range(n_cls) if c not in missing]
    if 0 < a.known_subset < len(known):  # nested random subsets of the known classes
        pool_k = known[:]
        random.Random(a.known_seed).shuffle(pool_k)
        keep = sorted(pool_k[: a.known_subset] + missing)
        lut = torch.full((n_cls,), -1, dtype=torch.long)
        lut[keep] = torch.arange(len(keep))
        mtr, mte = lut[tr_y] >= 0, lut[te_y] >= 0
        trx, tr_y, tex, te_y = trx[mtr], lut[tr_y[mtr]], tex[mte], lut[te_y[mte]]
        miss_names = [names[m] for m in missing]
        names = [names[c] for c in keep]
        n_cls = len(names)
        missing = sorted(names.index(m) for m in miss_names)
        known = [c for c in range(n_cls) if c not in missing]
        log(f"known classes restricted to {len(known)}: {' '.join(names[c] for c in known)}")
    log(f"dataset={a.dataset} classes={n_cls} missing={[names[m] for m in missing]} arch={a.arch} device={dev}")
    if a.base_epochs == 0:
        a.base_epochs = {"emnist": 8, "emnist_balanced": 8, "mnist": 6, "quickdraw": 10}.get(a.dataset, 15)
    tag = "".join(safe_name(names[m]) for m in missing)
    out_dir = os.path.join(a.out, f"{a.dataset}_miss_{tag}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)

    trx, tr_y, tex, te_y = trx.to(dev), tr_y.to(dev), tex.to(dev), te_y.to(dev)
    norm = Normalizer(trx.mean().item(), trx.std().item())

    desc, desc_kind = build_descriptors(a, names, desc_fonts, style)
    log(f"geometry descriptors: {desc_kind}, {sum(len(v) for d in desc.values() for v in d.values())} renderings")

    # ---------------- base model on KNOWN classes only
    kmask = torch.isin(tr_y, torch.tensor(known, device=dev))
    remap = torch.full((n_cls,), -1, dtype=torch.long, device=dev)
    remap[known] = torch.arange(len(known), device=dev)
    model = Net(len(known), a.width, a.feat_dim, a.arch).to(dev)
    if a.min_steps > 0:
        a.base_epochs = max(a.base_epochs, math.ceil(a.min_steps / max(1, int(kmask.sum()) // a.batch_size)))
    if a.base_cache and os.path.exists(a.base_cache):
        model.load_state_dict(torch.load(a.base_cache, map_location=dev))
        log(f"loaded base model {a.base_cache}")
    else:
        log(f"training base model on {int(kmask.sum())} images of {len(known)} known classes")
        train_base(model, trx[kmask], remap[tr_y[kmask]], norm, a.base_epochs, a.lr, a.batch_size, dev,
                   amp=(a.arch == "resnet18" and not a.no_amp))
        torch.save(model.state_dict(), os.path.join(out_dir, "base_model.pt"))
        if a.base_cache:
            os.makedirs(os.path.dirname(os.path.abspath(a.base_cache)) or ".", exist_ok=True)
            torch.save(model.state_dict(), a.base_cache)
    model.eval()
    scale = model.scale.detach()
    Wk_all = F.normalize(model.W.detach(), dim=-1)
    bb = model.backbone
    tr_f, te_f = feats(bb, trx, norm), feats(bb, tex, norm)
    with torch.no_grad():
        kt = torch.isin(te_y, torch.tensor(known, device=dev))
        acc0 = (cos_logits(te_f[kt], Wk_all, scale).argmax(1) == remap[te_y[kt]]).float().mean().item()
    log(f"base model accuracy on known classes: {acc0:.4f}")

    # ---------------- geometry features
    Gv = {}  # class -> list of variant prototypes
    Ginst = {}
    for c in range(n_cls):
        insts = []
        Gv[c] = []
        for gname, imgs in desc[c].items():
            x = imgs.to(dev)
            fi = torch.cat([feats(bb, x, norm), feats(bb, x, norm, aug=True)])
            insts.append(fi)
            Gv[c].append(proto(fi))
        Ginst[c] = torch.cat(insts)
    G = torch.stack([proto(Ginst[c]) for c in range(n_cls)])
    multi = max(len(v) for v in Gv.values()) > 1
    oracle = torch.stack([F.normalize(tr_f[tr_y == c].mean(0), dim=-1) for c in range(n_cls)])

    kpos = {c: i for i, c in enumerate(known)}
    nf = len(missing)
    Wk_of = lambda cs: Wk_all[[kpos[c] for c in cs]]
    T = lambda cs: torch.tensor(cs, device=dev)

    def mp_keys(rest):  # every variant prototype of known classes, with its class weight
        K = torch.stack([g for c in rest for g in Gv[c]])
        V = torch.stack([Wk_all[kpos[c]] for c in rest for _ in Gv[c]])
        return K, V

    def mp_rows(fake):
        Q = torch.stack([g for c in fake for g in Gv[c]])
        own = torch.tensor([c for c in fake for _ in Gv[c]], device=dev)
        return Q, own

    def shift_mp(rest, fake, tau):
        K, V = mp_keys(rest)
        Q, own = mp_rows(fake)
        a_ = torch.softmax(tau * Q @ K.T, -1)
        return F.normalize(Q + a_ @ (V - K), dim=-1), own

    # ---------------- hyperparameters, chosen on KNOWN classes only
    log("leave-classes-out CV on known classes (no missing-class data used)")
    taus = [1, 3, 5, 10, 20, 50]
    cv = {}
    learned = not a.skip_learned
    tau_mix = lam = gam_geo = gam_r5 = None
    if learned:
        tau_mix, cv["geo_mix"] = cv_select("geo_mix tau", taus, lambda r, f, t: (geo_mix(Wk_of(r), G[r], G[f], t)[0], T(f)),
                                           Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)
    tau_sh, cv["geo_shift"] = cv_select("geo_shift tau", taus, lambda r, f, t: (geo_shift(Wk_of(r), G[r], G[f], t)[0], T(f)),
                                        Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)
    if learned:
        lam, cv["geo_ridge"] = cv_select("geo_ridge lambda", [0.01, 0.1, 1.0, 10.0, 100.0],
                                         lambda r, f, l: (geo_ridge([Ginst[c] for c in r], Wk_of(r), G[f], l), T(f)),
                                         Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)
    tau_mp, cv["geo_shift_mp"] = cv_select("geo_shift_mp tau", taus, shift_mp, Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)

    def real_rows(fake, k, gen, mp=False):
        """k real samples per class (from the first 300 train samples, disjoint from calibration CV)."""
        rows, own = [], []
        for c in fake:
            idx = first_half(torch.where(tr_y == c)[0]).cpu()
            fx = tr_f[idx[torch.randperm(len(idx), generator=gen)[:k]].to(dev)]
            if mp and len(Gv[c]) > 1:  # group the real shots by nearest geometric variant
                asg = (fx @ torch.stack(Gv[c]).T).argmax(1)
                for v in range(len(Gv[c])):
                    if (asg == v).any():
                        rows.append(proto(fx[asg == v]))
                        own.append(c)
            else:
                rows.append(proto(fx))
                own.append(c)
        return torch.stack(rows), torch.tensor(own, device=dev)

    meta = None
    if learned:
        gam_geo, cv["geo_shift_mp_cal"] = cv_calibration("calibration geo_shift_mp", lambda r, f, d: shift_mp(r, f, tau_mp),
                                                         Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)
        gam_r5, cv["real_5shot_cal"] = cv_calibration("calibration real_5shot",
                                                      lambda r, f, d: real_rows(f, 5, torch.Generator().manual_seed(999 + d)),
                                                      Wk_all, known, nf, tr_f, tr_y, scale, a.cv_reps, dev)
        log("meta-training geo_meta on known classes")
        meta = train_geo_meta(Wk_all, Ginst, tr_f, tr_y, known, nf, scale, a.meta_steps, dev)

    # ---------------- build missing weights: zero real samples of missing classes
    Gk, Gm = G[known], G[missing]
    pred_rows = {}
    set_seed(a.seed)
    pred_rows["random"] = (F.normalize(torch.randn(nf, a.feat_dim, device=dev), dim=-1), T(missing))
    pred_rows["glyph_imprint"] = (Gm, T(missing))
    if learned:
        w, alpha_mix = geo_mix(Wk_all, Gk, Gm, tau_mix)
        pred_rows["geo_mix"] = (w, T(missing))
    w, alpha_sh = geo_shift(Wk_all, Gk, Gm, tau_sh)
    pred_rows["geo_shift"] = (w, T(missing))
    if learned:
        pred_rows["geo_ridge"] = (geo_ridge([Ginst[c] for c in known], Wk_all, Gm, lam), T(missing))
        with torch.no_grad():
            pred_rows["geo_meta"] = (meta(Wk_all, Gk, Gm), T(missing))
    pred_rows["glyph_imprint_mp"] = mp_rows(missing)
    pred_rows["geo_shift_mp"] = shift_mp(known, missing, tau_mp)
    row_bias = {}
    if learned:
        pred_rows["geo_shift_mp_cal"] = pred_rows["geo_shift_mp"]
        row_bias["geo_shift_mp_cal"] = gam_geo

    R_known, own_known = Wk_all, T(known)
    res = {}
    def rb_for(n_new, gam):
        return torch.cat([torch.zeros(len(known), device=dev), torch.full((n_new,), gam * float(scale), device=dev)])

    for nme, (rows, own) in pred_rows.items():
        R, owner = torch.cat([R_known, rows]), torch.cat([own_known, own])
        r = evaluate(R, owner, te_f, te_y, scale, n_cls, missing,
                     rb_for(len(rows), row_bias[nme]) if nme in row_bias else None)
        r["cos_to_oracle"] = float(np.mean([(class_vector(rows, own, c) * oracle[c]).sum().item() for c in missing]))
        r["zero_shot"] = True
        res[nme] = r

    # ---------------- references with REAL samples of the missing classes
    def run_ref(name, make_rows, gam=None, episodes=a.episodes):
        rs = []
        for ep in range(episodes):
            rows, own = make_rows(ep)
            r = evaluate(torch.cat([R_known, rows]), torch.cat([own_known, own]), te_f, te_y, scale, n_cls, missing,
                         rb_for(len(rows), gam) if gam is not None else None)
            r["cos_to_oracle"] = float(np.mean([(class_vector(rows, own, c) * oracle[c]).sum().item() for c in missing]))
            rs.append(r)
        out = {kk: float(np.mean([x[kk] for x in rs])) for kk in rs[0]}
        out.update({kk + "_std": float(np.std([x[kk] for x in rs])) for kk in ("acc_missing", "H")})
        out["zero_shot"] = False
        res[name] = out

    for k in (1, 5):
        run_ref(f"real_{k}shot", lambda ep: real_rows(missing, k, torch.Generator().manual_seed(100 * k + ep)))
        run_ref(f"real_{k}shot_mp", lambda ep: real_rows(missing, k, torch.Generator().manual_seed(100 * k + ep), mp=True))
    if learned:
        run_ref("real_5shot_cal", lambda ep: real_rows(missing, 5, torch.Generator().manual_seed(500 + ep)), gam=gam_r5)

    def hybrid(ep):  # geometry rows + one real shot as an extra row
        rr, ro = real_rows(missing, 1, torch.Generator().manual_seed(100 + ep))
        gr, go = pred_rows["geo_shift_mp"]
        return torch.cat([gr, rr]), torch.cat([go, ro])
    run_ref("geo_mp+real_1shot", hybrid)

    run_ref("oracle_imprint", lambda ep: (oracle[missing], T(missing)), episodes=1)
    run_ref("oracle_mp", lambda ep: (torch.cat([spherical_kmeans(tr_f[tr_y == c], len(Gv[c]), seed=a.seed) for c in missing]),
                                     torch.tensor([c for c in missing for _ in Gv[c]], device=dev)), episodes=1)

    if a.clip:
        try:
            res.update(clip_baselines(a, names, desc, trx, tr_y, tex, te_y, known, missing, dev))
        except Exception as e:
            log(f"CLIP baselines skipped ({type(e).__name__}: {e})")

    # ---------------- effect of the number of fonts (random subsets of a font pool)
    sweep = []
    if a.font_sweep and desc_kind == "fonts":
        pool = desc_fonts if fake_fonts else font_pool
        counts = sorted({min(int(v), len(pool)) for v in a.font_sweep.split(",") if int(v) > 0})
        log(f"font sweep: subsets of {counts} fonts drawn from a pool of {len(pool)}")
        imgs, key = [], []  # one feature bank for every (class, variant, font)
        for c in range(n_cls):
            for vi, ch in enumerate(glyph_variants(names[c], a.dataset).values()):
                for fi, fpath in enumerate(pool):
                    for st in (0, 3, 6):
                        g = render_glyph(ch, fpath, st, 0.0, style=style)
                        if g is not None:
                            imgs.append(g)
                            key.append((c, vi, fi))
        xb = torch.tensor(np.stack(imgs)).to(dev)
        fb = torch.stack([feats(bb, xb, norm), feats(bb, xb, norm, aug=True)], 1)  # [N,2,D]
        key = torch.tensor(key, device=dev)
        nvar = [len(glyph_variants(names[c], a.dataset)) for c in range(n_cls)]

        def sweep_protos(sub):
            in_sub = torch.isin(key[:, 2], torch.tensor(sub, device=dev))
            Gv_s, G_s = {}, []
            for c in range(n_cls):
                mc = in_sub & (key[:, 0] == c)
                Gv_s[c] = [proto(fb[mc & (key[:, 1] == v)].reshape(-1, fb.shape[-1])) for v in range(nvar[c])]
                G_s.append(proto(fb[mc].reshape(-1, fb.shape[-1])))
            return Gv_s, torch.stack(G_s)

        for n in counts:
            reps = 1 if n >= len(pool) else a.font_reps
            for rp in range(reps):
                sub = sorted(random.Random(7919 * n + rp).sample(range(len(pool)), n))
                Gv_s, G_s = sweep_protos(sub)
                Q = torch.stack([g for c in missing for g in Gv_s[c]])
                Qo = torch.tensor([c for c in missing for _ in Gv_s[c]], device=dev)
                K = torch.stack([g for c in known for g in Gv_s[c]])
                V = torch.stack([Wk_all[kpos[c]] for c in known for _ in Gv_s[c]])
                cand = {"glyph_imprint": (G_s[missing], T(missing)),
                        "geo_shift": (geo_shift(Wk_all, G_s[known], G_s[missing], tau_sh)[0], T(missing)),
                        "glyph_imprint_mp": (Q, Qo),
                        "geo_shift_mp": (F.normalize(Q + torch.softmax(tau_mp * Q @ K.T, -1) @ (V - K), dim=-1), Qo)}
                for nme, (rows, own) in cand.items():
                    r = evaluate(torch.cat([R_known, rows]), torch.cat([own_known, own]), te_f, te_y, scale, n_cls, missing)
                    r["cos_to_oracle"] = float(np.mean([(class_vector(rows, own, c) * oracle[c]).sum().item() for c in missing]))
                    r.update(n_fonts=n, rep=rp, method=nme)
                    sweep.append(r)
            log(f"  {n:3d} fonts: " + "  ".join(
                f"{m} H {np.mean([r['H'] for r in sweep if r['n_fonts'] == n and r['method'] == m]):.3f}"
                for m in ("glyph_imprint", "glyph_imprint_mp", "geo_shift_mp")))

    # ---------------- features / prototypes / retrieved samples for the atlas and gallery figures
    if a.save_embed:
        gen = torch.Generator().manual_seed(0)
        sel = []
        for c in range(n_cls):
            idx = torch.where(te_y == c)[0].cpu()
            sel.append(idx[torch.randperm(len(idx), generator=gen)[: a.embed_per_class]])
        sel = torch.cat(sel).to(dev)
        rows_g, own_g = pred_rows["glyph_imprint_mp"]
        rows_s, _ = pred_rows["geo_shift_mp"]
        Rg, og = torch.cat([R_known, rows_g]), torch.cat([own_known, own_g])
        pred_g = class_logits(te_f, Rg, og, n_cls, scale).argmax(1)
        var_names = [gname for c in missing for gname in desc[c]]
        hires = []
        tpl = {names[c]: hires_templates(a.templates_dir, names[c]) for c in missing} if desc_kind == "templates" else {}
        for c in missing:
            for vi, (gname, ch) in enumerate((glyph_variants(names[c], a.dataset) if desc_kind == "fonts"
                                              else {g: None for g in desc[c]}).items()):
                if desc_kind == "fonts":  # the font whose rendering is closest to the prototype
                    cand = [(fpath, render_glyph(ch, fpath, 0, 0.0, style=style)) for fpath in desc_fonts]
                    cand = [(fpath, g) for fpath, g in cand if g is not None]
                    fc = feats(bb, torch.tensor(np.stack([g for _, g in cand])).to(dev), norm)
                    hires.append(hires_glyph(ch, cand[int((fc @ Gv[c][vi]).argmax())][0]))
                elif desc_kind == "shapes":
                    hires.append(hires_shape(names[c]))
                else:
                    hires.append(tpl[names[c]].get(gname, np.zeros((160, 160), np.float32)))
        k_top = min(a.embed_topk, len(te_y))
        top = torch.topk(te_f @ rows_g.T, k_top, dim=0)  # nearest unseen test samples of every prototype
        u8 = lambda t: (t.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        np.savez_compressed(
            os.path.join(out_dir, "embed.npz"),
            names=np.array(names), missing=np.array(missing), known=np.array(known), descriptor=np.array(desc_kind),
            dataset=np.array(a.dataset), feat=te_f[sel].cpu().numpy().astype(np.float16), img=u8(tex[sel]),
            label=te_y[sel].cpu().numpy(), pred=pred_g[sel].cpu().numpy(),
            w_known=Wk_all.cpu().numpy(), rows_imprint=rows_g.cpu().numpy(), rows_shift=rows_s.cpu().numpy(),
            row_owner=own_g.cpu().numpy(), row_variant=np.array(var_names), row_hires=np.stack(hires),
            oracle=oracle.cpu().numpy(), top_img=u8(tex[top.indices.T]), top_label=te_y[top.indices.T].cpu().numpy(),
            top_sim=top.values.T.cpu().numpy(),
            acc_missing_class=np.array([(pred_g[te_y == c] == c).float().mean().item() for c in missing]))
        log("embed.npz saved")

    # ---------------- linear pixel model: weights are literally images
    lin_res = None
    if not a.no_linear:
        log("linear pixel model (weights = images)")
        lin_res, Pk, Pm, true_m, gpix = linear_pixel(a, trx, tr_y, tex, te_y, desc, kmask, remap, known, missing, n_cls,
                                                     norm, tau_sh, dev)
        log(f"  linear pixel model: known {lin_res['acc_known']:.3f} missing {lin_res['acc_missing']:.3f} "
            f"cos(pred,true) {lin_res['cos_pred_vs_true']:.3f}")
    # ---------------- report
    print("\n" + "=" * 96)
    print(f"{a.dataset}: missing {[names[m] for m in missing]} never seen. descriptor={desc_kind}. base acc on known = {acc0:.3f}")
    print(f"{'method':<18}{'zero-shot':>10}{'known':>9}{'missing':>9}{'H':>8}{'id-among-missing':>18}{'cos(oracle)':>13}")
    for nme, r in res.items():
        print(f"{nme:<18}{'yes' if r['zero_shot'] else 'no':>10}{r['acc_known']:9.3f}{r['acc_missing']:9.3f}"
              f"{r['H']:8.3f}{r['acc_missing_only']:18.3f}{r.get('cos_to_oracle', float('nan')):13.3f}")
    print(f"chance for id-among-missing = {1 / nf:.3f}")
    print("=" * 96)
    hp = dict(tau_mix=tau_mix, tau_shift=tau_sh, ridge_lambda=lam, tau_shift_mp=tau_mp, gamma_geo=gam_geo, gamma_real5=gam_r5)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        out = dict(args=vars(a), names=names, missing=[names[m] for m in missing], n_known=len(known),
                   descriptor=desc_kind, base_acc=acc0, results=res, hyperparams=hp,
                   cv={k: {str(kk): vv for kk, vv in v.items()} for k, v in cv.items()})
        if lin_res is not None:
            out["linear_pixel"] = lin_res
        if sweep:
            out["font_sweep"] = sweep
        json.dump(out, f, indent=2)
    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        f.write("method,zero_shot,acc_known,acc_missing,H,acc_missing_only,cos_to_oracle\n")
        for nme, r in res.items():
            f.write(f"{nme},{r['zero_shot']},{r['acc_known']},{r['acc_missing']},{r['H']},{r['acc_missing_only']},{r.get('cos_to_oracle', float('nan'))}\n")

    # ---------------- figures
    if a.no_figures:
        log(f"done. results in {out_dir}")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        best = max([k for k in pred_rows if k.startswith("geo")], key=lambda k: res[k]["H"])
        rows_b, own_b = pred_rows[best]
        predv = torch.stack([class_vector(rows_b, own_b, c) for c in missing])
        cols = plt.cm.tab10(np.arange(nf) % 10)
        lab = lambda c: names[c] if len(names[c]) <= 3 else names[c][:6]

        # 1) weight-space map (PCA)
        M = torch.cat([Wk_all, oracle[missing], predv]).cpu().numpy()
        Mc = M - M[: len(known) + nf].mean(0)
        _, _, Vt = np.linalg.svd(Mc[: len(known) + nf], full_matrices=False)
        Z = Mc @ Vt[:2].T
        fig, ax = plt.subplots(figsize=(8, 7))
        for i, c in enumerate(known):
            ax.text(Z[i, 0], Z[i, 1], lab(c), fontsize=12, color="0.45", ha="center", va="center")
        for j, c in enumerate(missing):
            zo, zp = Z[len(known) + j], Z[len(known) + nf + j]
            ax.scatter(*zo, s=300, facecolors="none", edgecolors=cols[j], linewidths=2)
            ax.text(*zo, lab(c), fontsize=12, color=cols[j], ha="center", va="center", fontweight="bold")
            ax.scatter(*zp, s=120, marker="*", color=cols[j])
            ax.annotate("", xy=zo, xytext=zp, arrowprops=dict(arrowstyle="->", color=cols[j], lw=1.5))
        pad = 0.08 * (Z.max(0) - Z.min(0))
        ax.set_xlim(Z[:, 0].min() - pad[0], Z[:, 0].max() + pad[0])
        ax.set_ylim(Z[:, 1].min() - pad[1], Z[:, 1].max() + pad[1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Weight space (PCA). grey = learned weights of known classes\n"
                     f"circle = true weight of missing class, star = predicted from geometry ({best})", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "weight_map.png"), dpi=150)
        plt.close(fig)

        # 2) per missing class: geometry, real samples, which known classes its weight is built from
        nvar = max(len(desc[c]) for c in missing)
        ncol = nvar + 3 + 2
        fig, axs = plt.subplots(nf, ncol, figsize=(2.0 * ncol + 3, 2.3 * nf),
                                gridspec_kw=dict(width_ratios=[1] * (nvar + 3) + [0.2, 3.5]))
        axs = np.atleast_2d(axs)
        for j, c in enumerate(missing):
            for q in range(ncol - 1):
                axs[j, q].axis("off")
            for v, (gname, imgs) in enumerate(desc[c].items()):
                axs[j, v].imshow(imgs[0], cmap="gray")
                axs[j, v].set_title(f"geometry ({gname})" if j == 0 else "", fontsize=8)
            ridx = torch.where(te_y == c)[0][:3].cpu()
            for t in range(len(ridx)):
                axs[j, nvar + t].imshow(tex[ridx[t]].cpu(), cmap="gray")
                if j == 0 and t == 1:
                    axs[j, nvar + t].set_title("real samples (never used)", fontsize=8)
            top = torch.topk(alpha_sh[j], min(6, len(known)))
            axs[j, -1].barh([lab(known[i]) for i in top.indices.tolist()][::-1], top.values.cpu().numpy()[::-1], color=cols[j])
            cs = (predv[j] * oracle[c]).sum().item()
            axs[j, -1].set_title(f"{names[c]}: built from known classes   cos(pred, true) = {cs:.2f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "missing_classes.png"), dpi=150)
        plt.close(fig)

        # 3) linear pixel model: predicted vs true weight images
        if lin_res is None:
            log(f"figures saved (best geometry method: {best}; pixel_weights.png skipped because of --no-linear)")
            log(f"done. results in {out_dir}")
            return
        ns = min(8, len(known))
        fig, axs = plt.subplots(nf + 1, max(ns, 4), figsize=(1.6 * max(ns, 4), 1.8 * (nf + 1)))
        v = float(Pk.abs().quantile(0.99))
        for i in range(axs.shape[1]):
            axs[0, i].axis("off")
            if i < ns:
                axs[0, i].imshow(Pk[i].view(28, 28).cpu(), cmap="bwr", vmin=-v, vmax=v)
                axs[0, i].set_title(f"W[{lab(known[i])}]", fontsize=9)
        for j, c in enumerate(missing):
            for i in range(axs.shape[1]):
                axs[j + 1, i].axis("off")
            for i, (im, tt) in enumerate([(gpix[c], "geometry"), (Pm[j], "predicted W"), (true_m[j], "true W")]):
                vv = float(im.abs().max()) if i == 0 else v
                axs[j + 1, i].imshow(im.view(28, 28).cpu(), cmap="bwr", vmin=-vv, vmax=vv)
                axs[j + 1, i].set_title(f"{lab(c)}: {tt}", fontsize=8)
            axs[j + 1, 3].text(0, 0.5, f"cos = {F.cosine_similarity(Pm[j], true_m[j], dim=0).item():.2f}", fontsize=11)
        fig.suptitle("Linear model on pixels: every weight row is an image (red +, blue -)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "pixel_weights.png"), dpi=150)
        plt.close(fig)
        log(f"figures saved (best geometry method: {best})")
    except Exception as e:
        log(f"figures skipped ({e})")
    log(f"done. results in {out_dir}")


if __name__ == "__main__":
    main()
