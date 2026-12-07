"""Patch the teaser: faithful data grids + corrected labels.

- ID grid   -> CIFAR-10-C severity-5 samples, one class per row, one corruption per column
- OOD grid  -> corrupted SVHN (svhnc_cache s5), mixed corruptions
- 'CIFAR-10' -> 'CIFAR-10-C', 'ROMA-5' -> 'SVHN-C', 'WideReseNet 40-2' -> 'WideResNet-40-2'
Original file left untouched; output saved as paper/figures/teaser_tta.png
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = "/leonardo_work/IscrC_AIM/open-set-tta-dlai"
SRC = f"{ROOT}/paper/figures/teaser_tta (3).png"
DST = f"{ROOT}/paper/figures/teaser_tta.png"
FONT = f"{ROOT}/.venv/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSerif-Bold.ttf"

im = Image.open(SRC).convert("RGBA")
a = np.array(im)

CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
               "motion_blur", "snow", "frost", "fog", "brightness", "contrast"]

rng = np.random.default_rng(0)

# ---------- build CIFAR-10-C grid (rows = classes, cols = corruptions) ----------
labels = np.load(f"{ROOT}/data/CIFAR-10-C/labels.npy")[-10000:]  # severity 5 slice
cls_idx = {c: np.where(labels == c)[0] for c in range(10)}
cifar_tiles = [[None] * 10 for _ in range(10)]
for j, corr in enumerate(CORRUPTIONS):
    imgs = np.load(f"{ROOT}/data/CIFAR-10-C/{corr}.npy", mmap_mode="r")[-10000:]
    for c in range(10):
        k = int(rng.choice(cls_idx[c]))
        cifar_tiles[c][j] = np.asarray(imgs[k])

# ---------- build SVHN-C grid (mixed corruptions) ----------
svhn_tiles = [[None] * 10 for _ in range(10)]
for j, corr in enumerate(CORRUPTIONS):
    d = np.load(f"{ROOT}/data/svhnc_cache/{corr}_s5_seed0.npz")
    x = d["x"]
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8) if x.max() <= 1.5 else np.clip(x, 0, 255).astype(np.uint8)
    if x.shape[1] == 3:  # CHW -> HWC
        x = x.transpose(0, 2, 3, 1)
    ks = rng.choice(len(x), 10, replace=False)
    for i in range(10):
        svhn_tiles[i][j] = np.asarray(x[ks[i]])

def paint_grid(arr, x0, x1, y0, y1, tiles, gap=2):
    W, H = x1 - x0 + 1, y1 - y0 + 1
    arr[y0:y1 + 1, x0:x1 + 1] = 0  # clear to transparent
    n = 10
    tw = (W - (n - 1) * gap) / n
    th = (H - (n - 1) * gap) / n
    for i in range(n):
        for j in range(n):
            px = x0 + round(j * (tw + gap)); py = y0 + round(i * (th + gap))
            w = round(tw); h = round(th)
            t = Image.fromarray(tiles[i][j]).resize((w, h), Image.LANCZOS)
            tt = np.dstack([np.array(t), np.full((h, w), 255, np.uint8)])
            arr[py:py + h, px:px + w] = tt

paint_grid(a, 0, 356, 130, 489, cifar_tiles)
paint_grid(a, 388, 751, 130, 492, svhn_tiles)

# ---------- relabel ----------
im2 = Image.fromarray(a)
dr = ImageDraw.Draw(im2)

def relabel(box, text, size=34):
    x0, y0, x1, y1 = box
    dr.rectangle([x0, y0, x1, y1], fill=(0, 0, 0, 0))
    f = ImageFont.truetype(FONT, size)
    bb = dr.textbbox((0, 0), text, font=f)
    cx = (x0 + x1) / 2 - (bb[2] - bb[0]) / 2
    cy = (y0 + y1) / 2 - (bb[3] - bb[1]) / 2 - bb[1]
    dr.text((cx, cy), text, font=f, fill=(0, 0, 0, 255))

relabel((70, 82, 285, 118), "CIFAR-10-C")          # was CIFAR-10 (90-265 x, 89-115 y)
relabel((470, 80, 668, 116), "SVHN-C")             # was ROMA-5
relabel((1630, 80, 1975, 116), "WideResNet-40-2")  # was WideReseNet 40-2

im2.save(DST)
print("saved", DST, im2.size)

# white-composited preview
bg = Image.new("RGB", im2.size, (255, 255, 255))
bg.paste(im2, mask=im2.split()[-1])
bg.save("/leonardo_scratch/large/userexternal/xdelgiud/tmp/claude-131679/-leonardo-work-IscrC-AIM-open-set-tta-dlai/1b040ae4-f99b-4042-a941-687601e124ae/scratchpad/teaser_patched_preview.png")
print("preview saved")
