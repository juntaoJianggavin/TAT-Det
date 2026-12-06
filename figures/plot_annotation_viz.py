"""Paper Fig. (annotation visualization): 2 groups x 2 rows, 5 images per row.

Reproduces the annotation showcase figure (2883.png in the paper, generated
as paper_bbox_show.png): rows 1/3 are raw ultrasound frames with ground-truth
bounding boxes (red, 4 px), rows 2/4 are the corresponding binary masks.

Candidates are filtered by bbox area (3%-45% of the image) and aspect ratio
(1.50-1.60), then sampled with a fixed seed (42) for reproducibility.

Usage:
    python figures/plot_annotation_viz.py --data_root /path/to/TAT-Det
"""

import argparse
import glob
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw

TARGET_H = 400      # panel height
GAP = 24            # horizontal gap
ROW_GAP = 16        # vertical gap
BOX_W = 4           # red box thickness (px)
N = 5               # images per row


def main():
    parser = argparse.ArgumentParser(description="Annotation showcase figure (bbox + mask)")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--split", default="train", help="split to sample from (default: train)")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()
    base = args.data_root
    split = args.split

    # select 10 images with moderate bbox area, in 2 groups
    random.seed(42)
    cands = []
    for ip in glob.glob(os.path.join(base, split, "images", "*.png")):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(base, split, "labels", stem + ".txt")
        if not os.path.exists(lp):
            continue
        parts = open(lp).read().strip().split()
        if len(parts) < 5:
            continue
        bw, bh = float(parts[3]), float(parts[4])
        area = bw * bh
        _img = Image.open(ip)
        ratio = _img.width / _img.height
        if 0.03 < area < 0.45 and 1.50 < ratio < 1.60:
            cands.append(ip)
    random.shuffle(cands)
    groups = [cands[:N], cands[N:2 * N]]
    print(f"candidates: {len(cands)}, selected: {len(groups[0]) + len(groups[1])} (2 groups)")

    def make_bbox_panel(ip, h):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(base, split, "labels", stem + ".txt")
        img = Image.open(ip).convert("RGB")
        W, H = img.size
        nw = int(W * h / H)
        img = img.resize((nw, h), Image.LANCZOS)
        draw = ImageDraw.Draw(img)
        parts = open(lp).read().strip().split()
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2) * nw
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * nw
        y2 = (yc + bh / 2) * h
        draw.rectangle([x1, y1, x2, y2], outline=(220, 20, 20), width=BOX_W)
        return img

    def make_mask_panel(ip, h):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(base, split, "masks", stem + ".png")
        mask = Image.open(mp).convert("L")
        W, H = mask.size
        nw = int(W * h / H)
        mask = mask.resize((nw, h), Image.NEAREST)
        return mask.convert("RGB")

    rows_panels = []
    for group in groups:
        row1 = [make_bbox_panel(ip, TARGET_H) for ip in group]   # raw + bbox
        row2 = [make_mask_panel(ip, TARGET_H) for ip in group]   # binary mask
        rows_panels.append((row1, row2))

    max_row_w = 0
    for r1, r2 in rows_panels:
        w = sum(p.width for p in r1) + GAP * (len(r1) - 1)
        max_row_w = max(max_row_w, w)

    total_h = len(rows_panels) * 2 * TARGET_H + (len(rows_panels) * 2 - 1) * ROW_GAP
    canvas = Image.new("RGB", (max_row_w, total_h), (255, 255, 255))

    y = 0
    for r1, r2 in rows_panels:
        for row in [r1, r2]:
            x = 0
            for p in row:
                canvas.paste(p, (x, y))
                x += p.width + GAP
            y += TARGET_H + ROW_GAP

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "paper_bbox_show.png"
    canvas.save(out, dpi=(300, 300))
    print(f"saved: {out}")
    print(f"size: {max_row_w} x {total_h}")


if __name__ == "__main__":
    main()