"""Standardize the paired real / AI images and write data/manifest.csv.

Every image goes through the same steps, so file format, scale and metadata
can't tell the classes apart:
  1. apply the EXIF orientation, convert to RGB
  2. resize so the SHORT side is --short px (INTER_AREA, downscale only).
     Default 512: below every source's native size, so EVERY image (real and
     AI) is resampled once. No crop here: the full frame is kept.
  3. one uniform JPEG round (--recompress 90, 0 = off), so codec history is
     the same for both classes
  4. save as PNG with no metadata (EXIF/GPS removed)
Cropping happens at training time (random 224 crops at this scale, multi-crop
at test time), so fine pixel-level traces are not averaged away.
Then scene-level train/val/test splits are assigned (both images of a scene
always land in the same split).

Usage:
  python scripts/preprocess.py --root "<PROJE_KLASORU>"     # = s512 protocol (512 + q90)
  Splits come from the frozen `split` column of data/pairs.csv.
"""
import argparse, csv, hashlib, os, random
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # iPhone .heic originals
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    print("WARNING: pillow-heif not installed -> .heic originals cannot be read "
          "(pip install pillow-heif)")

# AI image columns in pairs.csv (paths relative to --root; empty = not generated)
GENERATORS = ["gemini", "chatgpt", "sdxl"]

MANIFEST_COLS = ["filename", "label", "source", "generator", "prompt", "scene_id",
                 "collector", "sha256", "split", "category",
                 "orig_file", "orig_format", "orig_w", "orig_h", "orig_bytes",
                 "orig_jpeg_q", "orig_had_gps", "width", "height"]


def jpeg_quality(im):
    """Rough libjpeg quality estimate from the luminance quantization table."""
    q = getattr(im, "quantization", None)
    if not q:
        return ""
    t = np.array(q[0], dtype=float)
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    s = 100.0 * t.sum() / std.sum()
    qual = (200 - s) / 2 if s <= 100 else 5000 / s
    return int(round(min(100, max(1, qual))))


def source_of(path, im):
    if "whatsapp" in os.path.basename(path).lower():
        return "whatsapp"
    make = (im.getexif().get(0x010F) or "").strip().lower()
    if make == "apple":
        return "iphone"
    return make or "unknown"


def standardize(im, short):
    a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = a.shape[:2]
    k = short / min(h, w)
    if k < 1:
        a = cv2.resize(a, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding real/, real.2/, ai/")
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--out", default="data/processed_s512")
    ap.add_argument("--manifest", default="data/manifest_s512.csv")
    ap.add_argument("--short", type=int, default=512)
    ap.add_argument("--recompress", type=int, default=90,
                    help="if >0: pass EVERY image (both classes) through one JPEG round at this "
                         "quality after resizing, so all images share the same last compression "
                         "(removes the PNG-vs-WEBP-vs-JPEG format cue between generators)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    pairs = list(csv.DictReader(open(args.pairs, encoding="utf-8")))

    # Splits are frozen once assigned: if pairs.csv has a 'split' column it is used as is,
    # so adding new scenes later never moves existing ones between train/val/test.
    groups = sorted({p["group"] for p in pairs})
    random.Random(args.seed).shuffle(groups)
    n_te, n_va = round(len(groups) * args.test), round(len(groups) * args.val)
    split_of = {g: "test" for g in groups[:n_te]}
    split_of.update({g: "val" for g in groups[n_te:n_te + n_va]})
    split_of.update({g: "train" for g in groups[n_te + n_va:]})
    for p in pairs:
        if p.get("split"):
            split_of[p["group"]] = p["split"]

    gens = [g for g in GENERATORS if g in pairs[0]]
    rows = []
    for p in pairs:
        items = [("real", "camera", p["real"])] + [("ai", g, p[g]) for g in gens if p.get(g)]
        for label, gen, rel in items:
            src = os.path.join(args.root, rel)
            im = Image.open(src)
            meta = dict(orig_file=rel, orig_format=im.format, orig_w=im.width, orig_h=im.height,
                        orig_bytes=os.path.getsize(src), orig_jpeg_q=jpeg_quality(im),
                        orig_had_gps=int(0x8825 in im.getexif()))
            if label == "real":
                # filenames no longer say "WhatsApp" after renaming, so pairs.csv carries it
                rs = p.get("real_source", "")
                source = rs if rs in ("whatsapp", "instagram", "screenshot") else source_of(src, im)
            else:
                source = gen
            sub = "real" if label == "real" else gen
            out_rel = f"{sub}/{p['scene_id']}_{sub}.png"
            dst = os.path.join(args.out, out_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            arr = standardize(im, args.short)
            if args.recompress:
                ok, buf = cv2.imencode(".jpg", arr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, args.recompress])
                arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
            Image.fromarray(arr).save(dst, compress_level=6)
            meta.update(height=arr.shape[0], width=arr.shape[1])
            sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
            rows.append(dict(filename=out_rel, label=label, source=source, generator=gen,
                             prompt=p["prompt"] if label == "ai" else "", scene_id=p["scene_id"],
                             collector=p.get("collector", ""), sha256=sha, split=split_of[p["group"]],
                             category=p.get("category", ""), **meta))

    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} images ({len(pairs)} scenes) -> {args.out}")
    print("split:", dict(Counter((r['split'], r['generator']) for r in rows)))
    print("real sources:", dict(Counter(r['source'] for r in rows if r['label'] == 'real')))


if __name__ == "__main__":
    main()
