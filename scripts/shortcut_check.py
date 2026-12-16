"""Shortcut check: can trivial features separate real from AI?

A) metadata of the ORIGINAL files (format, size, bytes, JPEG quality)
B) simple low-level statistics of a center 224x224 crop of the PROCESSED
   images, i.e. what the models actually see (brightness, contrast,
   saturation, sharpness, high-frequency energy, 8x8 JPEG blockiness,
   PNG bits per pixel)

Both are scored with logistic regression under scene-grouped 5-fold CV.
A near 100% means the raw files leak the label (expected; that is why we
standardize). B is the number the CNN/ViT must clearly beat; if B is very
high, the images still carry an easy shortcut.

Usage: python scripts/shortcut_check.py --manifest data/manifest.csv --images data/processed
"""
import argparse, csv, json, os

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def lowlevel(path, crop=224):
    bgr = cv2.imread(path)
    H, W = bgr.shape[:2]
    y, x = (H - crop) // 2, (W - crop) // 2
    bgr = np.ascontiguousarray(bgr[y:y + crop, x:x + crop])
    ok, buf = cv2.imencode(".png", bgr)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = g.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    hf = F[r > h / 4].sum() / F.sum()
    dx = np.abs(np.diff(g, axis=1))
    block = dx[:, 7::8].mean() / (dx.mean() + 1e-6)
    return dict(brightness=g.mean(), contrast=g.std(), saturation=hsv[..., 1].mean(),
                sharpness=np.log1p(lap.var()), hf_energy=hf, blockiness=block,
                png_bpp=8 * len(buf) / (crop * crop))


def score(X, y, groups, name):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    acc = ((p > 0.5) == y).mean()
    auc = roc_auc_score(y, p)
    print(f"{name:<32} acc={acc:.3f}  auc={auc:.3f}")
    return dict(acc=round(float(acc), 3), auc=round(float(auc), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--images", default="data/processed")
    ap.add_argument("--out", default="results/shortcut_check.json")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    y = np.array([r["label"] == "ai" for r in rows], int)
    groups = [r["scene_id"] for r in rows]

    fmts = sorted({r["orig_format"] for r in rows})
    A = np.array([[float(r["orig_w"]), float(r["orig_h"]), float(r["orig_w"]) / float(r["orig_h"]),
                   np.log(float(r["orig_bytes"])), float(r["orig_jpeg_q"] or 0)]
                  + [r["orig_format"] == f for f in fmts] for r in rows], float)

    feats = [lowlevel(os.path.join(a.images, r["filename"])) for r in rows]
    names = list(feats[0])
    B = np.array([[f[k] for k in names] for f in feats])

    res = {"A_original_metadata": score(A, y, groups, "A) original file metadata"),
           "B_lowlevel_224crop": score(B, y, groups, "B) low-level stats, 224 crop")}
    res["B_single_feature_auc"] = {}
    for i, k in enumerate(names):
        auc = roc_auc_score(y, B[:, i])
        auc = max(auc, 1 - auc)
        res["B_single_feature_auc"][k] = round(float(auc), 3)
        print(f"   {k:<12} AUC={auc:.3f}  real={B[y==0,i].mean():.3f}  ai={B[y==1,i].mean():.3f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
