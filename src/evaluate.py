"""Robustness test for a trained checkpoint: how much does accuracy drop when
the test images are degraded the way social media / messaging apps do?

Example:
  python -m src.evaluate --ckpt checkpoints/deit_tiny_gemini_s0_1212-1838.pt --gens gemini

The model name is read from the checkpoint file name (resnet18_... / deit_tiny_...).
Writes results/robustness/<run>.json and prints a table.
"""
import argparse
import io
import json
import os
from functools import partial

import timm
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader

from src.data import ImageSet, load_manifest
from src.train import MODELS, metrics, predict


# Module-level functions + functools.partial so the perturbations can be
# pickled into DataLoader worker processes on Windows (spawn).
def _jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize(img, s):
    w, h = img.size
    return img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)


def _blur(img, r):
    return img.filter(ImageFilter.GaussianBlur(r))


def _resize_jpeg(img, s, q):
    return _jpeg(_resize(img, s), q)


PERTURB = {
    "clean": None,
    "jpeg90": partial(_jpeg, q=90), "jpeg70": partial(_jpeg, q=70), "jpeg50": partial(_jpeg, q=50),
    "resize0.75": partial(_resize, s=0.75), "resize0.5": partial(_resize, s=0.5),
    "blur1": partial(_blur, r=1.0),
    "resize0.5+jpeg70": partial(_resize_jpeg, s=0.5, q=70),  # roughly a WhatsApp re-share
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gens", nargs="+", default=["gemini"])
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--images", default="data/processed")
    ap.add_argument("--eval-crops", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    run = os.path.splitext(os.path.basename(a.ckpt))[0]
    name = "deit_tiny" if run.startswith("deit_tiny") else "resnet18"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model = timm.create_model(MODELS[name], pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.to(device)

    out = {}
    for g in a.gens:
        rows = load_manifest(a.manifest, "test", [g])
        out[g] = {}
        for pname, fn in PERTURB.items():
            ds = ImageSet(rows, a.images, False, eval_k=a.eval_crops, perturb=fn)
            dl = DataLoader(ds, batch_size=8, num_workers=a.workers)
            m = metrics(*predict(model, dl, device, amp))
            out[g][pname] = m
            print(f"[{g}] {pname:<18} acc {m['acc']:.3f}  auc {m.get('auc', float('nan')):.3f}  "
                  f"real {m['real_acc']:.3f}  ai {m['ai_acc']:.3f}")

    os.makedirs("results/robustness", exist_ok=True)
    json.dump({"run": run, "model": name, "results": out},
              open(f"results/robustness/{run}.json", "w"), indent=2)
    print(f"saved results/robustness/{run}.json")


if __name__ == "__main__":
    main()
