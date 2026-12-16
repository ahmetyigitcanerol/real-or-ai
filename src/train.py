"""Train and evaluate one detector (ResNet-18 or DeiT-Tiny).

Examples (from the repo root):
  # in-distribution: train and test on Gemini
  python -m src.train --model resnet18 --train-gens gemini
  # cross-generator: train on Gemini, test on every generator
  python -m src.train --model deit_tiny --train-gens gemini --test-gens gemini chatgpt sdxl
  # leave-one-generator-out: train on two, test on the third
  python -m src.train --model resnet18 --train-gens gemini sdxl --test-gens chatgpt

Each run appends one row to results/results.csv and writes the full metrics
to results/runs/<run>.json. The best epoch (by val AUC) is checkpointed in
checkpoints/ (git-ignored).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import subprocess
import time

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data import ImageSet, balanced_weights, load_manifest

MODELS = {"resnet18": "resnet18.a1_in1k", "deit_tiny": "deit_tiny_patch16_224.fb_in1k"}
DEFAULT_LR = {"resnet18": 1e-3, "deit_tiny": 1e-4}  # resnet18: 3e-4 underfit (Dec 14 check)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        b, k = x.shape[:2]
        with torch.autocast(device.type, enabled=amp):
            logit = model(x.view(b * k, *x.shape[2:]).to(device, non_blocking=True)).float().view(b, k)
        probs.append(torch.sigmoid(logit.mean(1)).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def metrics(p, y):
    pred = (p > 0.5).astype(int)
    out = {"acc": float((pred == y).mean()), "n": int(len(y))}
    if len(set(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["f1"] = float(f1_score(y, pred))
    out["real_acc"] = float((pred[y == 0] == 0).mean()) if (y == 0).any() else None
    out["ai_acc"] = float((pred[y == 1] == 1).mean()) if (y == 1).any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--train-gens", nargs="+", default=["gemini"])
    ap.add_argument("--test-gens", nargs="+", default=None, help="default: same as train")
    ap.add_argument("--manifest", default="data/manifest_s512.csv")
    ap.add_argument("--images", default="data/processed_s512")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-crops", type=int, default=5, choices=[1, 5, 9])
    ap.add_argument("--no-aug", action="store_true", help="ablation: disable JPEG/blur/flip")
    ap.add_argument("--no-pretrained", action="store_true", help="ablation: train from scratch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N rows per split")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    set_seed(a.seed)
    a.lr = a.lr or DEFAULT_LR[a.model]
    test_gens = a.test_gens or a.train_gens
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    run = f"{a.model}_{'+'.join(a.train_gens)}_s{a.seed}_{datetime.datetime.now():%m%d-%H%M%S}"
    print(f"run={run} device={device}")

    def rows(split, gens):
        r = load_manifest(a.manifest, split, gens)
        if a.limit:
            random.Random(0).shuffle(r)
            r = r[: a.limit]
        return r

    tr, va = rows("train", a.train_gens), rows("val", a.train_gens)
    sampler = WeightedRandomSampler(balanced_weights(tr), num_samples=len(tr), replacement=True)
    dl_kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    train_dl = DataLoader(ImageSet(tr, a.images, True, aug=not a.no_aug), a.batch_size,
                          sampler=sampler, drop_last=True, **dl_kw)
    eval_bs = max(1, a.batch_size // a.eval_crops)
    val_dl = DataLoader(ImageSet(va, a.images, False, eval_k=a.eval_crops), eval_bs, **dl_kw)
    print(f"train {len(tr)}  val {len(va)}")

    model = timm.create_model(MODELS[a.model], pretrained=not a.no_pretrained, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * len(train_dl)
    warm = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)

    os.makedirs("checkpoints", exist_ok=True)
    ckpt = f"checkpoints/{run}.pt"
    best, history, t0 = -1.0, [], time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device.type, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y); n += len(y)
        vm = metrics(*predict(model, val_dl, device, amp))
        score = vm.get("auc", vm["acc"])
        history.append({"epoch": ep + 1, "train_loss": tot / n, **{f"val_{k}": v for k, v in vm.items()}})
        print(f"ep {ep+1:2d}  loss {tot/n:.4f}  val acc {vm['acc']:.3f}  auc {vm.get('auc', float('nan')):.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), ckpt)
    train_min = (time.time() - t0) / 60

    model.load_state_dict(torch.load(ckpt, map_location=device))
    best_val = max(history, key=lambda h: h.get("val_auc", h["val_acc"]))
    test = {}
    for g in test_gens:  # real test images + one generator at a time
        te = rows("test", [g])
        dl = DataLoader(ImageSet(te, a.images, False, eval_k=a.eval_crops), eval_bs, **dl_kw)
        pr, yy = predict(model, dl, device, amp)
        test[g] = metrics(pr, yy)
        # per-image scores, so AUCs can be bootstrapped over scenes later
        test[g]["preds"] = [[r["filename"], r["scene_id"], int(t), round(float(q), 5)]
                            for r, t, q in zip(te, yy, pr)]
        print(f"test [{g}] " + "  ".join(f"{k} {v:.3f}" for k, v in test[g].items() if isinstance(v, float)))
    seen = [g for g in test_gens if g in a.train_gens]
    unseen = [g for g in test_gens if g not in a.train_gens]
    mean = lambda gs, k: float(np.mean([test[g][k] for g in gs if test[g].get(k) is not None])) if gs else None

    os.makedirs("results/runs", exist_ok=True)
    provenance = {
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", "src", "scripts")),
        "manifest_sha256": hashlib.sha256(open(a.manifest, "rb").read()).hexdigest()[:16],
        "manifest_rows": sum(1 for _ in open(a.manifest, encoding="utf-8")) - 1,
    }
    json.dump({"run": run, "args": vars(a), "provenance": provenance, "history": history,
               "best_val": best_val, "test": test, "train_min": train_min}, open(f"results/runs/{run}.json", "w"), indent=2)

    res_path = "results/results.csv"
    cols = ["date", "branch", "commit", "model", "setting", "lr", "batch_size", "optimizer", "epochs",
            "seed", "split", "val_acc", "test_acc", "test_f1", "unseen_gen_acc", "train_time_min", "notes"]
    new = not os.path.exists(res_path)
    with open(res_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        fmt = lambda v: "" if v is None else f"{v:.4f}"
        w.writerow({
            "date": f"{datetime.date.today()}", "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git("rev-parse", "--short", "HEAD"), "model": a.model,
            "setting": f"train={'+'.join(a.train_gens)};test={'+'.join(test_gens)}"
                       + (";no-aug" if a.no_aug else "") + (";scratch" if a.no_pretrained else ""),
            "lr": a.lr, "batch_size": a.batch_size, "optimizer": "AdamW", "epochs": a.epochs, "seed": a.seed,
            "split": "scene-grouped 70/15/15 seed42", "val_acc": fmt(best_val["val_acc"]),
            "test_acc": fmt(mean(seen, "acc")), "test_f1": fmt(mean(seen, "f1")),
            "unseen_gen_acc": fmt(mean(unseen, "acc")), "train_time_min": f"{train_min:.1f}",
            "notes": (a.notes + f" run={run}").strip(),
        })
    print(f"saved results/runs/{run}.json")


if __name__ == "__main__":
    main()
