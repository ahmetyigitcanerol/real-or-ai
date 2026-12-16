"""Intervention test: does the downscale factor k (= 512 / original short side) of the REAL
test photos change what the trained models say about them?

AI images are downscaled less than real photos (k: Gemini-team 0.68, SDXL 0.57, ChatGPT 0.47;
reals mostly 0.17-0.55), so they are sharper per pixel. Here only the real TEST photos are
re-processed from their originals; AI test images stay exactly as in data/processed_s512.

Conditions per real test photo, for a target factor t (one per generator):
  A  baseline : full frame, k0 = 512/S  -> short side 512   (= the normal s512 image)
  B  crop ctrl: centre crop with short side S_c = 512/t, resized with k0 -> short side 512*S_c/S
                (same field of view as C, same sharpness as A; isolates the crop itself)
  C  intervene: the same centre crop, resized with t -> short side 512
                (same field of view as B, sharpness/k matched to the AI images)
Every condition then gets the same single JPEG q90 round and is saved as PNG, exactly like
scripts/preprocess.py. The crop keeps the photo's aspect ratio.
C vs B = effect of k (sharpness, and unavoidably object size in pixels); B vs A = effect of crop.

A photo is eligible for target t only if k0 <= t (it must be downscaled MORE than the AI images
now; we cannot make a photo sharper than its original) and the control B is still >= 224 px
(k0/t >= 0.4375). Ayca's Gemini (k = 0.29) cannot be matched this way: almost all reals are
already at or above that factor.

  python scripts/intervention_scale.py build --root "<PROJE_KLASORU>"
  python scripts/intervention_scale.py eval  --notes "s512 grid-v3"
  python scripts/intervention_scale.py bootstrap --notes "s512 grid-v3"   # 95% CI of dAUC(C-B)
Writes data/intervention/... images, data/intervention/index.csv and
results/audit/intervention_<notes>.csv
"""
import argparse, collections, csv, glob, json, os, sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    print("WARNING: pillow-heif missing, HEIC originals will fail")

TARGETS = {"gemini_team": 0.677, "sdxl": 0.571, "chatgpt": 0.471}
MATCH = {"gemini": "gemini_team", "sdxl": "sdxl", "chatgpt": "chatgpt"}  # test generator -> target
OUTDIR = "data/intervention"
QUALITY = 90


def finish(a, dst):
    ok, buf = cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    a = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(a).save(dst, compress_level=6)
    return a.shape[:2]


def resize(a, k):
    h, w = a.shape[:2]
    return cv2.resize(a, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else a


def cmd_build(a):
    pairs = {p["scene_id"]: p for p in csv.DictReader(open(a.pairs, encoding="utf-8"))}
    man = [m for m in csv.DictReader(open(a.manifest, encoding="utf-8"))
           if m["split"] == "test" and m["label"] == "real"]
    index, same, diff = [], 0, []
    for i, m in enumerate(man):
        sid = m["scene_id"]
        arr = np.asarray(ImageOps.exif_transpose(Image.open(os.path.join(a.root, pairs[sid]["real"]))).convert("RGB"))
        H, W = arr.shape[:2]; S = min(H, W); k0 = 512 / S
        # A: must reproduce the existing s512 image exactly (pipeline check)
        dstA = os.path.join(OUTDIR, "A", "real", f"{sid}_real.png")
        finish(resize(arr, k0), dstA)
        old = os.path.join(a.images, m["filename"])
        if os.path.exists(old):
            x, y = np.asarray(Image.open(dstA), np.int16), np.asarray(Image.open(old).convert("RGB"), np.int16)
            if x.shape == y.shape:
                d = np.abs(x - y); same += int(d.max() == 0); diff.append(float(d.mean()))
            else:
                diff.append(float("nan")); print(f"  size mismatch {sid}: {x.shape} vs {y.shape}")
        base = dict(scene_id=sid, collector=m["collector"], source=m["source"], orig_w=W, orig_h=H,
                    k0=round(k0, 4))
        for name, t in TARGETS.items():
            row = dict(base, target=name, t=t)
            Sc = min(S, round(512 / t))
            c = Sc / S
            if k0 > t + 1e-6:
                index.append(dict(row, eligible=0, reason="already sharper than target")); continue
            if 512 * c < 224:
                index.append(dict(row, eligible=0, reason="control B < 224 px")); continue
            ch, cw = round(H * c), round(W * c)
            y0, x0 = (H - ch) // 2, (W - cw) // 2
            crop = arr[y0:y0 + ch, x0:x0 + cw]
            hb, wb = finish(resize(crop, k0), os.path.join(OUTDIR, f"B_{name}", "real", f"{sid}_real.png"))
            hc, wc = finish(resize(crop, 512 / Sc), os.path.join(OUTDIR, f"C_{name}", "real", f"{sid}_real.png"))
            index.append(dict(row, eligible=1, reason="", crop_frac=round(c, 3),
                              B_short=min(hb, wb), C_short=min(hc, wc)))
        if i % 20 == 0:
            print(f"  {i}/{len(man)}")
    cols = ["scene_id", "collector", "source", "orig_w", "orig_h", "k0", "target", "t", "eligible",
            "reason", "crop_frac", "B_short", "C_short"]
    with open(os.path.join(OUTDIR, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval=""); w.writeheader(); w.writerows(index)
    print(f"\npipeline check: condition A identical to processed_s512 for {same}/{len(diff)} photos "
          f"(mean abs diff {np.nanmean(diff) if diff else float('nan'):.4f})")
    print("eligible real test photos per target (collector / source, median k0):")
    for name in TARGETS:
        r = [x for x in index if x["target"] == name]
        e = [x for x in r if x["eligible"]]
        print(f"  {name:<12} t={TARGETS[name]}: {len(e)}/{len(r)}  "
              f"{dict(collections.Counter(x['collector'] + '/' + x['source'] for x in e))}  "
              f"k0 median {np.median([x['k0'] for x in e]) if e else float('nan'):.3f}  "
              f"excluded: {dict(collections.Counter(x['reason'] for x in r if not x['eligible']))}")


def cmd_eval(a):
    import timm, torch
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from src.data import ImageSet
    from src.train import MODELS, predict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = device.type == "cuda"
    index = [r for r in csv.DictReader(open(os.path.join(OUTDIR, "index.csv"))) if r["eligible"] == "1"]
    elig = collections.defaultdict(list)
    for r in index:
        elig[r["target"]].append(r["scene_id"])
    all_sids = sorted({s for v in elig.values() for s in v})
    man = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    runs = [json.load(open(f)) for f in sorted(glob.glob("results/runs/*.json"))]
    runs = [r for r in runs if r["args"].get("notes") == a.notes]

    def scores(model, files, root):
        rows = [{"filename": f, "label": "real"} for f in files]
        dl = DataLoader(ImageSet(rows, root, False, eval_k=5), 8, num_workers=0)
        return predict(model, dl, device, amp)[0]

    out = collections.defaultdict(list)
    dump = {}
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    for r in runs:
        args = r["args"]; ck = os.path.join("checkpoints", r["run"] + ".pt")
        if not os.path.exists(ck):
            print("missing", ck); continue
        model = timm.create_model(MODELS[args["model"]], pretrained=False, num_classes=1)
        model.load_state_dict(torch.load(ck, map_location=device)); model.to(device)
        cache = {"A": dict(zip(all_sids, scores(model, [f"real/{s}_real.png" for s in all_sids],
                                                os.path.join(OUTDIR, "A"))))}
        for tname, sids in elig.items():
            for cond in (f"B_{tname}", f"C_{tname}"):
                cache[cond] = dict(zip(sids, scores(model, [f"real/{s}_real.png" for s in sids],
                                                    os.path.join(OUTDIR, cond))))
        dump[r["run"]] = {"model": args["model"], "train": "+".join(args["train_gens"]), "seed": args["seed"],
                          "real": {c: {k: float(v) for k, v in d.items()} for c, d in cache.items()}, "ai": {}}
        for gen in r["test"]:
            ai = [m["filename"] for m in man if m["split"] == "test" and m["generator"] == gen]
            p_ai = scores(model, ai, a.images)
            dump[r["run"]]["ai"][gen] = dict(zip(ai, map(float, p_ai)))
            for tname, sids in elig.items():
                pa = np.array([cache["A"][s] for s in sids])
                pb = np.array([cache[f"B_{tname}"][s] for s in sids])
                pc = np.array([cache[f"C_{tname}"][s] for s in sids])
                y = np.r_[np.zeros(len(sids)), np.ones(len(p_ai))]
                key = (args["model"], "+".join(args["train_gens"]), gen, tname)
                out[key].append(dict(
                    n_real=len(sids),
                    auc_A=roc_auc_score(y, np.r_[pa, p_ai]), auc_B=roc_auc_score(y, np.r_[pb, p_ai]),
                    auc_C=roc_auc_score(y, np.r_[pc, p_ai]),
                    real_rec_A=(pa < .5).mean(), real_rec_B=(pb < .5).mean(), real_rec_C=(pc < .5).mean(),
                    dlogit_BA=float(np.mean(logit(pb) - logit(pa))),
                    dlogit_CB=float(np.mean(logit(pc) - logit(pb))),
                    frac_C_gt_B=float(np.mean(pc > pb))))
        print("done", r["run"])
    rows = []
    for k, v in sorted(out.items()):
        m = {f: float(np.mean([x[f] for x in v])) for f in v[0]}
        sd = {f: float(np.std([x[f] for x in v], ddof=1)) if len(v) > 1 else float("nan") for f in v[0]}
        rows.append(dict(model=k[0], train=k[1], test=k[2], target=k[3], matched=int(MATCH.get(k[2]) == k[3]),
                         n_runs=len(v), **{f: round(m[f], 4) for f in m}, auc_C_minus_B_sd=round(
                             float(np.std([x["auc_C"] - x["auc_B"] for x in v], ddof=1)) if len(v) > 1 else float("nan"), 4)))
    os.makedirs("results/audit", exist_ok=True)
    json.dump(dump, open(f"results/audit/intervention_scores_{a.notes.replace(' ', '-')}.json", "w"))
    path = f"results/audit/intervention_{a.notes.replace(' ', '-')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{'model':<10}{'train':<16}{'test':<9}{'target':<12}{'n':>4}{'AUC A':>8}{'B':>7}{'C':>7}"
          f"{'C-B':>7}{'realrec A':>10}{'B':>6}{'C':>6}{'dlogit B-A':>11}{'C-B':>7}{'P(C>B)':>8}")
    for x in rows:
        mark = "*" if x["matched"] else " "
        print(f"{x['model']:<10}{x['train']:<16}{x['test']:<9}{x['target'] + mark:<12}{x['n_real']:>4.0f}"
              f"{x['auc_A']:>8.3f}{x['auc_B']:>7.3f}{x['auc_C']:>7.3f}{x['auc_C'] - x['auc_B']:>+7.3f}"
              f"{x['real_rec_A']:>10.3f}{x['real_rec_B']:>6.3f}{x['real_rec_C']:>6.3f}"
              f"{x['dlogit_BA']:>+11.3f}{x['dlogit_CB']:>+7.3f}{x['frac_C_gt_B']:>8.2f}")
    print(f"\n* = target matches the test generator's own k. saved {path}")


def cmd_bootstrap(a):
    """Matched rows only. Scores are averaged over the seeds per image, then AUC(C)-AUC(B) is
    bootstrapped with the SAME resampled images for B and C (reals and AI images resampled
    separately, with replacement). Also reports the per-seed sign of AUC(C)-AUC(B)."""
    from sklearn.metrics import roc_auc_score
    dump = json.load(open(f"results/audit/intervention_scores_{a.notes.replace(' ', '-')}.json"))
    elig = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(OUTDIR, "index.csv"))):
        if r["eligible"] == "1":
            elig[r["target"]].append(r["scene_id"])
    groups = collections.defaultdict(list)
    for run, d in dump.items():
        groups[(d["model"], d["train"])].append(d)
    rng = np.random.default_rng(a.boot_seed)
    print(f"{'model':<10}{'train':<16}{'test':<9}{'target':<12}{'dAUC C-B':>9}{'95% CI':>18}"
          f"{'seeds C-B':>24}{'same sign':>10}")
    rows = []
    for (model, train), runs in sorted(groups.items()):
        for gen in runs[0]["ai"]:
            t = MATCH[gen]; sids = elig[t]
            ai_files = sorted(runs[0]["ai"][gen])
            B = np.mean([[d["real"][f"B_{t}"][s] for s in sids] for d in runs], 0)
            C = np.mean([[d["real"][f"C_{t}"][s] for s in sids] for d in runs], 0)
            AI = np.mean([[d["ai"][gen][f] for f in ai_files] for d in runs], 0)
            y = np.r_[np.zeros(len(sids)), np.ones(len(AI))]
            point = roc_auc_score(y, np.r_[C, AI]) - roc_auc_score(y, np.r_[B, AI])
            per_seed = []
            for d in sorted(runs, key=lambda d: d["seed"]):
                b = [d["real"][f"B_{t}"][s] for s in sids]; c = [d["real"][f"C_{t}"][s] for s in sids]
                q = [d["ai"][gen][f] for f in ai_files]
                per_seed.append(roc_auc_score(y, np.r_[c, q]) - roc_auc_score(y, np.r_[b, q]))
            boots = []
            for _ in range(a.n_boot):
                ir = rng.integers(0, len(sids), len(sids)); ia = rng.integers(0, len(AI), len(AI))
                boots.append(roc_auc_score(y, np.r_[C[ir], AI[ia]]) - roc_auc_score(y, np.r_[B[ir], AI[ia]]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            same = len({np.sign(x) for x in per_seed}) == 1
            rows.append(dict(model=model, train=train, test=gen, target=t, n_real=len(sids), n_ai=len(AI),
                             dauc=round(point, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             seeds=" ".join(f"{x:+.3f}" for x in per_seed), same_sign=int(same)))
            print(f"{model:<10}{train:<16}{gen:<9}{t:<12}{point:>+9.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>18}"
                  f"{' '.join(f'{x:+.3f}' for x in per_seed):>24}{'yes' if same else 'no':>10}")
    path = f"results/audit/intervention_bootstrap_{a.notes.replace(' ', '-')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{a.n_boot} bootstrap resamples (images, B and C paired). saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval", "bootstrap"])
    ap.add_argument("--root", help="project folder with the original photos (build)")
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--manifest", default="data/manifest_s512.csv")
    ap.add_argument("--images", default="data/processed_s512")
    ap.add_argument("--notes", default="s512 grid-v3")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    a = ap.parse_args()
    {"build": cmd_build, "eval": cmd_eval, "bootstrap": cmd_bootstrap}[a.cmd](a)


if __name__ == "__main__":
    main()
