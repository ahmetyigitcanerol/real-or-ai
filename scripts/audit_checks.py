"""Second leakage / shortcut audit (Dec 15). Three sub-commands, run from the repo root:

  python scripts/audit_checks.py pixels      # items 3,4,5,9: low-level features of the s512 images
  python scripts/audit_checks.py neardup     # item 6: same-place scan over ALL real photos
  python scripts/audit_checks.py threshold   # item 10: threshold chosen on validation (needs checkpoints)

Everything is written to results/audit/. Nothing here changes data or splits.

pixels
  Per processed image: downscale ratio (metadata), sharpness (log Laplacian var), high-frequency
  FFT energy, noise residual, 8x8 JPEG blockiness on the q90 grid and on the other 7 offsets
  (a misaligned earlier JPEG grid = double compression trace), JPEG "ghost" (error after one more
  q90 round), clipped pixels, brightness/contrast/saturation.
  For real vs each generator: single-feature AUC, scene-grouped 5-fold logistic regression with
  feature groups (scale / sharpness / jpeg / tone), permutation importance, the same split by
  collector, a HEIF-vs-JPEG control inside the reals (HEIF originals never were JPEG, so if
  double compression mattered they would look different), and the Spearman correlation
  between the trained models' test scores (grid-v3 run JSONs) and the features within each class.
"""
import argparse, collections, csv, glob, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "results/audit"
GROUPS = {"scale": ["ratio"],
          "sharpness": ["sharpness", "hf_energy", "noise_std"],
          "jpeg": ["block_q90", "block_other_max", "jpeg_ghost"],
          "tone": ["brightness", "contrast", "saturation", "clipped"]}
FEATS = [f for g in GROUPS.values() for f in g]


def blockiness(g, offset):
    dx = np.abs(np.diff(g, axis=1)); dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, offset::8].mean() / (dx.mean() + 1e-6)
    by = dy[offset::8, :].mean() / (dy.mean() + 1e-6)
    return (bx + by) / 2


def features(path, row):
    bgr = cv2.imread(path)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    s = min(h, w); c = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    F = np.abs(np.fft.fftshift(np.fft.fft2(c - c.mean())))
    yy, xx = np.ogrid[:s, :s]; r = np.hypot(yy - s / 2, xx - s / 2)
    blocks = [blockiness(g, o) for o in range(8)]  # offset 7 = boundary between px 7 and 8 = q90 grid
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    re = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return dict(
        ratio=min(1.0, 512 / min(int(row["orig_w"]), int(row["orig_h"]))),
        sharpness=float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var())),
        hf_energy=float(F[r > s / 4].sum() / F.sum()),
        noise_std=float((g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)).std()),
        block_q90=float(blocks[7]),
        block_other_max=float(max(blocks[:7])),
        jpeg_ghost=float(np.abs(re - bgr.astype(np.float32)).mean()),
        brightness=float(g.mean()), contrast=float(g.std()), saturation=float(hsv[..., 1].mean()),
        clipped=float(((bgr >= 254).any(2) | (bgr <= 1).all(2)).mean()))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def cv_auc(X, y, groups, seed=0, perm=False, names=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y)); drops = collections.defaultdict(list)
    rng = np.random.default_rng(seed)
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        if perm:
            base = auc(y[te], p[te])
            for j, n in enumerate(names):
                Xp = X[te].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                drops[n].append(base - auc(y[te], clf.predict_proba(Xp)[:, 1]))
    return auc(y, p), {k: float(np.mean(v)) for k, v in drops.items()}


def cmd_pixels(a):
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    cache = os.path.join(OUT, "features_s512.csv")
    if os.path.exists(cache) and not a.recompute:
        F = {r["filename"]: {k: float(r[k]) for k in FEATS} for r in csv.DictReader(open(cache))}
    else:
        F = {}
        for i, r in enumerate(rows):
            F[r["filename"]] = features(os.path.join(a.images, r["filename"]), r)
            if i % 200 == 0:
                print(f"  features {i}/{len(rows)}")
        with open(cache, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["filename"] + FEATS)
            for k, v in F.items():
                w.writerow([k] + [round(v[n], 6) for n in FEATS])
    rows = [r for r in rows if r["filename"] in F]
    res = {}

    # descriptive means per class x collector (x real source for reals)
    def key(r):
        return f"real/{r['collector']}/{r['source']}/{r['orig_format']}" if r["label"] == "real" \
            else f"{r['generator']}/{r['collector']}"
    desc = collections.defaultdict(list)
    for r in rows:
        desc[key(r)].append([F[r["filename"]][n] for n in FEATS])
    res["means"] = {k: dict(n=len(v), **{n: round(float(x), 4) for n, x in zip(FEATS, np.mean(v, 0))})
                    for k, v in sorted(desc.items())}
    print("\nfeature means (class/collector[/source/format])")
    print(f"{'group':<34}{'n':>5}" + "".join(f"{n[:10]:>11}" for n in FEATS))
    for k, v in res["means"].items():
        print(f"{k:<34}{v['n']:>5}" + "".join(f"{v[n]:>11.4f}" for n in FEATS))

    # real vs each generator: single features, grouped CV by feature group, permutation importance
    res["per_generator"] = {}
    for gen in ("gemini", "chatgpt", "sdxl"):
        for col in ("all", "team", "ayca"):
            sub = [r for r in rows if (r["label"] == "real" or r["generator"] == gen)
                   and (col == "all" or r["collector"] == col)]
            y = np.array([r["label"] == "ai" for r in sub], int)
            if len(set(y)) < 2:
                continue
            X = np.array([[F[r["filename"]][n] for n in FEATS] for r in sub])
            grp = [r["scene_id"] for r in sub]
            single = {n: round(max(auc(y, X[:, j]), 1 - auc(y, X[:, j])), 3) for j, n in enumerate(FEATS)}
            full, imp = cv_auc(X, y, grp, perm=(col == "all"), names=FEATS)
            by_group = {g: round(cv_auc(X[:, [FEATS.index(f) for f in fs]], y, grp)[0], 3)
                        for g, fs in GROUPS.items()}
            no_scale = round(cv_auc(X[:, [j for j, n in enumerate(FEATS) if n != "ratio"]], y, grp)[0], 3)
            res["per_generator"][f"{gen}@{col}"] = dict(n=len(sub), all_features=round(full, 3),
                                                        without_ratio=no_scale, by_group=by_group,
                                                        single=single,
                                                        perm_importance={k: round(v, 3) for k, v in imp.items()})
    print("\nreal vs generator: scene-grouped 5-fold logistic regression AUC")
    print(f"{'set':<16}{'n':>6}{'all':>7}{'-ratio':>8}" + "".join(f"{g:>11}" for g in GROUPS))
    for k, v in res["per_generator"].items():
        print(f"{k:<16}{v['n']:>6}{v['all_features']:>7.3f}{v['without_ratio']:>8.3f}"
              + "".join(f"{v['by_group'][g]:>11.3f}" for g in GROUPS))
    for k, v in res["per_generator"].items():
        if k.endswith("@all"):
            print(f"\n{k} single-feature AUC: {v['single']}")
            print(f"{k} permutation importance (AUC drop): "
                  f"{dict(sorted(v['perm_importance'].items(), key=lambda t: -t[1]))}")

    # item 4 control: inside the reals, JPEG-origin vs HEIF-origin (never JPEG before q90)
    reals = [r for r in rows if r["label"] == "real" and r["orig_format"] in ("JPEG", "MPO", "HEIF")]
    y = np.array([r["orig_format"] == "HEIF" for r in reals], int)
    if len(set(y)) == 2:
        res["heif_vs_jpeg_reals"] = {n: round(auc(y, [F[r["filename"]][n] for r in reals]), 3)
                                     for n in ("block_q90", "block_other_max", "jpeg_ghost")}
        print("\nreals, HEIF-origin vs JPEG-origin (AUC, 0.5 = no difference):", res["heif_vs_jpeg_reals"])

    # item 3: do the trained models' scores follow the features within a class?
    runs = [json.load(open(f)) for f in glob.glob("results/runs/*.json")]
    runs = [r for r in runs if r["args"].get("notes") == a.notes]
    if runs:
        from scipy.stats import spearmanr
        acc = collections.defaultdict(list)
        for r in runs:
            for gen, t in r["test"].items():
                for fn, sid, yy, q in t.get("preds", []):
                    acc[(r["args"]["model"], "+".join(r["args"]["train_gens"]), gen, fn, yy)].append(q)
        corr = collections.defaultdict(list)
        for (m, tr, gen, fn, yy), qs in acc.items():
            if fn not in F:
                continue
            corr[(m, tr, gen, yy)].append((np.mean(qs), F[fn]))
        res["score_feature_spearman"] = {}
        print(f"\nSpearman(model score, feature) inside each class, test set, runs '{a.notes}'")
        print(f"{'model/train->test/class':<44}" + "".join(f"{n[:10]:>11}" for n in FEATS))
        for k, v in sorted(corr.items()):
            q = np.array([x[0] for x in v])
            rho = {n: round(float(spearmanr(q, [x[1][n] for x in v]).correlation), 2) for n in FEATS}
            name = f"{k[0]} {k[1]}->{k[2]} {'ai' if k[3] else 'real'}"
            res["score_feature_spearman"][name] = rho
            print(f"{name:<44}" + "".join(f"{rho[n]:>11.2f}" for n in FEATS))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "pixels.json"), "w"), indent=1)
    print(f"\nsaved {OUT}/pixels.json and {cache}")


def cmd_neardup(a):
    import torch
    from PIL import Image
    from scripts.add_collector import embed, orb_features, ransac_inliers
    pairs = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    sid2 = {p["scene_id"]: p for p in pairs}
    paths = [os.path.join(a.images, "real", f"{p['scene_id']}_real.png") for p in pairs]
    feats = embed(paths, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    sims = feats @ feats.T
    orb = cv2.ORB_create(1500); cache = {}
    fo = lambda k: cache.setdefault(k, orb_features(paths[k], orb))
    found = []
    n = len(pairs)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(sims[i, j])
            if s < a.cand:
                continue
            inl = ransac_inliers(fo(i), fo(j)) if s < a.thr else -1
            if s >= a.thr or inl >= a.min_inliers:
                pi, pj = pairs[i], pairs[j]
                kind = "-".join(sorted([pi["collector"], pj["collector"]]))
                found.append(dict(a=pi["scene_id"], b=pj["scene_id"], kind=kind, cosine=round(s, 3),
                                  orb_inliers=inl, split_a=pi["split"], split_b=pj["split"],
                                  same_group=pi["group"] == pj["group"],
                                  crosses_split=pi["split"] != pj["split"]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "neardup_all.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(found[0]) if found else ["a"]); w.writeheader(); w.writerows(found)
    c = collections.Counter((d["kind"], d["crosses_split"]) for d in found)
    print(f"linked pairs: {len(found)} (cos>={a.thr} or {a.min_inliers}+ ORB inliers for cos>={a.cand})")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:<10} crosses split={k[1]}: {v}")
    cross = [d for d in found if d["crosses_split"]]
    for d in cross:
        print(f"  CROSS {d['a']}({d['split_a']}) - {d['b']}({d['split_b']})  cos={d['cosine']} inliers={d['orb_inliers']}")
    tiles = []
    for d in cross[:60]:
        t = np.hstack([np.asarray(Image.open(paths[[p['scene_id'] for p in pairs].index(x)])
                                  .convert("RGB").resize((200, 200))) for x in (d["a"], d["b"])])
        cv2.putText(t, f"{d['a']} {d['split_a']} | {d['b']} {d['split_b']}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        tiles.append(t)
    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])
        Image.fromarray(sheet).save(os.path.join(OUT, "neardup_cross_split.jpg"), quality=85)
        print(f"review sheet: {OUT}/neardup_cross_split.jpg")


def cmd_threshold(a):
    import timm, torch
    from torch.utils.data import DataLoader
    from src.data import ImageSet, load_manifest
    from src.train import MODELS, predict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = device.type == "cuda"
    runs = [json.load(open(f)) for f in sorted(glob.glob("results/runs/*.json"))]
    runs = [r for r in runs if r["args"].get("notes") == a.notes]
    out = collections.defaultdict(list)
    os.makedirs(os.path.join(OUT, "valpreds"), exist_ok=True)
    for r in runs:
        args = r["args"]; ck = os.path.join("checkpoints", r["run"] + ".pt")
        if not os.path.exists(ck):
            print("missing", ck); continue
        model = timm.create_model(MODELS[args["model"]], pretrained=False, num_classes=1)
        model.load_state_dict(torch.load(ck, map_location=device)); model.to(device)
        va = load_manifest(args["manifest"].replace("\\", "/"), "val", args["train_gens"])
        dl = DataLoader(ImageSet(va, args["images"].replace("\\", "/"), False, eval_k=args["eval_crops"]),
                        8, num_workers=0)
        p, y = predict(model, dl, device, amp)
        json.dump([[row["filename"], int(t), round(float(q), 5)] for row, t, q in zip(va, y, p)],
                  open(os.path.join(OUT, "valpreds", r["run"] + ".json"), "w"))
        # threshold that maximizes balanced accuracy on VALIDATION (Youden's J)
        cand = np.unique(p)
        bal = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2 for t in cand]
        t_val = float(cand[int(np.argmax(bal))])
        for gen, t in r["test"].items():
            q = np.array([x[3] for x in t["preds"]]); yy = np.array([x[2] for x in t["preds"]])
            for name, thr in (("0.5", 0.5), ("val", t_val)):
                ai = (q[yy == 1] >= thr).mean(); re = (q[yy == 0] < thr).mean()
                kind = "seen" if gen in args["train_gens"] else "UNSEEN"
                out[(args["model"], "+".join(args["train_gens"]), gen, kind, name)].append(
                    (thr, ai, re, (ai + re) / 2))
        print(f"{r['run']}: val threshold {t_val:.3f}")
    print(f"\n{'model':<10}{'train':<16}{'test':<9}{'':<7}{'thr':>5}{'t':>7}{'AI rec':>8}{'real rec':>9}{'bal acc':>9}")
    rows = []
    for k, v in sorted(out.items()):
        m = np.mean(v, 0)
        rows.append(dict(model=k[0], train=k[1], test=k[2], kind=k[3], threshold=k[4], t=round(m[0], 3),
                         ai_recall=round(m[1], 3), real_recall=round(m[2], 3), balanced_acc=round(m[3], 3)))
        print(f"{k[0]:<10}{k[1]:<16}{k[2]:<9}{k[3]:<7}{k[4]:>5}{m[0]:>7.3f}{m[1]:>8.3f}{m[2]:>9.3f}{m[3]:>9.3f}")
    with open(os.path.join(OUT, f"threshold_{a.notes.replace(' ', '-')}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pixels", "neardup", "threshold"])
    ap.add_argument("--manifest", default="data/manifest_s512.csv")
    ap.add_argument("--images", default="data/processed_s512")
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--notes", default="s512 grid-v3", help="runs used for score correlations / thresholds")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--thr", type=float, default=0.90)
    ap.add_argument("--cand", type=float, default=0.65)
    ap.add_argument("--min-inliers", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"pixels": cmd_pixels, "neardup": cmd_neardup, "threshold": cmd_threshold}[a.cmd](a)


if __name__ == "__main__":
    main()
