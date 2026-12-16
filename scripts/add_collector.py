"""Add another collector's images (e.g. Ayça's folder) to data/pairs.csv without leakage.

Expected layout (names as Ayça used them):
  <Proje>/<folder>/Real/real_<tag>_0001.jpg|jpeg|heic|png
  <Proje>/<folder>/Gemini/gemini_<tag>_001.jpg  (and ChatGPT/chatgpt_*, SDXL/sdxl_*)
Each real photo has one AI counterpart; the number links them.

What it does
 1. builds one scene per real photo: scene_id = <prefix><NNN> (e.g. a001), collector=<tag>
 2. drops reals that are too small (short side < --min-short) or look like screenshots
    (PNG without camera EXIF); tags the rest real_source = instagram / camera / other
 3. near-duplicate grouping (the leakage guard): embeds every real photo (new AND existing)
    with an ImageNet DeiT-Tiny, links pairs with cosine >= --thr, and puts linked scenes in
    one group. A new scene linked to an existing one inherits that scene's split.
    Exact duplicates (same pixels) are always linked.
 4. assigns splits only to NEW groups (70/15/15, --seed); existing scenes never move
 5. appends the rows to pairs.csv and writes a review sheet of the most similar pairs
    (data/<tag>_near_dups.jpg) — look at it and lower/raise --thr if needed.

Run from the repo root (GPU recommended for step 3, CPU works too, ~2-3 min):
  python scripts/add_collector.py --root "<PROJE_KLASORU>" --folder ayca --tag ayca --prefix a
  python scripts/add_collector.py ... --dry-run      # report only, pairs.csv untouched
"""
import argparse, collections, csv, glob, hashlib, os, random, re

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

GEN_DIRS = {"gemini": "Gemini", "chatgpt": "ChatGPT", "sdxl": "SDXL"}
COLS = ["scene_id", "group", "split", "collector", "category", "real", "real_source",
        "gemini", "chatgpt", "sdxl", "prompt"]


def num_of(path):
    m = re.search(r"_(\d+)\.\w+$", path)
    return int(m.group(1)) if m else None


def load_rgb(path, size=None):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if size:
        im = im.resize((size, size), Image.BICUBIC)
    return im


def real_source(path):
    im = Image.open(path)
    ex = im.getexif()
    soft = str(ex.get(0x0131, "")).lower()
    make = str(ex.get(0x010F, "")).strip()
    if "instagram" in soft:
        return "instagram"
    if im.format == "PNG" and not make:
        return "screenshot"
    return "camera" if make else "other"


def orb_features(path, orb):
    import cv2
    g = cv2.cvtColor(np.asarray(load_rgb(path)), cv2.COLOR_RGB2GRAY)
    k = 640 / max(g.shape)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return orb.detectAndCompute(g, None)


def ransac_inliers(fa, fb):
    """Number of geometrically consistent ORB matches (same object/place seen in both)."""
    import cv2
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return 0
    pa = np.float32([ka[x.queryIdx].pt for x in good]); pb = np.float32([kb[x.trainIdx].pt for x in good])
    _, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


def embed(paths, device):
    import timm, torch
    model = timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=True, num_classes=0).to(device).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = np.stack([(np.asarray(load_rgb(p, 224), np.float32) / 255 - mean) / std for p in paths[i:i + 32]])
            f = model(torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device)).float().cpu().numpy()
            feats.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prefix", required=True, help="scene id prefix, e.g. a -> a001")
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--prompts", default="", help="optional text/CSV file with lines 'NNN: prompt'")
    ap.add_argument("--min-short", type=int, default=512)
    ap.add_argument("--keep-screenshots", action="store_true")
    ap.add_argument("--thr", type=float, default=0.90, help="cosine >= thr: linked outright")
    ap.add_argument("--cand", type=float, default=0.65,
                    help="cand <= cosine < thr: verified with ORB keypoints + RANSAC (same place?)")
    ap.add_argument("--min-inliers", type=int, default=25)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    base = os.path.join(a.root, a.folder)
    reals = {num_of(p): p for p in glob.glob(os.path.join(base, "Real", "*")) if num_of(p) is not None}
    ai = {g: {num_of(p): p for p in glob.glob(os.path.join(base, d, "*")) if num_of(p) is not None}
          for g, d in GEN_DIRS.items()}
    prompts = {}
    if a.prompts:
        for line in open(a.prompts, encoding="utf-8"):
            m = re.match(r"\s*(\d+)\s*[:,;\t]\s*(.+)", line)
            if m:
                prompts[int(m.group(1))] = m.group(2).strip().strip('"')

    existing = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    assert all(r.get("split") for r in existing), "existing rows need a frozen 'split' column"

    rel = lambda p: os.path.relpath(p, a.root).replace("\\", "/")
    new, dropped = [], collections.Counter()
    for n in sorted(reals):
        p = reals[n]
        gens = {g: rel(ai[g][n]) for g in ai if n in ai[g]}
        if not gens:
            dropped["no_ai_pair"] += 1; continue
        w, h = load_rgb(p).size
        src = real_source(p)
        if min(w, h) < a.min_short:
            dropped["too_small"] += 1; continue
        if src == "screenshot" and not a.keep_screenshots:
            dropped["screenshot"] += 1; continue
        sid = f"{a.prefix}{n:03d}"
        new.append(dict(scene_id=sid, group=sid, split="", collector=a.tag, category="", real=rel(p),
                        real_source=src, prompt=prompts.get(n, ""),
                        **{g: gens.get(g, "") for g in GEN_DIRS}))
    print(f"{len(new)} new scenes kept; dropped: {dict(dropped)}")
    print("real_source:", dict(collections.Counter(r["real_source"] for r in new)))
    print("generators :", {g: sum(bool(r[g]) for r in new) for g in GEN_DIRS})

    # ---- near-duplicate grouping over ALL real photos (existing + new) ----
    allrows = existing + new
    paths = [os.path.join(a.root, r["real"]) for r in allrows]
    import torch
    feats = embed(paths, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    sha = [hashlib.sha256(np.asarray(load_rgb(p, 64)).tobytes()).hexdigest() for p in paths]
    parent = list(range(len(allrows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    sims = feats @ feats.T
    np.fill_diagonal(sims, -1)
    n_old = len(existing)
    import cv2
    orb = cv2.ORB_create(1500)
    orb_cache = {}
    def feats_of(k):
        if k not in orb_cache:
            orb_cache[k] = orb_features(paths[k], orb)
        return orb_cache[k]
    links, inl = [], {}
    n_checked = 0
    for i in range(len(allrows)):
        for j in range(max(i + 1, n_old), len(allrows)):  # only pairs involving a NEW photo
            s_ij = sims[i, j]
            linked = s_ij >= a.thr or sha[i] == sha[j]
            if not linked and s_ij >= a.cand:
                n_checked += 1
                inl[(i, j)] = ransac_inliers(feats_of(i), feats_of(j))
                linked = inl[(i, j)] >= a.min_inliers
            if linked:
                links.append((float(s_ij), i, j))
                parent[find(i)] = find(j)
    print(f"ORB-verified {n_checked} candidate pairs (cosine {a.cand}-{a.thr})")
    # group label + inherited split
    comp = collections.defaultdict(list)
    for i in range(len(allrows)):
        comp[find(i)].append(i)
    rng = random.Random(a.seed)
    new_groups = []
    for members in comp.values():
        old_splits = {allrows[i]["split"] for i in members if i < n_old}
        gname = allrows[min(members)]["group"]
        for i in members:
            if i >= n_old:
                allrows[i]["group"] = gname
        if old_splits:
            s = sorted(old_splits)[0] if len(old_splits) == 1 else "train"
            if len(old_splits) > 1:
                print(f"WARNING: group {gname} links existing scenes in {old_splits}; new members -> train")
            for i in members:
                if i >= n_old:
                    allrows[i]["split"] = s
        elif any(i >= n_old for i in members):
            new_groups.append([i for i in members if i >= n_old])
    rng.shuffle(new_groups)
    n_te, n_va = round(len(new_groups) * 0.15), round(len(new_groups) * 0.15)
    for k, g in enumerate(new_groups):
        s = "test" if k < n_te else "val" if k < n_te + n_va else "train"
        for i in g:
            allrows[i]["split"] = s
    print(f"near-dup links: {len(links)}; new groups: {len(new_groups)}")
    print("new split:", dict(collections.Counter(allrows[i]["split"] for i in range(n_old, len(allrows)))))

    # review sheet: most similar pairs that involve a new photo (linked or just below threshold)
    linked_set = {(i, j) for _, i, j in links}
    top = sorted(((sims[i, j], i, j) for i in range(len(allrows)) for j in range(max(i + 1, n_old), len(allrows))
                  if (i, j) not in linked_set), reverse=True)[:max(0, 40 - len(links))]
    cand = sorted(((s, i, j) for s, i, j in links), reverse=True)[:40] + top
    tiles = []
    for s, i, j in cand:
        row = [np.asarray(load_rgb(paths[k], 160)) for k in (i, j)]
        t = np.hstack(row); t[:14, :] = 255 if (i, j) in linked_set else 200
        tiles.append(t)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        out = f"data/{a.tag}_near_dups.jpg"
        Image.fromarray(sheet).save(out, quality=85)
        with open(f"data/{a.tag}_near_dups.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["cosine", "orb_inliers", "linked", "a", "b"])
            for s, i, j in cand:
                w.writerow([round(float(s), 3), inl.get((i, j), ""), int((i, j) in linked_set),
                            allrows[i]["scene_id"], allrows[j]["scene_id"]])
        print(f"review: {out} (white bar = linked, grey = below threshold) + data/{a.tag}_near_dups.csv")

    if a.dry_run:
        print("dry run: pairs.csv not changed"); return
    for r in allrows:
        r.setdefault("collector", "team")
    with open(a.pairs, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader(); w.writerows(allrows)
    print(f"wrote {a.pairs}: {len(allrows)} scenes")


if __name__ == "__main__":
    main()
