"""Item 11: scene-grouped k-fold manifests, to see how much the results move with the split
(the main grid keeps one fixed split and only varies the seed).

By default only the frozen TRAIN+VAL scenes are used; the frozen test scenes are dropped
from every fold file, so the held-out test set stays untouched (--include-test to use all).
Groups (same-place scenes share a group, from data/pairs.csv) are shuffled into k folds.
Fold i: test = fold i, val = fold i+1 (inner validation, used ONLY for checkpoint selection
in src/train.py), train = the remaining k-2 folds. The evaluated fold never takes part in
training or epoch selection of its own run. pairs.csv is not changed.

  python scripts/make_folds.py              # -> data/folds/manifest_s512_fold{0..4}.csv
"""
import argparse, collections, csv, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/manifest_s512.csv")
ap.add_argument("--pairs", default="data/pairs.csv")
ap.add_argument("--links", default="data/same_place_pairs.csv",
                help="extra same-place scene pairs (a,b) that must share a fold; the frozen split "
                     "in pairs.csv is not changed by this")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="data/folds")
ap.add_argument("--include-test", action="store_true",
                help="also use the frozen test scenes (then the frozen test set is no longer untouched)")
a = ap.parse_args()

group = {p["scene_id"]: p["group"] for p in csv.DictReader(open(a.pairs, encoding="utf-8"))}
if a.links and os.path.exists(a.links):  # merge groups of linked scenes (union-find)
    parent = {g: g for g in group.values()}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]; g = parent[g]
        return g
    n_links = 0
    for l in csv.DictReader(open(a.links, encoding="utf-8")):
        if l["a"] in group and l["b"] in group:
            parent[find(group[l["a"]])] = find(group[l["b"]]); n_links += 1
    group = {s: find(g) for s, g in group.items()}
    print(f"{n_links} same-place links from {a.links} merged into the fold groups")
rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
cols = list(rows[0])
if not a.include_test:
    rows = [r for r in rows if r["split"] != "test"]
    print(f"frozen test scenes excluded -> {len({r['scene_id'] for r in rows})} scenes in the folds")
groups = sorted({group[r["scene_id"]] for r in rows})
random.Random(a.seed).shuffle(groups)
fold_of = {g: i % a.k for i, g in enumerate(groups)}
os.makedirs(a.out, exist_ok=True)
for i in range(a.k):
    out = []
    for r in rows:
        f = fold_of[group[r["scene_id"]]]
        r = dict(r, split="test" if f == i else "val" if f == (i + 1) % a.k else "train")
        out.append(r)
    path = os.path.join(a.out, f"manifest_s512_fold{i}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
    print(path, dict(collections.Counter((r["split"], r["label"]) for r in out)))
