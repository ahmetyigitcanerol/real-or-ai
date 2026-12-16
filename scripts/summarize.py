"""Aggregate results/runs/*.json into a mean +- std table (AUC, AI recall, real
recall per test generator), grouped by model, training generators and the
settings that change results (epochs, lr, manifest, aug, pretrained).

  python scripts/summarize.py --notes "s512 grid-v3" --by-collector --matched
Writes results/summary_<notes>.csv (or --out) and prints a markdown table.

--notes     EXACT match on the run's --notes (default: all runs)
--matched   extra rows "<gen>~matched": test reals restricted to the scenes that
            have an image from that generator (paired evaluation)
std is the sample std (ddof=1) over seeds.
"""
import argparse, collections, csv, glob, json, os, re

import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--notes", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--by-collector", action="store_true",
                help="also split each test set by collector (scene ids 'a...' = ayca, 's...' = team)")
ap.add_argument("--matched", action="store_true")
a = ap.parse_args()
out = a.out or "results/summary_%s.csv" % (re.sub(r"[^A-Za-z0-9]+", "-", a.notes).strip("-") if a.notes else "all")


def metrics(pr):
    y = np.array([x[2] for x in pr]); q = np.array([x[3] for x in pr])
    if len(set(y)) < 2:
        return None
    return roc_auc_score(y, q), (q[y == 1] > .5).mean(), (q[y == 0] <= .5).mean()


groups = collections.defaultdict(list)
for f in sorted(glob.glob("results/runs/*.json")):
    r = json.load(open(f))
    args = r["args"]
    if (a.notes is not None and args.get("notes", "") != a.notes) or args.get("limit"):
        continue
    man = re.sub(r"_fold\d+", "_foldK", os.path.basename(args["manifest"].replace(chr(92), "/")))
    cfg = (f"ep{args['epochs']} lr{args['lr']} {man}"
           + (" no-aug" if args.get("no_aug") else "") + (" scratch" if args.get("no_pretrained") else ""))
    tr = "+".join(args["train_gens"])
    for g, m in r["test"].items():
        kind = "seen" if g in args["train_gens"] else "UNSEEN"
        groups[(args["model"], tr, g, kind, cfg)].append((m.get("auc", np.nan), m.get("ai_acc", np.nan),
                                                          m.get("real_acc", np.nan)))
        pr = m.get("preds") or []
        variants = []
        if a.matched and pr:
            ai_scenes = {x[1] for x in pr if x[2] == 1}
            variants.append((f"{g}~matched", [x for x in pr if x[1] in ai_scenes]))
        if a.by_collector and pr:
            for col, pre in (("team", "s"), ("ayca", "a")):
                variants.append((f"{g}@{col}", [x for x in pr if x[1].startswith(pre)]))
        for name, sub in variants:
            v = metrics(sub)
            if v:
                groups[(args["model"], tr, name, kind, cfg)].append(v)

rows = []
for (model, train, test, kind, cfg), v in sorted(groups.items()):
    v = np.array(v, float)
    mu = v.mean(0); sd = v.std(0, ddof=1) if len(v) > 1 else np.full(3, np.nan)
    rows.append(dict(model=model, train=train, test=test, kind=kind, config=cfg, n_runs=len(v),
                     auc=f"{mu[0]:.3f} ± {sd[0]:.3f}", ai_recall=f"{mu[1]:.3f} ± {sd[1]:.3f}",
                     real_recall=f"{mu[2]:.3f} ± {sd[2]:.3f}"))
if len({r["config"] for r in rows}) > 1:
    print("WARNING: more than one config in this table -> check the 'config' column\n")
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"]); w.writeheader(); w.writerows(rows)
print("| model | train | test | | config | runs | AUC | AI recall | real recall |\n|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['model']} | {r['train']} | {r['test']} | {r['kind']} | {r['config']} | {r['n_runs']} | "
          f"{r['auc']} | {r['ai_recall']} | {r['real_recall']} |")
print(f"\nsaved {out}")
