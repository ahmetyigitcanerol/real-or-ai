"""Ablation helper: keep only the team's scenes (scene_id starting with 's') from a
manifest. Splits are untouched (they are frozen in pairs.csv), so the team test set
is exactly the same images as in the full grid."""
import argparse, csv
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/manifest_s512.csv")
ap.add_argument("--out", default="data/manifest_s512_team.csv")
a = ap.parse_args()
with open(a.src, newline="", encoding="utf-8") as f:
    r = csv.DictReader(f); rows = list(r); cols = r.fieldnames
key = "scene_id" if "scene_id" in cols else "group"
keep = [x for x in rows if x[key].startswith("s")]
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(keep)
from collections import Counter
print(f"{len(keep)}/{len(rows)} rows kept ->", a.out)
print(Counter((x.get("split"), x.get("generator")) for x in keep))
