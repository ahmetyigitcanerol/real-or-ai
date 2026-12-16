"""Item 8: drop given scenes from a manifest (e.g. suspicious or weakly matching pairs) to
retrain without them. The whole scene (real + its AI images) is dropped.

  python scripts/filter_manifest.py --drop a001,a109,a160,a172,a295,a487 --out data/manifest_s512_nosus.csv
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/manifest_s512.csv")
ap.add_argument("--drop", required=True, help="comma separated scene ids")
ap.add_argument("--out", required=True)
a = ap.parse_args()
drop = {s.strip() for s in a.drop.split(",") if s.strip()}
rows = list(csv.DictReader(open(a.src, encoding="utf-8")))
keep = [r for r in rows if r["scene_id"] not in drop]
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(keep)
print(f"{len(rows) - len(keep)} rows dropped ({len(drop)} scenes) -> {a.out}: {len(keep)} rows")
