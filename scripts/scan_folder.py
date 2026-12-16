"""Dump basic metadata of every image under a folder to CSV (no pixels leave the machine).
  python scripts/scan_folder.py "<PROJE_KLASORU>/ayca" data/scan_ayca.csv
Columns: folder, file, format, width, height, short_side, mode, make, model, software, has_gps, has_icc, jpeg_q, bytes
"""
import csv, os, sys
import numpy as np
from PIL import Image, ImageOps
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError:
    print("note: pip install pillow-heif to read .heic files")

root, out = sys.argv[1], sys.argv[2]
rows = []
for dp, _, files in os.walk(root):
    for f in sorted(files):
        p = os.path.join(dp, f)
        try:
            im = Image.open(p); ex = im.getexif()
            w, h = ImageOps.exif_transpose(im).size
            q = getattr(im, "quantization", None)
            rows.append(dict(folder=os.path.relpath(dp, root), file=f, format=im.format, width=w, height=h,
                             short_side=min(w, h), mode=im.mode, make=str(ex.get(0x010F, "")).strip(),
                             model=str(ex.get(0x0110, "")).strip(), software=str(ex.get(0x0131, "")).strip(),
                             has_gps=int(0x8825 in ex), has_icc=int("icc_profile" in im.info),
                             jpeg_q=round(float(np.mean(q[0])), 1) if q else "", bytes=os.path.getsize(p)))
        except Exception as e:
            rows.append(dict(folder=os.path.relpath(dp, root), file=f, format=f"ERROR {e}"))
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["folder", "file", "format", "width", "height", "short_side", "mode", "make",
                                       "model", "software", "has_gps", "has_icc", "jpeg_q", "bytes"])
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} files -> {out}")
