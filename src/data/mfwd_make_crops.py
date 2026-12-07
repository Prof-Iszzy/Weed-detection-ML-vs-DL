"""
Build the MFWD "unseen species" test set: one small image (crop) per sampled plant box.

Why crops?  gt.csv has one row per plant bounding box inside big tray photos, so a model trained on
single-plant DeepWeeds images must be shown one plant at a time.

What it does (laptop, no GPU):
  1. keeps only the 28 weed species (drops crop varieties ZEA*/SOR* and the generic label 'Weed'),
  2. keeps boxes whose short side is at least --min-side pixels (tiny boxes make blurry crops),
  3. samples up to --per-species boxes per species with a fixed seed,
  4. reads ONLY the needed images straight out of the tray zips (nothing is fully unzipped),
  5. cuts a square crop around each box and saves it,
  6. writes data/mfwd_crops/manifest.csv (crop_path, label, filename, short_side).

Run:  python -m src.data.mfwd_make_crops
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/mfwd/gt.csv")
    ap.add_argument("--zips", default="data/mfwd/jpegs")
    ap.add_argument("--out", default="data/mfwd_crops")
    ap.add_argument("--per-species", type=int, default=100)
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--pad", type=float, default=0.10, help="extra context around the box (fraction)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def square_box(xmin, ymin, xmax, ymax, pad, w, h):
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    side = max(xmax - xmin, ymax - ymin) * (1 + pad)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def main():
    a = parse_args()
    gt = pd.read_csv(a.gt)
    weed = gt[~gt["label_id"].str.startswith(("SOR", "ZEA")) & (gt["label_id"] != "Weed")].copy()
    weed["short_side"] = np.minimum(weed["xmax"] - weed["xmin"], weed["ymax"] - weed["ymin"])
    weed = weed[weed["short_side"] >= a.min_side]
    print(f"{weed['label_id'].nunique()} weed species, {len(weed)} boxes of at least {a.min_side}px")

    # Some downloaded zips may be damaged. Check every zip the pool uses, drop boxes that live in bad ones.
    weed["folder"] = weed["filename"].str.split("/").str[0]
    weed["tray"] = weed["filename"].str.split("/").str[1]
    bad = []
    for folder, tray in weed[["folder", "tray"]].drop_duplicates().itertuples(index=False):
        zp = Path(a.zips) / folder / f"{tray}.zip"
        try:
            with zipfile.ZipFile(zp) as z:
                z.namelist()
        except (zipfile.BadZipFile, FileNotFoundError, OSError):
            bad.append(zp.as_posix())
    if bad:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "bad_zips.txt").write_text("\n".join(bad))
        print(f"WARNING: {len(bad)} damaged or missing zips (listed in {Path(a.out) / 'bad_zips.txt'}); skipping them:")
        for b in bad[:10]:
            print("  ", b)
        weed = weed[~(weed["folder"] + "/" + weed["tray"] + ".zip").isin(
            [Path(b).parent.name + "/" + Path(b).name for b in bad])]
        print(f"{len(weed)} boxes remain after dropping them")

    # shuffle once with a fixed seed, then keep the first N boxes of each species
    sample = (weed.sample(frac=1, random_state=a.seed)
                  .groupby("label_id").head(a.per_species)
                  .reset_index(drop=True))
    sample["folder"] = sample["filename"].str.split("/").str[0]
    sample["tray"] = sample["filename"].str.split("/").str[1]
    sample["member"] = sample["tray"] + "/" + sample["filename"].str.split("/").str[-1] + ".jpeg"
    print(f"Sampled {len(sample)} boxes from {sample.groupby(['folder', 'tray']).ngroups} tray zips")

    out = Path(a.out)
    rows, missing = [], 0
    for (folder, tray), grp in sample.groupby(["folder", "tray"]):
        zpath = Path(a.zips) / folder / f"{tray}.zip"
        if not zpath.exists():
            missing += len(grp)
            continue
        with zipfile.ZipFile(zpath) as z:
            names = set(z.namelist())
            for r in grp.itertuples():
                if r.member not in names:
                    missing += 1
                    continue
                try:
                    img = Image.open(io.BytesIO(z.read(r.member))).convert("RGB")
                except Exception:
                    missing += 1
                    continue
                box = square_box(r.xmin, r.ymin, r.xmax, r.ymax, a.pad, *img.size)
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    missing += 1
                    continue
                (out / r.label_id).mkdir(parents=True, exist_ok=True)
                path = out / r.label_id / f"{r.bbox_id}.jpg"
                img.crop(box).save(path, quality=95)
                rows.append({"crop_path": path.as_posix(), "label": r.label_id,
                             "filename": r.filename, "short_side": int(r.short_side)})
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    print(f"Saved {len(man)} crops to {out} ({missing} skipped: zip or image not found)")
    print(man["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
