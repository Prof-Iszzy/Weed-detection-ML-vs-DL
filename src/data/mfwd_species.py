"""
Summarise the MFWD label file (data/mfwd/gt.csv) WITHOUT unzipping anything.

gt.csv has one row per bounding box: track_id, label_id (EPPO species code), bbox_id,
xmin, ymin, xmax, ymax, filename, tray_id. So it tells us which species exist, how many
boxes and images each has, and how big the boxes are (small boxes = tiny crops).

Writes results/tables/mfwd_species_counts.csv

Run from the project folder:
    python -m src.data.mfwd_species
"""
from pathlib import Path
import pandas as pd

GT = Path("data/mfwd/gt.csv")
OUT = Path("results/tables/mfwd_species_counts.csv")

# The 8 DeepWeeds species, for the overlap check. EPPO codes are listed in OVERLAP_CODES only if
# you have confirmed them; the check below is by code, so an empty set means "no overlap found".
OVERLAP_CODES = set()   # fill in after checking the MFWD paper / EPPO database


def main():
    if not GT.exists():
        print(f"{GT} not found. Run from the project root.")
        return
    df = pd.read_csv(GT)
    df["width"] = df["xmax"] - df["xmin"]
    df["height"] = df["ymax"] - df["ymin"]
    df["short_side"] = df[["width", "height"]].min(axis=1)

    g = df.groupby("label_id")
    out = pd.DataFrame({
        "boxes": g.size(),
        "images": g["filename"].nunique(),
        "trays": g["tray_id"].nunique(),
        "median_short_side_px": g["short_side"].median(),
    }).sort_values("boxes", ascending=False)
    out["in_deepweeds"] = out.index.isin(OVERLAP_CODES)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT)
    print(f"{len(df)} boxes, {df['filename'].nunique()} images, {out.shape[0]} species codes\n")
    print(out.to_string())
    print(f"\nBoxes smaller than 64 px on the short side: {(df['short_side'] < 64).mean():.1%}")
    print(f"Species codes marked as in DeepWeeds: {int(out['in_deepweeds'].sum())} (empty set = none confirmed)")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
