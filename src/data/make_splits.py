"""
Create the stratified train/val/test split for DeepWeeds and FREEZE it.

Phase 2, Step 13 of project_execution_algorithm.md.

IMPORTANT: run this ONCE. The output is a CSV listing which split each image
belongs to. From this point on, every model (classical ML, CNN) reads from
this same CSV, so all comparisons in Phase 7 use identical splits. Do not
touch the "test" rows again until Phase 7 — that's the frozen test set.

Run this with: python -m src.data.make_splits
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEEPWEEDS_DIR = Path("data/deepweeds")
OUTPUT_CSV = Path("data/deepweeds_splits.csv")
RANDOM_SEED = 42  # fixed seed — every model must use this same seed, per Phase 4/5's shared protocol
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def make_splits() -> None:
    if OUTPUT_CSV.exists():
        print(f"{OUTPUT_CSV} already exists — refusing to overwrite a frozen split.")
        print("If you genuinely need to regenerate it, delete the file manually first "
              "(and be aware this invalidates any results already computed against it).")
        return

    if not DEEPWEEDS_DIR.exists():
        print(f"ERROR: {DEEPWEEDS_DIR} does not exist. Has the download finished?")
        return

    rows = []
    species_dirs = sorted([d for d in DEEPWEEDS_DIR.iterdir() if d.is_dir() and d.name != "_raw"])
    for species_dir in species_dirs:
        # Sorted explicitly — glob() order isn't guaranteed consistent across
        # OS/filesystems, and we need identical ordering everywhere so the
        # split assignment (given the same seed) is reproducible anywhere.
        image_files = sorted(list(species_dir.glob("*.jpg")) + list(species_dir.glob("*.jpeg")))
        for img_path in image_files:
            # .as_posix() forces forward slashes regardless of OS, so this CSV
            # works unchanged on Windows, Colab, Mac, or Linux.
            rows.append({"filepath": img_path.as_posix(), "species": species_dir.name})

    df = pd.DataFrame(rows)
    print(f"Found {len(df)} images across {df['species'].nunique()} species.")

    # First split off the test set (stratified so rare species aren't wiped out)
    train_val_df, test_df = train_test_split(
        df, test_size=TEST_FRAC, stratify=df["species"], random_state=RANDOM_SEED
    )
    # Then split what's left into train/val
    val_relative_frac = VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_relative_frac, stratify=train_val_df["species"], random_state=RANDOM_SEED
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    final_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSplit sizes:")
    print(final_df["split"].value_counts())
    print(f"\nPer-species breakdown by split:")
    print(final_df.groupby(["species", "split"]).size().unstack(fill_value=0))

    print(f"\nSaved to {OUTPUT_CSV}.")
    print("This file is now FROZEN. Every model reads from it. "
          "Do not touch 'test' rows again until Phase 7.")


if __name__ == "__main__":
    make_splits()
