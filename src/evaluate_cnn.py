"""
Phase 7, part 1 of 3: score the trained CNN fold-models ONCE on the frozen test set.

Run this on COLAB (it needs the GPU, the test images and the saved checkpoints).

What it does
------------
Training (train_cnn.py) saved one best model per fold: fold1_best.pt ... fold5_best.pt.
Each of those five models is a CNN trained on a different 80% of train+val. Here we load each
one and predict the test images (the 15% that has been locked away since Phase 2).

Why five models and not one "final" model?
  The classical SVM is scored the same way (evaluate_svm.py refits it on the same five folds).
  Both paradigms therefore get five test scores each, trained on identical data, so we can
  report mean +/- std AND run a paired significance test. That is the fair comparison.
  (As an extra, we also save the average-of-five "ensemble" prediction. It is reported as a
  supplementary row only, because an ensemble of five networks is a different model.)

Outputs (small files; download them from Colab/Drive and put them in the repo):
  results/predictions/cnn_test_predictions.csv   filepath, true, pred_fold1..N, pred_ensemble
  results/predictions/cnn_folds.csv              filepath, fold   (which fold held out each train+val image)
  results/tables/cnn_cv_fold_scores.csv          the held-out-fold scores from training (for the paired test)
  results/tables/cnn_meta.csv                    parameters, inference time

The test set is only meant to be used when the models are FINAL. The flag --confirm-final is
required so nobody runs this by accident while still tuning.

Run (from the project folder on Colab):
    python -m src.evaluate_cnn --confirm-final \
        --ckpt-dir /content/drive/MyDrive/weed_cnn_out \
        --results-csv /content/drive/MyDrive/weed_cnn_out/cnn_results.csv
"""

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.models.cnn.train_cnn import RANDOM_SEED, WeedDataset, build_model, build_transforms


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final", action="store_true",
                    help="required: confirms the models are final and the test set may be used")
    ap.add_argument("--splits-csv", default="data/deepweeds_splits.csv")
    ap.add_argument("--root", default=".")
    ap.add_argument("--ckpt-dir", default="results/checkpoints/cnn")
    ap.add_argument("--results-csv", default="results/tables/cnn_results.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.confirm_final:
        print("This script scores the FROZEN TEST SET. Run it only when training is finished.\n"
              "Add --confirm-final to proceed.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Model settings are read from the training run, so they can never disagree with it.
    summary = pd.read_csv(args.results_csv)
    settings = ast.literal_eval(summary.loc[0, "settings"])
    arch, image_size, head_dropout = settings["arch"], int(settings["image_size"]), float(settings["head_dropout"])
    n_params = int(summary.loc[0, "params"])
    print(f"Architecture: {arch}, image size {image_size}, head dropout {head_dropout}")

    df = pd.read_csv(args.splits_csv)
    trainval = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    class_names = sorted(trainval["species"].astype(str).unique())
    to_idx = {c: i for i, c in enumerate(class_names)}
    y_trainval = trainval["species"].astype(str).map(to_idx).to_numpy()
    y_test = test["species"].astype(str).map(to_idx).to_numpy()
    print(f"Test images: {len(test)}   classes: {class_names}")

    # Re-create the exact folds used in training (same seed, same rows, same order).
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=RANDOM_SEED)
    fold_of = np.zeros(len(trainval), dtype=int)
    for k, (_, held_out) in enumerate(skf.split(trainval, y_trainval), start=1):
        fold_of[held_out] = k

    _, eval_tf = build_transforms(image_size)
    loader = DataLoader(WeedDataset(test["filepath"].to_numpy(), y_test, args.root, eval_tf),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")

    out = pd.DataFrame({"filepath": test["filepath"], "true": test["species"].astype(str)})
    prob_sum = np.zeros((len(test), len(class_names)))
    ms_per_image = []
    for k in range(1, args.folds + 1):
        ckpt = Path(args.ckpt_dir) / f"fold{k}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} not found. Is --ckpt-dir correct and was training finished?")
        model = build_model(arch, len(class_names), False, head_dropout).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        probs, t0 = [], time.time()
        with torch.no_grad():
            for x, _ in loader:
                probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        probs = np.concatenate(probs)
        ms_per_image.append((time.time() - t0) / len(test) * 1000)

        prob_sum += probs
        out[f"pred_fold{k}"] = [class_names[i] for i in probs.argmax(1)]
        acc = float((probs.argmax(1) == y_test).mean())
        print(f"  fold {k} model: test accuracy {acc:.4f}")

    out["pred_ensemble"] = [class_names[i] for i in prob_sum.argmax(1)]

    pred_dir, table_dir = Path(args.out_dir) / "predictions", Path(args.out_dir) / "tables"
    pred_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_dir / "cnn_test_predictions.csv", index=False)
    pd.DataFrame({"filepath": trainval["filepath"], "fold": fold_of}).to_csv(pred_dir / "cnn_folds.csv", index=False)

    # Held-out-fold scores saved by train_cnn.py (used for the paired test on the CV scores).
    rows = []
    for k in range(1, args.folds + 1):
        r = json.loads((Path(args.ckpt_dir) / f"fold{k}_result.json").read_text())
        rows.append({"fold": k, "accuracy": r["accuracy"], "f1_macro": r["f1_macro"]})
    pd.DataFrame(rows).to_csv(table_dir / "cnn_cv_fold_scores.csv", index=False)

    pd.DataFrame([{"model": f"custom_{arch}", "params": n_params,
                   "inference_ms_per_image": float(np.mean(ms_per_image)),
                   "inference_note": f"{device.type}, includes image loading"}]).to_csv(
        table_dir / "cnn_meta.csv", index=False)
    print(f"\nSaved predictions to {pred_dir / 'cnn_test_predictions.csv'}")
    print("Next: download the files in results/predictions and results/tables into the repo, "
          "then run evaluate_svm and evaluate.")


if __name__ == "__main__":
    main()
