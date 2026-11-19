"""
Phase 7, part 2 of 3: score the classical SVM ONCE on the frozen test set, the same way as the CNN.

Run this on your LAPTOP (it needs data/deepweeds_features.csv and results/tables/classical_ml_results.csv,
both created earlier).

What it does
------------
For each of the same five folds used for the CNN, it:
  1. trains a fresh SVM (the best hyperparameters found in train_ml.py) on that fold's training part,
  2. scores it on that fold's held-out part  -> the cross-validation score,
  3. scores it on the frozen test set          -> the test score.
So the SVM, like the CNN, ends up with five models trained on identical data, and the two methods can
be compared fairly (mean +/- std, paired test).

The folds are built exactly like in evaluate_cnn.py: same seed (42), same rows, same class numbering.
evaluate.py checks that the two fold assignments really are identical before comparing anything.

Outputs:
  results/predictions/svm_test_predictions.csv   filepath, true, pred_fold1..N
  results/predictions/svm_folds.csv              filepath, fold
  results/tables/svm_cv_fold_scores.csv          held-out-fold scores
  results/tables/svm_meta.csv                    support vectors, inference time

The flag --confirm-final is required (the test set must only be used once the models are final).

Run (from the project folder):
    python -m src.evaluate_svm --confirm-final
"""

import argparse
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_SEED = 42
NON_FEATURE_COLS = {"filepath", "species", "split"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--features-csv", default="data/deepweeds_features.csv")
    ap.add_argument("--results-csv", default="results/tables/classical_ml_results.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--folds", type=int, default=5)
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.confirm_final:
        print("This script scores the FROZEN TEST SET. Run it only when the models are final.\n"
              "Add --confirm-final to proceed.")
        return

    df = pd.read_csv(args.features_csv)
    trainval = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    class_names = sorted(trainval["species"].astype(str).unique())
    to_idx = {c: i for i, c in enumerate(class_names)}
    y_trainval = trainval["species"].astype(str).map(to_idx).to_numpy()
    y_test = test["species"].astype(str).map(to_idx).to_numpy()
    X_trainval = trainval[feature_cols].to_numpy(dtype=float)
    X_test = test[feature_cols].to_numpy(dtype=float)
    print(f"Train+val {len(trainval)}, test {len(test)}, {len(feature_cols)} features")

    # Best hyperparameters found earlier by train_ml.py (stored as text in the results table).
    results = pd.read_csv(args.results_csv)
    best_params = ast.literal_eval(results.loc[results["model"] == "svm", "best_params"].iloc[0])
    print(f"SVM hyperparameters: {best_params}")
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", SVC(random_state=RANDOM_SEED))])
    pipeline.set_params(**best_params)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=RANDOM_SEED)
    fold_of = np.zeros(len(trainval), dtype=int)
    out = pd.DataFrame({"filepath": test["filepath"], "true": test["species"].astype(str)})
    cv_rows, ms_per_image, n_sv = [], [], []

    for k, (train_idx, held_idx) in enumerate(skf.split(X_trainval, y_trainval), start=1):
        fold_of[held_idx] = k
        model = clone(pipeline).fit(X_trainval[train_idx], y_trainval[train_idx])

        held_pred = model.predict(X_trainval[held_idx])
        cv_rows.append({"fold": k,
                        "accuracy": accuracy_score(y_trainval[held_idx], held_pred),
                        "f1_macro": f1_score(y_trainval[held_idx], held_pred, average="macro", zero_division=0)})

        t0 = time.time()
        test_pred = model.predict(X_test)
        ms_per_image.append((time.time() - t0) / len(test) * 1000)
        out[f"pred_fold{k}"] = [class_names[i] for i in test_pred]
        n_sv.append(int(model.named_steps["clf"].n_support_.sum()))
        print(f"  fold {k}: held-out acc {cv_rows[-1]['accuracy']:.4f}, "
              f"test acc {accuracy_score(y_test, test_pred):.4f}")

    pred_dir, table_dir = Path(args.out_dir) / "predictions", Path(args.out_dir) / "tables"
    pred_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_dir / "svm_test_predictions.csv", index=False)
    pd.DataFrame({"filepath": trainval["filepath"], "fold": fold_of}).to_csv(pred_dir / "svm_folds.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(table_dir / "svm_cv_fold_scores.csv", index=False)
    pd.DataFrame([{"model": "svm", "params": int(np.mean(n_sv)),
                   "inference_ms_per_image": float(np.mean(ms_per_image)),
                   "inference_note": "cpu, features already extracted (extraction time not included); "
                                     "params = mean number of support vectors"}]).to_csv(table_dir / "svm_meta.csv", index=False)
    print(f"\nSaved predictions to {pred_dir / 'svm_test_predictions.csv'}")


if __name__ == "__main__":
    main()
