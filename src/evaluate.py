"""
Phase 7, part 3 of 3: compare the classical SVM and the custom CNN.

Run this on your LAPTOP after evaluate_cnn.py (Colab) and evaluate_svm.py (laptop) have produced
their prediction files. It does NOT touch images or models; it only reads the two prediction tables,
so you can re-run it as often as you like without "peeking" at anything new.

What it produces (algorithm steps 30-34):
  results/tables/phase7_comparison.csv     the main comparison table (mean +/- std over the 5 fold-models)
  results/tables/phase7_significance.csv   paired t-test, Wilcoxon, and McNemar tests
  results/tables/per_class_f1.csv          F1 for each weed species, both models
  results/tables/confusion_{svm,cnn}_normalized.csv   confusion matrices as numbers (for Onyema)
  results/tables/top_confusions.csv        the most common mistakes of each model (error analysis)
  results/tables/misclassified_images.csv  test images each model got wrong in 3+ of its 5 fold-models
  results/figures/confusion_matrix_svm.png, confusion_matrix_cnn.png

How the tests work, in plain words
  * Each model has FIVE test scores (one per fold-model, trained on identical data).
  * Paired t-test: asks whether the average difference between CNN and SVM across the five folds
    is bigger than the fold-to-fold wobble. n = 5 is small, so treat the p-value as a guide.
  * Wilcoxon signed-rank: the "no assumptions" alternative the handbook mentions. WARNING: with only
    5 pairs its smallest possible two-sided p-value is 0.0625, so it can NEVER reach p < 0.05 here, no
    matter how big the gap. That is a property of the test, not a problem with the CNN.
  * McNemar (exact): compares the two models on the SAME 2,600+ test images. It counts the images where
    only one of the two models is right. Far more sensitive, and the main test for the test set.

Run (from the project folder):
    python -m src.evaluate
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

INK = "#222222"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    return ap.parse_args()


def fold_columns(df):
    return sorted([c for c in df.columns if c.startswith("pred_fold")], key=lambda c: int(c.replace("pred_fold", "")))


def metrics_for(true, pred, labels):
    p, r, f1, _ = precision_recall_fscore_support(true, pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(true, pred), "f1_macro": f1, "precision_macro": p, "recall_macro": r}


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std())


def paired_row(test_name, metric, a_cnn, a_svm, note=""):
    d = np.asarray(a_cnn, dtype=float) - np.asarray(a_svm, dtype=float)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        # Every fold gave exactly the same difference: the t-test has nothing to measure the wobble with.
        return {"test": test_name, "metric": metric, "n_pairs": n, "mean_diff_cnn_minus_svm": d.mean(),
                "ci95_low": np.nan, "ci95_high": np.nan, "statistic": np.nan, "p_value": np.nan,
                "note": "t-test undefined: the difference is identical in every fold (or fewer than 2 folds)"}
    t_stat, t_p = stats.ttest_rel(a_cnn, a_svm)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {"test": test_name, "metric": metric, "n_pairs": n, "mean_diff_cnn_minus_svm": d.mean(),
            "ci95_low": d.mean() - half, "ci95_high": d.mean() + half,
            "statistic": float(t_stat), "p_value": float(t_p), "note": note}


def draw_confusion(matrix, labels, title, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", color=INK)
    ax.set_yticklabels(labels, color=INK)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else INK)
    ax.set_xlabel("Predicted", color=INK)
    ax.set_ylabel("Actual", color=INK)
    ax.set_title(title, color=INK, loc="left")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share of the actual class", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    rd = Path(args.results_dir)
    pred_dir, table_dir, fig_dir = rd / "predictions", rd / "tables", rd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    needed = [pred_dir / f for f in ["cnn_test_predictions.csv", "svm_test_predictions.csv",
                                     "cnn_folds.csv", "svm_folds.csv"]] + \
             [table_dir / f for f in ["cnn_cv_fold_scores.csv", "svm_cv_fold_scores.csv",
                                      "cnn_meta.csv", "svm_meta.csv"]]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print("Missing files (run evaluate_cnn on Colab and evaluate_svm on the laptop first,\n"
              "and copy the Colab outputs into the repo's results/ folders):")
        for m in missing:
            print("  ", m)
        return

    cnn = pd.read_csv(pred_dir / "cnn_test_predictions.csv")
    svm = pd.read_csv(pred_dir / "svm_test_predictions.csv")

    # ---- Safety checks: both models must have been scored on the same images, same folds ----
    cnn_folds, svm_folds = pd.read_csv(pred_dir / "cnn_folds.csv"), pd.read_csv(pred_dir / "svm_folds.csv")
    fold_check = cnn_folds.merge(svm_folds, on="filepath", suffixes=("_cnn", "_svm"))
    if len(fold_check) != len(cnn_folds) or len(fold_check) != len(svm_folds):
        raise SystemExit(f"The two models do not cover the same train+val images "
                         f"({len(cnn_folds)} vs {len(svm_folds)}). Some image probably failed feature extraction.")
    if not (fold_check["fold_cnn"] == fold_check["fold_svm"]).all():
        raise SystemExit("Fold assignments differ between the CNN and the SVM, so a paired comparison "
                         "would be unfair. Check that both used seed 42 and the same split file.")
    both = cnn.merge(svm, on="filepath", suffixes=("_cnn", "_svm"))
    if len(both) != len(cnn) or len(both) != len(svm):
        raise SystemExit("The two prediction files do not contain the same test images.")
    if not (both["true_cnn"] == both["true_svm"]).all():
        raise SystemExit("True labels disagree between the two files.")
    print(f"Checks passed: same {len(both)} test images, identical folds.\n")

    true = both["true_cnn"].to_numpy()
    labels = sorted(set(true))
    cnn_cols, svm_cols = fold_columns(cnn), fold_columns(svm)
    if len(cnn_cols) != len(svm_cols):
        raise SystemExit("Different number of folds for the two models.")
    n_folds = len(cnn_cols)
    cnn_pred = {c: both[c + "_cnn"].to_numpy() if c + "_cnn" in both else both[c].to_numpy() for c in cnn_cols}
    svm_pred = {c: both[c + "_svm"].to_numpy() if c + "_svm" in both else both[c].to_numpy() for c in svm_cols}

    # ---- Per-fold test metrics ----
    cnn_test = pd.DataFrame([metrics_for(true, cnn_pred[c], labels) for c in cnn_cols])
    svm_test = pd.DataFrame([metrics_for(true, svm_pred[c], labels) for c in svm_cols])
    cnn_cv = pd.read_csv(table_dir / "cnn_cv_fold_scores.csv").sort_values("fold")
    svm_cv = pd.read_csv(table_dir / "svm_cv_fold_scores.csv").sort_values("fold")
    cnn_meta, svm_meta = pd.read_csv(table_dir / "cnn_meta.csv").iloc[0], pd.read_csv(table_dir / "svm_meta.csv").iloc[0]

    # ---- Comparison table ----
    def row(name, test_df, cv_df, meta):
        r = {"model": name}
        for m in ["accuracy", "f1_macro", "precision_macro", "recall_macro"]:
            r[f"test_{m}_mean"], r[f"test_{m}_std"] = mean_std(test_df[m])
        for m in ["accuracy", "f1_macro"]:
            r[f"cv_{m}_mean"], r[f"cv_{m}_std"] = mean_std(cv_df[m])
        r["params"] = meta["params"]
        r["inference_ms_per_image"] = meta["inference_ms_per_image"]
        return r

    table = [row("Classical ML (SVM)", svm_test, svm_cv, svm_meta),
             row("Custom CNN", cnn_test, cnn_cv, cnn_meta)]
    ens = metrics_for(true, both["pred_ensemble"].to_numpy(), labels)
    table.append({"model": "Custom CNN, 5-model ensemble (supplementary)",
                  **{f"test_{m}_mean": v for m, v in ens.items()},
                  **{f"test_{m}_std": np.nan for m in ens}})
    comparison = pd.DataFrame(table)
    comparison.to_csv(table_dir / "phase7_comparison.csv", index=False)

    print("=== Test-set results, mean +/- std over the fold-models ===")
    for _, r in comparison.iterrows():
        std = lambda k: "" if pd.isna(r[f"test_{k}_std"]) else f" +/- {r[f'test_{k}_std']:.4f}"
        print(f"{r['model']:<48} acc {r['test_accuracy_mean']:.4f}{std('accuracy')}   "
              f"macro-F1 {r['test_f1_macro_mean']:.4f}{std('f1_macro')}")

    # ---- Significance tests ----
    sig = [paired_row("paired t-test (fold-models on test set)", "accuracy", cnn_test["accuracy"], svm_test["accuracy"]),
           paired_row("paired t-test (fold-models on test set)", "macro-F1", cnn_test["f1_macro"], svm_test["f1_macro"]),
           paired_row("paired t-test (held-out CV folds)", "accuracy", cnn_cv["accuracy"], svm_cv["accuracy"]),
           paired_row("paired t-test (held-out CV folds)", "macro-F1", cnn_cv["f1_macro"], svm_cv["f1_macro"])]
    min_p = 2 / 2 ** n_folds
    for name, a, b in [("accuracy", cnn_test["accuracy"], svm_test["accuracy"]),
                       ("macro-F1", cnn_test["f1_macro"], svm_test["f1_macro"])]:
        w = stats.wilcoxon(a, b)
        sig.append({"test": "Wilcoxon signed-rank (fold-models on test set)", "metric": name, "n_pairs": n_folds,
                    "mean_diff_cnn_minus_svm": float((np.asarray(a) - np.asarray(b)).mean()),
                    "statistic": float(w.statistic), "p_value": float(w.pvalue),
                    "note": f"with {n_folds} pairs the smallest possible two-sided p is {min_p:.4f}"})
    for k, c in enumerate(cnn_cols, start=1):
        svm_ok, cnn_ok = svm_pred[svm_cols[k - 1]] == true, cnn_pred[c] == true
        b, c_only = int((svm_ok & ~cnn_ok).sum()), int((~svm_ok & cnn_ok).sum())
        p = stats.binomtest(min(b, c_only), b + c_only, 0.5).pvalue if b + c_only > 0 else 1.0
        sig.append({"test": "McNemar exact (same test images)", "metric": f"fold {k} models",
                    "n_pairs": len(true), "mean_diff_cnn_minus_svm": (c_only - b) / len(true),
                    "statistic": f"SVM-only correct={b}, CNN-only correct={c_only}", "p_value": float(p), "note": ""})
    significance = pd.DataFrame(sig)
    significance.to_csv(table_dir / "phase7_significance.csv", index=False)
    print("\n=== Significance (CNN minus SVM) ===")
    print(significance[["test", "metric", "mean_diff_cnn_minus_svm", "p_value"]].to_string(index=False))

    # ---- Confusion matrices (row-normalised, averaged over the fold-models) ----
    def avg_confusion(pred_cols, pred_map):
        mats = []
        for c in pred_cols:
            m = confusion_matrix(true, pred_map[c], labels=labels).astype(float)
            mats.append(m / np.maximum(m.sum(axis=1, keepdims=True), 1))
        return np.mean(mats, axis=0)

    conf = {"svm": avg_confusion(svm_cols, svm_pred), "cnn": avg_confusion(cnn_cols, cnn_pred)}
    titles = {"svm": "Classical ML (SVM): test-set confusion matrix", "cnn": "Custom CNN: test-set confusion matrix"}
    for key, m in conf.items():
        pd.DataFrame(m, index=labels, columns=labels).to_csv(table_dir / f"confusion_{key}_normalized.csv")
        draw_confusion(m, labels, titles[key] + f"\n(row-normalised, mean of {n_folds} fold-models)",
                       fig_dir / f"confusion_matrix_{key}.png")

    # ---- Error analysis ----
    conf_rows = []
    for key, m in conf.items():
        off = [(labels[i], labels[j], m[i, j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
        for actual, predicted, rate in sorted(off, key=lambda t: -t[2])[:5]:
            conf_rows.append({"model": key, "actual": actual, "predicted_as": predicted, "share_of_actual_class": rate})
    pd.DataFrame(conf_rows).to_csv(table_dir / "top_confusions.csv", index=False)

    f1_rows = []
    for key, cols, pm in [("svm", svm_cols, svm_pred), ("cnn", cnn_cols, cnn_pred)]:
        per_fold = [precision_recall_fscore_support(true, pm[c], labels=labels, average=None, zero_division=0)[2] for c in cols]
        f1_rows.append(pd.Series(np.mean(per_fold, axis=0), index=labels, name=f"{key}_f1"))
    per_class = pd.concat(f1_rows, axis=1)
    per_class["cnn_minus_svm"] = per_class["cnn_f1"] - per_class["svm_f1"]
    per_class.index.name = "species"
    per_class.to_csv(table_dir / "per_class_f1.csv")

    mis = []
    for key, cols, pm in [("svm", svm_cols, svm_pred), ("cnn", cnn_cols, cnn_pred)]:
        wrong = np.stack([pm[c] != true for c in cols])  # folds x images
        for i in np.where(wrong.sum(axis=0) >= 3)[0]:
            wrong_preds = [pm[c][i] for c in cols if pm[c][i] != true[i]]
            mis.append({"model": key, "filepath": both["filepath"].iloc[i], "true": true[i],
                        "n_wrong_of_fold_models": int(wrong[:, i].sum()),
                        "most_common_wrong_prediction": pd.Series(wrong_preds).mode().iloc[0]})
    pd.DataFrame(mis).to_csv(table_dir / "misclassified_images.csv", index=False)

    print("\n=== Per-class F1 (mean over fold-models) ===")
    print(per_class.round(3).to_string())
    print("\n=== Most common mistakes ===")
    print(pd.DataFrame(conf_rows).round(3).to_string(index=False))
    print(f"\nSaved tables to {table_dir} and confusion matrices to {fig_dir}")


if __name__ == "__main__":
    main()
