"""
Unseen-species test: how do the DeepWeeds-trained models react to MFWD plants?

No MFWD species is one of the 8 DeepWeeds weeds, so there is no "correct species". Every MFWD crop is a
NON-TARGET plant, and the right answer is "Negative" (not one of the 8 target weeds).
  false-alarm rate = share of crops a model labels as one of the 8 target weeds.

Three steps (all use the crops made by src.data.mfwd_make_crops):
  python -m src.evaluate_mfwd cnn --ckpt-dir <folder with fold1_best.pt..> --results-csv <its cnn_results.csv>   (Colab/GPU)
  python -m src.evaluate_mfwd svm                                                                              (laptop)
  python -m src.evaluate_mfwd summary                                                                          (laptop)

Nothing is retrained and the DeepWeeds test set is not touched.
"""
import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

RANDOM_SEED = 42
NEG = "Negative"
PRED_DIR = Path("results/predictions")
TABLE_DIR = Path("results/tables")


def class_names_from(splits_csv):
    df = pd.read_csv(splits_csv)
    tv = df[df["split"].isin(["train", "val"])]
    return sorted(tv["species"].astype(str).unique()), tv.reset_index(drop=True)


def run_cnn(a):
    import torch
    from torch.utils.data import DataLoader
    from src.models.cnn.train_cnn import WeedDataset, build_model, build_transforms

    names, _ = class_names_from(a.splits_csv)
    settings = ast.literal_eval(pd.read_csv(a.results_csv).loc[0, "settings"])
    arch, size, drop = settings["arch"], int(settings["image_size"]), float(settings["head_dropout"])
    man = pd.read_csv(a.manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tf = build_transforms(size)
    loader = DataLoader(WeedDataset(man["crop_path"], np.zeros(len(man)), ".", tf), batch_size=64,
                        shuffle=False, num_workers=a.workers)
    out = man[["crop_path", "label"]].copy()
    for k in range(1, a.folds + 1):
        m = build_model(arch, len(names), False, drop).to(device)
        m.load_state_dict(torch.load(Path(a.ckpt_dir) / f"fold{k}_best.pt", map_location=device))
        m.eval()
        probs = []
        with torch.no_grad():
            for x, _ in loader:
                probs.append(torch.softmax(m(x.to(device)), 1).cpu().numpy())
        p = np.concatenate(probs)
        out[f"pred_fold{k}"] = [names[i] for i in p.argmax(1)]
        out[f"conf_fold{k}"] = p.max(1)
        print(f"fold {k} done")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"Saved {a.out}")


def run_svm(a):
    from multiprocessing import Pool
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from src.models.classical_ml.extract_features import extract_features_for_image

    man = pd.read_csv(a.manifest)
    feat_path = Path(a.crop_features)
    if feat_path.exists():
        feats = pd.read_csv(feat_path)
    else:
        print(f"Extracting features from {len(man)} crops (about 1 per second per core)...")
        with Pool(a.workers) as pool:
            res = pool.map(extract_features_for_image, man["crop_path"].tolist(), chunksize=8)
        feats = pd.DataFrame([r if r is not None else {} for r in res])
        feats.insert(0, "crop_path", man["crop_path"])
        feats.to_csv(feat_path, index=False)
    feats = feats.set_index("crop_path").loc[man["crop_path"]]

    df = pd.read_csv(a.features_csv)
    tv = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    cols = [c for c in df.columns if c not in {"filepath", "species", "split"}]
    names = sorted(tv["species"].astype(str).unique())
    y = tv["species"].astype(str).map({c: i for i, c in enumerate(names)}).to_numpy()
    X = tv[cols].to_numpy(dtype=float)
    Xc = feats[cols].to_numpy(dtype=float)
    params = ast.literal_eval(pd.read_csv(a.results_csv).query("model == 'svm'")["best_params"].iloc[0])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(random_state=RANDOM_SEED))]).set_params(**params)
    out = man[["crop_path", "label"]].copy()
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=RANDOM_SEED)
    for k, (tr, _) in enumerate(skf.split(X, y), start=1):
        model = clone(pipe).fit(X[tr], y[tr])
        out[f"pred_fold{k}"] = [names[i] for i in model.predict(Xc)]
        print(f"fold {k} done")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"Saved {a.out}")


def false_alarm(df, folds):
    return np.array([(df[f"pred_fold{k}"] != NEG).mean() for k in range(1, folds + 1)])


def run_summary(a):
    cnn, svm = pd.read_csv(a.cnn_preds), pd.read_csv(a.svm_preds)
    assert (cnn["crop_path"].values == svm["crop_path"].values).all(), "the two files use different crops"
    K = a.folds
    fa_c, fa_s = false_alarm(cnn, K), false_alarm(svm, K)
    rows = []
    for name, df, fa in [("custom CNN", cnn, fa_c), ("SVM", svm, fa_s)]:
        row = {"model": name, "crops": len(df),
               "false_alarm_mean": fa.mean(), "false_alarm_std": fa.std(),
               "predicted_negative_mean": 1 - fa.mean()}
        if name == "custom CNN":
            conf = np.mean([df[f"conf_fold{k}"].mean() for k in range(1, K + 1)])
            conf_fa = np.mean([df.loc[df[f"pred_fold{k}"] != NEG, f"conf_fold{k}"].mean() for k in range(1, K + 1)])
            row.update(mean_confidence=conf, mean_confidence_on_false_alarms=conf_fa)
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "mfwd_openset_summary.csv", index=False)

    t = stats.ttest_rel(fa_c, fa_s)
    mc = []
    for k in range(1, K + 1):
        c_ok, s_ok = (cnn[f"pred_fold{k}"] == NEG).values, (svm[f"pred_fold{k}"] == NEG).values
        b, c = int((c_ok & ~s_ok).sum()), int((~c_ok & s_ok).sum())
        mc.append({"test": f"McNemar exact, fold {k} models", "cnn_only_correct": b, "svm_only_correct": c,
                   "p_value": stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0})
    sig = pd.DataFrame([{"test": "paired t-test on fold false-alarm rates", "p_value": t.pvalue}] + mc)
    sig.to_csv(TABLE_DIR / "mfwd_openset_significance.csv", index=False)

    per = pd.DataFrame({
        "cnn_false_alarm": [np.mean([(g[f"pred_fold{k}"] != NEG).mean() for k in range(1, K + 1)]) for _, g in cnn.groupby("label")],
        "svm_false_alarm": [np.mean([(g[f"pred_fold{k}"] != NEG).mean() for k in range(1, K + 1)]) for _, g in svm.groupby("label")],
        "crops": cnn.groupby("label").size().values}, index=sorted(cnn["label"].unique()))
    per.index.name = "mfwd_species"
    per.sort_values("cnn_false_alarm", ascending=False).to_csv(TABLE_DIR / "mfwd_openset_per_species.csv")

    # Which DeepWeeds species do false alarms get called?
    for name, df in [("cnn", cnn), ("svm", svm)]:
        calls = pd.concat([df[f"pred_fold{k}"] for k in range(1, K + 1)]).value_counts(normalize=True)
        calls.to_csv(TABLE_DIR / f"mfwd_predicted_class_share_{name}.csv", header=["share"])

    p = per.sort_values("svm_false_alarm")
    fig, ax = plt.subplots(figsize=(7, 8))
    y = np.arange(len(p))
    ax.barh(y - 0.2, p["svm_false_alarm"], 0.4, color="#E69F00", label="SVM")
    ax.barh(y + 0.2, p["cnn_false_alarm"], 0.4, color="#0072B2", label="Custom CNN")
    ax.set_yticks(y); ax.set_yticklabels(p.index, fontsize=8)
    ax.set_xlabel("Share of crops labelled as one of the 8 target weeds (lower is better)")
    ax.set_title("Unseen MFWD species: false-alarm rate by species", loc="left")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/mfwd_false_alarm.png", dpi=200)

    print(pd.DataFrame(rows).to_string(index=False)); print(); print(sig.to_string(index=False))
    print("\nSaved tables to results/tables and the figure to results/figures/mfwd_false_alarm.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cnn")
    c.add_argument("--ckpt-dir", required=True); c.add_argument("--results-csv", required=True)
    c.add_argument("--manifest", default="data/mfwd_crops/manifest.csv")
    c.add_argument("--splits-csv", default="data/deepweeds_splits.csv")
    c.add_argument("--out", default=str(PRED_DIR / "mfwd_cnn.csv"))
    c.add_argument("--folds", type=int, default=5); c.add_argument("--workers", type=int, default=2)
    s = sub.add_parser("svm")
    s.add_argument("--manifest", default="data/mfwd_crops/manifest.csv")
    s.add_argument("--features-csv", default="data/deepweeds_features.csv")
    s.add_argument("--results-csv", default="results/tables/classical_ml_results.csv")
    s.add_argument("--crop-features", default="data/mfwd_crop_features.csv")
    s.add_argument("--out", default=str(PRED_DIR / "mfwd_svm.csv"))
    s.add_argument("--folds", type=int, default=5); s.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("summary")
    m.add_argument("--cnn-preds", default=str(PRED_DIR / "mfwd_cnn.csv"))
    m.add_argument("--svm-preds", default=str(PRED_DIR / "mfwd_svm.csv"))
    m.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    {"cnn": run_cnn, "svm": run_svm, "summary": run_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
