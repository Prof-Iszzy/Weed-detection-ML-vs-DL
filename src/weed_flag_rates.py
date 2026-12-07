"""
Put the DeepWeeds test result and the MFWD result side by side, as a simple weed / not-weed question.

For each model (5 fold-models, mean +/- std) it reports:
  weed_flagged_deepweeds   share of true weed images (the 8 species) that the model labels as a weed (not 'Negative')
  negative_ok_deepweeds    share of true 'Negative' images labelled 'Negative'
  flagged_unseen_mfwd      share of unseen MFWD plants labelled as one of the 8 target weeds
Reads only existing prediction files. Writes results/tables/weed_vs_nonweed_summary.csv.

Run: python -m src.weed_flag_rates
"""
from pathlib import Path
import numpy as np
import pandas as pd

NEG, K = "Negative", 5
P = Path("results/predictions")


def rates(df):
    w, n = df["true"] != NEG, df["true"] == NEG
    wf = [(df.loc[w, f"pred_fold{k}"] != NEG).mean() for k in range(1, K + 1)]
    nk = [(df.loc[n, f"pred_fold{k}"] == NEG).mean() for k in range(1, K + 1)]
    return np.array(wf), np.array(nk)


def main():
    rows = []
    for name, dw, mf in [("SVM", "svm_test_predictions.csv", "mfwd_svm.csv"),
                         ("custom CNN", "cnn_test_predictions.csv", "mfwd_cnn.csv")]:
        wf, nk = rates(pd.read_csv(P / dw))
        m = pd.read_csv(P / mf)
        fl = np.array([(m[f"pred_fold{k}"] != NEG).mean() for k in range(1, K + 1)])
        rows.append({"model": name,
                     "weed_flagged_deepweeds": f"{wf.mean():.3f} +/- {wf.std():.3f}",
                     "negative_ok_deepweeds": f"{nk.mean():.3f} +/- {nk.std():.3f}",
                     "flagged_unseen_mfwd": f"{fl.mean():.3f} +/- {fl.std():.3f}"})
    out = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/tables/weed_vs_nonweed_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
