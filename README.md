# Weed Detection in Smart Agriculture
### Comparing a classical machine-learning model with a custom CNN on DeepWeeds, and testing both on unseen species (MFWD)

**Course:** ML/DL Research Paper Assignment, Bells University of Technology
**Team:** Akinwola Israel (model work), Adeshina Emmanuel (literature), Onyema Tochukwu (figures and discussion), Divine (report lead)

---

## Problem statement

Weed identification is a bottleneck for automated weed control in smart agriculture. This project compares
two paradigms on multi-species weed classification: a **classical ML baseline** (handcrafted colour, texture and
shape features with an SVM or Random Forest) and a **custom CNN** (a pretrained ResNet-50 with our own head,
focal loss and class weights). Both are trained on identical 5-fold splits of DeepWeeds, scored once on a frozen
test set, and compared with significance tests. We then examine how both behave on a second dataset (MFWD) whose
28 species are all unseen.

(An earlier plan included a Vision Transformer and crop detection. Both were dropped to fit team size and time.)

## Datasets

| Dataset | Role | Species | Size |
|---|---|---|---|
| [DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) | Train / validation / test | 8 weed species + Negative | 17,509 images (14,882 train+val, 2,627 test) |
| [MFWD](https://doi.org/10.5281/zenodo.7598372) | Unseen-species test only, never trained on | 28 weed species (plus crop varieties and a generic "Weed" label) | 64,494 annotated tray photographs, 200,148 boxes |

None of the 28 MFWD weed species is one of the 8 DeepWeeds species, so the second-dataset test reports how often
each model labels an unseen plant as a target weed. It is not an accuracy score.

Data is not committed (see `.gitignore`). `src/data/download.py` fetches both datasets into `data/`.
The DeepWeeds split is stratified 70/15/15 with seed 42 and frozen in `data/deepweeds_splits.csv`.

## Main results (DeepWeeds test set, 2,627 images, mean +/- std over 5 fold-models)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Classical ML (SVM, 13 handcrafted features) | 0.7260 +/- 0.0036 | 0.6236 +/- 0.0049 |
| Custom CNN (ResNet-50) | 0.9449 +/- 0.0051 | 0.9348 +/- 0.0058 |
| Custom CNN, 5-model ensemble (supplementary) | 0.9657 | 0.9596 |

Cross-validation (5-fold): SVM 0.7253 +/- 0.0055 accuracy, CNN 0.9395 +/- 0.0080. The CNN beats the SVM on all 9 classes.
Paired t-tests and exact McNemar tests (same test images) both give p far below 0.05.
Full tables are in `results/tables/`.

Ablations (fold 1 unless stated; run after the main comparison): removing augmentation lowered accuracy by 1.6
points; cross-entropy instead of focal loss changed it by under 0.1; the default head and no class weights scored
higher than the main model. No class weights, all 5 folds: 0.9593 +/- 0.0032 CV accuracy (test 0.9595 +/- 0.0045).
The main model stays the reported configuration; the variant is a supplementary result.

## Repository structure

```
weed-detection-project/
├── configs/              # experiment configs
├── data/                 # datasets (gitignored)
├── docs/                 # plans and team guides
├── notebooks/            # exploratory analysis only
├── results/
│   ├── figures/          # plots and confusion matrices
│   ├── predictions/      # saved test-set and MFWD predictions (small CSVs)
│   └── tables/           # all result tables as CSV
├── src/
│   ├── data/             # download, splits, EDA, MFWD species counts and crop builder
│   ├── models/
│   │   ├── classical_ml/ # feature extraction + RF / SVM
│   │   └── cnn/          # custom CNN training (with ablation switches)
│   ├── utils/            # plot_results.py (comparison chart)
│   ├── evaluate_cnn.py   # score the 5 CNN fold-models on the test set (Colab)
│   ├── evaluate_svm.py   # score the 5 SVM fold-models on the test set (laptop)
│   ├── evaluate.py       # comparison tables, significance tests, confusion matrices
│   ├── evaluate_mfwd.py  # unseen-species test on MFWD crops
│   └── weed_flag_rates.py# DeepWeeds vs MFWD weed / not-weed summary
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
CNN training and CNN test scoring need a GPU (we used a Colab T4). Everything else runs on a laptop CPU.
Large files (`.pt` checkpoints, MFWD zips, crops) are not committed.

## Reproducing results

All scripts use seed 42 and are run from the project folder.

```bash
# Data, verification, frozen split, EDA
python -m src.data.download
python -m src.data.verify_deepweeds
python -m src.data.make_splits
python -m src.data.eda

# Classical ML baseline (features, then RF + SVM with 5-fold CV)
python -m src.models.classical_ml.extract_features     # slow: about 4.5 hours for 17,509 images
python -m src.models.classical_ml.train_ml

# Custom CNN, 5-fold CV (GPU). Results go to results/tables/cnn_results.csv
python -m src.models.cnn.train_cnn --root .

# Phase 7: score the final models once on the frozen test set, then compare
python -m src.evaluate_cnn --confirm-final   # Colab: GPU + checkpoints
python -m src.evaluate_svm --confirm-final   # laptop: needs data/deepweeds_features.csv
python -m src.evaluate                       # tables, tests, confusion matrices

# Phase 8 ablations (each in its own --out-dir / --results-csv; fold 1 only unless stated)
python -m src.models.cnn.train_cnn --root . --only-folds 1 --default-head --out-dir <dir> --results-csv <csv>
python -m src.models.cnn.train_cnn --root . --only-folds 1 --no-augment   --out-dir <dir> --results-csv <csv>
python -m src.models.cnn.train_cnn --root . --only-folds 1 --loss ce      --out-dir <dir> --results-csv <csv>
python -m src.models.cnn.train_cnn --root . --no-class-weights            --out-dir <dir> --results-csv <csv>   # all 5 folds

# MFWD unseen-species test
python -m src.data.mfwd_species                    # species and box counts from gt.csv (no unzipping)
python -m src.data.mfwd_make_crops                 # sample up to 100 crops per weed species from the tray zips
python -m src.evaluate_mfwd svm                    # laptop
python -m src.evaluate_mfwd cnn --ckpt-dir <folder with fold1_best.pt ...> --results-csv <cnn_results.csv> --workers 0
python -m src.evaluate_mfwd summary                # tables and figure
python -m src.weed_flag_rates                      # DeepWeeds vs MFWD weed / not-weed table

python -m src.utils.plot_results                   # model comparison chart
```

Notes: the test set must only be scored once the models are final (`--confirm-final`). 59 of the 640 MFWD tray
archives in our download could not be read; `mfwd_make_crops` skips them and lists them in `bad_zips.txt`.

## Team and contributions

| Member | Role | Responsible for |
|---|---|---|
| Akinwola Israel | Model and results lead | Classical ML, CNN, ablations, MFWD test, final tables; collates the annotated bibliography |
| Adeshina Emmanuel | Literature reviewer | Paper pool, Evidence Table share, annotated entries, Related Work |
| Onyema Tochukwu | Visualisation / Discussion | Paper-quality figures, Results text, Discussion |
| Divine | Report lead | Master report, Introduction, abstract, Conclusion, references, annotated entries |

See `docs/` for the reading split, the literature plan and each member's guide.

## Status

- [x] Data acquired, verified and split (frozen)
- [x] Classical ML baseline (5-fold CV)
- [x] Custom CNN (5-fold CV)
- [x] Phase 7: test-set comparison and significance tests
- [x] Ablations (fold 1; no-class-weights on all folds)
- [x] MFWD unseen-species test
- [ ] Literature review and annotated bibliography (in progress)
- [ ] Report writing and final checks

## AI-use disclosure

An AI assistant (Claude) was used for planning, writing and debugging code, drafting text and building the first
literature evidence table. Team members ran all experiments, verified numbers against the result files and
papers, and rewrote text in their own words. The final report carries the full disclosure and contribution statement.
