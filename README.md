# 🧬 Equity in Post-HCT Survival Predictions

[![CI](https://github.com/MooseML/CIBMTR-HCT-Survival-Predictions/actions/workflows/ci.yml/badge.svg)](https://github.com/MooseML/CIBMTR-HCT-Survival-Predictions/actions/workflows/ci.yml)
[![Kaggle](https://img.shields.io/badge/Kaggle-CIBMTR-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)

An ensemble of gradient-boosted trees and a Cox neural network that ranks patients by risk after allogeneic hematopoietic cell transplantation (HCT), built for the [CIBMTR Kaggle competition](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions). The goal is a model that ranks risk **accurately and consistently across race groups**.

| | Race-stratified C-index |
|---|---|
| **Private leaderboard** (late submission) | **0.68663** |
| Public leaderboard | 0.68171 |
| Cross-validation (5 folds) | 0.6701 ± 0.0034 |

![Kaplan-Meier survival curves by race group](assets/survival_by_race.png)

## How It Works

```mermaid
flowchart LR
    A[Patient records] --> B[Feature engineering<br/>fitted per fold]
    B --> C[Stage 1: classifiers<br/>will an event occur?]
    B --> D[Stage 2: regressors<br/>when will it occur?]
    B --> E[CoxResNet<br/>log hazard]
    C --> F[Optuna-weighted blend]
    D --> F
    E --> F
    F --> G[Risk score]
```

1. **Feature engineering.** Adds age, comorbidity and performance-status interactions. Trees get ordinal-encoded categoricals; the neural network gets one-hot encoding and scaled numeric features.
2. **Stage 1: classification.** CatBoost, XGBoost, LightGBM and HistGBM predict whether an event occurs (`efs`).
3. **Stage 2: regression.** CatBoost, LightGBM and HistGBM each predict four views of event time: log time, Kaplan-Meier survival, Nelson-Aalen cumulative hazard and ranked time.
4. **CoxResNet.** A residual network in PyTorch, trained on the Cox partial likelihood.
5. **Blending.** Optuna tunes the weights that merge all 17 models into one risk score.

**Validation.** Folds are stratified by race group and event status. Imputation, encoders, scaling and survival targets are fitted on each fold's training rows only, and the test set is predicted by averaging the fold models.

## Results

![Cross-validation C-index for each model and the ensemble](assets/cv_scores.png)

<details>
<summary><b>Full score table</b></summary>

Mean ± standard deviation over 5 folds:

| Target | CatBoost | LightGBM | HistGBM | XGBoost |
|---|---|---|---|---|
| Event (`efs`) | 0.6449 ± 0.0046 | 0.6431 ± 0.0061 | 0.6440 ± 0.0050 | 0.6196 ± 0.0064 |
| Log event time | 0.6569 ± 0.0053 | 0.6428 ± 0.0049 | 0.6495 ± 0.0046 | – |
| Kaplan-Meier survival | 0.6647 ± 0.0063 | 0.6535 ± 0.0059 | 0.6517 ± 0.0048 | – |
| Nelson-Aalen hazard | 0.6687 ± 0.0056 | 0.6561 ± 0.0049 | 0.6592 ± 0.0037 | – |
| Ranked event time | 0.6600 ± 0.0049 | 0.6464 ± 0.0044 | 0.6486 ± 0.0039 | – |

| Model | Score |
|---|---|
| CoxResNet | 0.6442 ± 0.0071 |
| **Ensemble** (each fold scored with weights tuned on the other four) | **0.6701 ± 0.0034** |

Per-fold scores are in [`results/cv_scores.csv`](results/cv_scores.csv).

</details>

## Getting Started

### 1. Install

```bash
git clone https://github.com/MooseML/CIBMTR-HCT-Survival-Predictions.git
cd CIBMTR-HCT-Survival-Predictions

conda create -n cibmtr_env python=3.8
conda activate cibmtr_env
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -c conda-forge jupyter notebook
pip install -r requirements.txt
python -m ipykernel install --user --name=cibmtr_env
```

Developed with Python 3.8, CUDA 11.8 and an RTX 3070 Ti. On other hardware, pick a matching build from the [PyTorch install page](https://pytorch.org/get-started/locally/). The code also runs without a GPU, but CoxResNet is slow on a CPU.

### 2. Download the data

> [!IMPORTANT]
> **The competition data is not included.** Kaggle's rules don't allow it to be redistributed, so you need to download your own copy.

1. Sign in to Kaggle and accept the [competition rules](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/rules).
2. Set up a [Kaggle API token](https://www.kaggle.com/docs/api).
3. From the repo root, run:

```bash
python -m src.data
```

To download by hand instead, get the files from the [data page](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/data) and put `train.csv`, `test.csv`, `sample_submission.csv` and `data_dictionary.csv` in `data/`.

### 3. Run

**Full pipeline**, from features to `submission.csv`:

```bash
cd notebooks
jupyter notebook cibmtr-equitable-post-hct-survival-predictions.ipynb   # select the cibmtr_env kernel
```

**Cross-validation scores**, from the repo root:

```bash
python -m src.run_cv --all        # train every model
python -m src.run_cv --ensemble   # score the blend
python -m src.run_cv --table      # rebuild results/cv_scores.csv
```

The published CV scores were produced on a CPU and Apple MPS, so expect small differences on a CUDA GPU.

**Tests:**

```bash
pip install -r requirements-dev.txt   # Python 3.9, in a separate environment
pytest
```

<details>
<summary><b>Running on Kaggle</b></summary>

1. Upload the `src/` folder as a Kaggle Dataset and attach it to your notebook, along with the competition data and [pip-install-lifelines](https://www.kaggle.com/code/cdeotte/pip-install-lifelines).
2. Add the folder that contains `src/` to the path:

   ```python
   import sys
   sys.path.append("/kaggle/input/your-dataset")
   ```

3. Set `use_kaggle = True` in `src/config.py`.
4. Use a GPU session. On Kaggle's CPUs the full pipeline goes over the 9-hour limit.

</details>

## Project Structure

```
notebooks/      Main pipeline and exploratory analysis
src/            Features, targets, models, ensembling and CV runner
tests/          Fold isolation, model inputs, inference and metric tests
results/        Cross-validation scores
transformers/   Fitted encoders and scaler
assets/         README figures
data/           Competition files (download them yourself)
```

## About the Metric

The competition scores a **race-stratified concordance index**: the C-index is computed within each race group, and the final score is the mean minus the standard deviation across groups. A model only scores well if it ranks patients well in *every* group.

Predictions are risk scores, so **higher means shorter survival**. Targets that grow with survival time, such as log time, are sign-flipped before scoring.

---

Feel free to reuse or adapt this for your own survival modeling work, and open an issue if you have questions.
