"""Fold isolation, train/serve consistency, inference and metric behaviour."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import KFold

import src.train as train_module
from src.config import CFG
from src.feature_engineering import FE
from src.metric import score
from src.targets import Targets
from tests.conftest import NUM_COLS, build_md, make_raw

PIPELINES = ["tree", "coxresnet"]
SMALL = {
    "CatBoost": {"iterations": 15, "allow_writing_files": False, "random_seed": 0},
    "XGBoost": {"n_estimators": 15, "seed": 0},
    "LightGBM": {"n_estimators": 15, "verbose": -1, "min_child_samples": 5, "seed": 0},
    "HistGBM": {"max_iter": 15, "random_state": 0},
}


def test_rows(raw):
    return raw.drop(columns=["efs", "efs_time"])


test_rows.__test__ = False


# --- fold isolation ---------------------------------------------------------------------------

@pytest.mark.parametrize("pipeline", PIPELINES)
def test_transforms_are_fitted_on_training_rows_only(monkeypatch, pipeline):
    raw = make_raw()
    # make every fold's statistics clearly different from the full-data ones
    raw["donor_age"] = raw["donor_age"] + np.arange(len(raw))
    raw.loc[0, "graft_type"] = "only in the first validation fold"
    fitted = []
    real_fit = FE.fit
    monkeypatch.setattr(FE, "fit", lambda self, df, *a, **k: fitted.append((self, df.index)) or real_fit(self, df, *a, **k))
    md = build_md(raw)
    md.cv = KFold(3)
    if pipeline == "tree":
        md.train_tree_model("HistGBM", SMALL["HistGBM"], "log_efs_time", False, "t")
    else:
        monkeypatch.setattr(train_module, "CoxResNet", TinyCox)
        monkeypatch.setitem(CFG.cox_resnet_params, "epochs", 1)
        md.train_cox_resnet()

    assert len(fitted) == 3
    for (fe, rows), (tr, _) in zip(fitted, KFold(3).split(raw)):
        assert list(rows) == list(tr)
        train_only = raw.iloc[tr]
        pd.testing.assert_series_equal(fe.medians, train_only[NUM_COLS].median())
        assert fe.medians["donor_age"] != raw["donor_age"].median()
        seen = set(fe.encoder.categories_[fe.feature_cat.index("graft_type")])
        assert seen == set(train_only["graft_type"])
        if pipeline == "coxresnet":
            filled = train_only[NUM_COLS].fillna(train_only[NUM_COLS].median()).astype(np.float32)
            np.testing.assert_allclose(fe.scaler.mean_, filled.mean(), rtol=1e-5)
    assert "only in the first validation fold" not in fitted[0][0].encoder.categories_[fitted[0][0].feature_cat.index("graft_type")]


def test_training_targets_ignore_validation_rows(monkeypatch):
    """Changing validation outcomes must not move the targets the model is trained on"""
    def training_targets(raw):
        seen = []

        class Recorder:
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y, **kwargs):
                seen.append(np.asarray(y, dtype=float))

            def predict(self, X):
                return np.arange(len(X), dtype=float)

        monkeypatch.setattr(train_module, "HistGradientBoostingRegressor", Recorder)
        md = build_md(raw)
        md.cv = KFold(3)
        for target in ("km_survival_prob", "na_cum_hazard", "ranked_efs_time"):
            md.train_tree_model("HistGBM", {}, target, False, "t")
        return seen[::3]  # first fold of each target

    raw = make_raw()
    changed = raw.copy()
    first_val = next(KFold(3).split(raw))[1]
    changed.loc[first_val, "efs_time"] = 500.0  # also a new global maximum
    for a, b in zip(training_targets(raw), training_targets(changed)):
        np.testing.assert_array_equal(a, b)


def test_targets_apply_training_statistics():
    train = pd.DataFrame({"efs_time": [1.0, 2.0, 3.0, 4.0], "efs": [1, 1, 0, 1]})
    out = Targets.fit(Targets.__new__(Targets), train).transform(pd.DataFrame({"efs_time": [0.5, 2.0, 99.0], "efs": [1, 1, 1]}))
    assert out["ranked_efs_time"].tolist() == [0.0, 0.5, 1.0]
    assert out["km_survival_prob"].is_monotonic_decreasing
    assert out["na_cum_hazard"].is_monotonic_increasing


# --- train/serve consistency ------------------------------------------------------------------

@pytest.mark.parametrize("pipeline", PIPELINES)
def test_test_features_match_training_features(pipeline):
    raw = make_raw()
    fe = FE()
    train = fe.feature_engineering_pipeline(raw, pipeline, train=True)["X"]
    # few rows, few categories, an unseen category, an all-missing categorical
    tiny = test_rows(raw).iloc[:3].copy()
    tiny["race_group"] = "White"
    tiny["graft_type"] = ["Bone marrow", "never seen", "Peripheral blood"]
    tiny["dri_score"] = np.nan
    test = FE().feature_engineering_pipeline(tiny, pipeline, train=False)["X"]
    assert list(test.columns) == list(train.columns)
    assert test.dtypes.tolist() == train.dtypes.tolist()


@pytest.mark.parametrize("pipeline", PIPELINES)
def test_a_row_is_encoded_the_same_alone_or_in_a_batch(pipeline):
    """Codes and imputed values must not depend on which other rows are in the frame"""
    raw = make_raw()
    fe = FE().fit(raw, pipeline)
    together = fe.transform(test_rows(raw))
    for i in (0, 1, 2, int(np.flatnonzero(raw["donor_age"].isna())[0])):
        pd.testing.assert_frame_equal(fe.transform(test_rows(raw).iloc[[i]]), together.iloc[[i]])


@pytest.mark.parametrize("pipeline", PIPELINES)
def test_missing_feature_raises(pipeline):
    raw = make_raw()
    fe = FE().fit(raw, pipeline)
    with pytest.raises(ValueError, match="age_at_hct"):
        fe.transform(test_rows(raw).drop(columns="age_at_hct"))


# --- training and inference -------------------------------------------------------------------

@pytest.mark.parametrize("is_classifier", [False, True])
@pytest.mark.parametrize("library", SMALL)
def test_inference_averages_every_fold_model(library, is_classifier):
    raw = make_raw()
    md = build_md(raw)
    target = "efs" if is_classifier else "log_efs_time"
    models, _ = md.train_tree_model(library, SMALL[library], target, is_classifier, "t")
    single = [md.infer_tree_model(test_rows(raw), [m], is_classifier) for m in models]
    assert len(models) == 3 and not np.allclose(single[0], single[1])
    np.testing.assert_allclose(md.infer_tree_model(test_rows(raw), models, is_classifier), np.mean(single, axis=0))


@pytest.mark.parametrize("library", SMALL)
def test_oof_predictions_equal_inference_on_the_same_rows(library):
    """Validation and inference must be the same computation"""
    raw = make_raw()
    md = build_md(raw)
    models, oof = md.train_tree_model(library, SMALL[library], "log_efs_time", False, "t")
    for m, (_, val) in zip(models, md.cv.split(raw, md.strat_col)):
        np.testing.assert_allclose(md.infer_tree_model(test_rows(raw).iloc[val], [m], False), oof[val], rtol=1e-6)


@pytest.mark.parametrize("library", SMALL)
def test_cv_is_reproducible_and_uses_every_tree(library):
    raw = make_raw()
    runs = [build_md(raw).train_tree_model(library, SMALL[library], "log_efs_time", False, "t") for _ in range(2)]
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
    if library == "CatBoost":  # the one library that would truncate itself on the validation fold
        assert [m.model.tree_count_ for m in runs[0][0]] == [SMALL[library]["iterations"]] * 3


class TinyCox(torch.nn.Module):
    def __init__(self, input_size, **kwargs):
        super().__init__()
        self.layer = torch.nn.Linear(input_size, 1)

    def forward(self, x):
        return self.layer(x)


def test_cox_oof_equals_inference_and_averages(monkeypatch):
    monkeypatch.setattr(train_module, "CoxResNet", TinyCox)
    monkeypatch.setitem(CFG.cox_resnet_params, "epochs", 2)
    raw = make_raw()
    md = build_md(raw)
    models, oof = md.train_cox_resnet()
    for m, (_, val) in zip(models, md.cv.split(raw, md.strat_col)):
        np.testing.assert_allclose(md.infer_cox_resnet([m], test_rows(raw).iloc[val]), oof[val], rtol=1e-4, atol=1e-5)
    single = [md.infer_cox_resnet([m], test_rows(raw)) for m in models]
    np.testing.assert_allclose(md.infer_cox_resnet(models, test_rows(raw)), np.mean(single, axis=0), rtol=1e-6)


# --- metric -----------------------------------------------------------------------------------

def metric(raw, prediction):
    truth = raw[["ID", "efs", "efs_time", "race_group"]].copy()
    return score(truth, pd.DataFrame({"ID": raw["ID"], "prediction": prediction}), "ID")


def test_metric_perfect_and_shuffled():
    raw = make_raw(n=3000)
    risk = -raw["efs_time"].to_numpy()
    assert metric(raw, risk) > 0.99
    assert metric(raw, -risk) < 0.01
    assert abs(metric(raw, np.random.default_rng(0).permutation(risk)) - 0.5) < 0.05
