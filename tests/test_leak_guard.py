"""No information from the label columns (efs, efs_time) may reach a model's inputs.

Estimators are replaced by recorders, so these tests see exactly the matrices the
real models would be fitted on and asked to predict.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import KFold

import src.train as train_module
from tests.conftest import build_md, make_raw

LABEL_DERIVED = {"efs", "efs_time", "efs_as_feat", "log_efs_time", "ranked_efs_time", "target_norm",
                 "km_survival_prob", "na_cum_hazard", "neg_exp_na_cum_hazard"}
TARGETS = ["log_efs_time", "km_survival_prob", "na_cum_hazard", "ranked_efs_time"]
LIBRARIES = {"CatBoost": "CatBoost{}", "XGBoost": "XGB{}", "LightGBM": "LGBM{}", "HistGBM": "HistGradientBoosting{}"}
CASES = [(lib, t, False) for lib in LIBRARIES for t in TARGETS] + [(lib, "efs", True) for lib in LIBRARIES]


def record_tree_inputs(monkeypatch, raw, library, target, is_classifier):
    seen = []

    class Recorder:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y, **kwargs):
            seen.append(X.copy())
            return self

        def predict(self, X, **kwargs):
            seen.append(X.copy())
            return np.linspace(0.1, 0.9, len(X))

        def predict_proba(self, X):
            p = self.predict(X)
            return np.column_stack([1 - p, p])

    monkeypatch.setattr(train_module, LIBRARIES[library].format("Classifier" if is_classifier else "Regressor"), Recorder)
    np.random.seed(0)
    md = build_md(raw)
    md.cv = KFold(3)  # folds must not depend on the labels we are about to change
    md.train_tree_model(library, {}, target, is_classifier, "test")
    return seen


def record_cox_inputs(monkeypatch, raw):
    seen = []

    class Recorder(torch.nn.Module):
        def __init__(self, input_size, **kwargs):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def cuda(self, *a, **k):
            return self

        def to(self, *a, **k):
            return self

        def forward(self, x):
            seen.append(pd.DataFrame(x.cpu().numpy()))
            return x[:, :1] * 0 + torch.arange(len(x), device=x.device)[:, None]

    real_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, dtype=None, device=None: real_tensor(data, dtype=dtype))
    monkeypatch.setattr(train_module, "CoxResNet", Recorder)
    monkeypatch.setattr(train_module, "train_cox_resnet_fullbatch",
                        lambda model, features, *a, **k: seen.append(pd.DataFrame(features.cpu().numpy())))
    md = build_md(raw)
    md.cv = KFold(3)
    md.train_cox_resnet()
    return seen


def relabel(raw):
    """Same patients, completely different outcomes."""
    out = raw.copy()
    out["efs"] = 1 - out["efs"]
    out["efs_time"] = out["efs_time"].to_numpy()[::-1] * 1.7
    return out


def changed_columns(before, after):
    assert len(before) == len(after) > 0
    changed = set()
    for a, b in zip(before, after):
        assert list(a.columns) == list(b.columns)
        for col in a.columns:
            if pd.api.types.is_numeric_dtype(a[col]):
                same = np.allclose(a[col], b[col], atol=1e-3, equal_nan=True)
            else:
                same = (a[col].astype(str).to_numpy() == b[col].astype(str).to_numpy()).all()
            if not same:
                changed.add(col)
    return changed


@pytest.mark.parametrize("library,target,is_classifier", CASES)
def test_tree_inputs_have_no_label_columns(monkeypatch, raw, library, target, is_classifier):
    for X in record_tree_inputs(monkeypatch, raw, library, target, is_classifier):
        leaked = [c for c in X.columns if c in LABEL_DERIVED or "efs" in c.lower()]
        assert not leaked, f"label-derived columns reached the model: {leaked}"


@pytest.mark.parametrize("library,target,is_classifier", CASES)
def test_tree_inputs_do_not_depend_on_labels(monkeypatch, raw, library, target, is_classifier):
    before = record_tree_inputs(monkeypatch, raw, library, target, is_classifier)
    after = record_tree_inputs(monkeypatch, relabel(raw), library, target, is_classifier)
    changed = changed_columns(before, after)
    assert not changed, f"features changed when only efs/efs_time changed: {changed}"


def test_cox_inputs_do_not_depend_on_labels(monkeypatch):
    raw = make_raw()
    before = record_cox_inputs(monkeypatch, raw)
    after = record_cox_inputs(monkeypatch, relabel(raw))
    changed = changed_columns(before, after)
    assert not changed, f"CoxResNet input columns changed when only efs/efs_time changed: {changed}"
