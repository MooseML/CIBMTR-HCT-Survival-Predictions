import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NUM_COLS = [
    "hla_high_res_8", "hla_low_res_8", "hla_high_res_6", "hla_low_res_6", "hla_high_res_10",
    "hla_low_res_10", "hla_match_dqb1_high", "hla_match_dqb1_low", "hla_match_drb1_high",
    "hla_match_drb1_low", "hla_nmdp_6", "year_hct", "hla_match_a_high", "hla_match_a_low",
    "hla_match_b_high", "hla_match_b_low", "hla_match_c_high", "hla_match_c_low", "donor_age",
    "age_at_hct", "comorbidity_score", "karnofsky_score",
]


def make_raw(n=240, seed=0):
    """Synthetic frame with the competition's raw schema (a subset of the categoricals)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ID": np.arange(n)})
    for col in NUM_COLS:
        df[col] = rng.normal(50, 10, n)
    df.loc[rng.random(n) < 0.1, "donor_age"] = np.nan
    df["dri_score"] = rng.choice(["Low", "Intermediate", "High", None], n)
    df["graft_type"] = rng.choice(["Bone marrow", "Peripheral blood"], n)
    df["race_group"] = rng.choice(["Asian", "White", "More than one race"], n)
    df["efs"] = rng.integers(0, 2, n).astype(float)
    df["efs_time"] = np.where(df["efs"] == 1, rng.gamma(4, 1.5, n), 20 + rng.gamma(4, 6, n))
    return df


def build_md(raw, n_splits=3):
    """Build the training object the way the notebook does."""
    from src.train import MD

    return MD("#117A65", raw, n_splits=n_splits)


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """FE writes to a relative transformers/ directory; keep the committed one untouched."""
    monkeypatch.chdir(tmp_path)
