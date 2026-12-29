import subprocess
import zipfile

import pytest

from src import data
from src.config import CFG

NAMES = {"train_path": "train.csv", "test_path": "test.csv", "subm_path": "sample_submission.csv", "dict_path": "data_dictionary.csv"}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    for attr, name in NAMES.items():
        monkeypatch.setattr(CFG, attr, str(tmp_path / "data" / name))
    monkeypatch.setattr(data.shutil, "which", lambda _: "kaggle")
    return tmp_path / "data"


def test_downloads_missing_files_and_keeps_existing_ones(data_dir, monkeypatch):
    def fake_download(cmd, **kwargs):
        with zipfile.ZipFile(f"{cmd[-1]}/{data.COMPETITION}.zip", "w") as z:
            for name in NAMES.values():
                z.writestr(name, "downloaded")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(data.subprocess, "run", fake_download)
    data_dir.mkdir()
    (data_dir / "train.csv").write_text("already here")
    data.ensure_data()
    assert (data_dir / "train.csv").read_text() == "already here"
    assert (data_dir / "test.csv").read_text() == "downloaded"

    monkeypatch.setattr(data.subprocess, "run", lambda *a, **k: pytest.fail("downloaded again"))
    data.ensure_data()


def test_failed_download_points_to_the_rules(data_dir, monkeypatch):
    failed = subprocess.CompletedProcess([], 1, "", "403 Client Error: Forbidden")
    monkeypatch.setattr(data.subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(RuntimeError, match=r"403(.|\n)*rules"):
        data.ensure_data()
