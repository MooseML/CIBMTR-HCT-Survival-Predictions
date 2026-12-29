"""
Fetch the competition data into data/. It is not committed: the competition rules prohibit redistributing it.

    python -m src.data
"""
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from src.config import CFG

COMPETITION = 'equity-post-HCT-survival-predictions'
URL = f'https://www.kaggle.com/competitions/{COMPETITION}'


def ensure_data():
    """Download whichever competition files are missing, using the kaggle command line tool"""
    paths = [Path(p) for p in (CFG.train_path, CFG.test_path, CFG.subm_path, CFG.dict_path)]
    missing = [p for p in paths if not p.exists()]
    if not missing:
        return
    if CFG.use_kaggle:
        raise FileNotFoundError(f"{missing[0]} not found: add the competition to the notebook's inputs")

    help_text = (f"Accept the competition rules at {URL}/rules and set up a Kaggle API token, then try again. "
                 f"Or download the files from {URL}/data and put them in {missing[0].parent}")
    if shutil.which('kaggle') is None:
        raise RuntimeError(f"The kaggle command line tool is not installed (pip install kaggle). {help_text}")
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(['kaggle', 'competitions', 'download', '-c', COMPETITION, '-p', tmp],
                                capture_output=True, text=True)
        archive = Path(tmp) / f'{COMPETITION}.zip'
        if not archive.exists():
            raise RuntimeError(f"Kaggle download failed: {(result.stderr or result.stdout).strip()}\n{help_text}")
        with zipfile.ZipFile(archive) as z:
            for path in missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(path.name))
    print(f"Downloaded {', '.join(p.name for p in missing)} to {missing[0].parent}")


if __name__ == '__main__':
    ensure_data()
