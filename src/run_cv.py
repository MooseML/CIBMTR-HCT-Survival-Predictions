"""
Run the 5-fold CV behind the README's results table.

    python -m src.run_cv --config "HistGBM | efs"     # one configuration (repeatable, order-independent)
    python -m src.run_cv --all                        # every configuration
    python -m src.run_cv --ensemble                   # blend scores, needs every configuration's OOF
    python -m src.run_cv --table                      # rebuild results/cv_scores.csv

Per-configuration scores go to results/cv/, out-of-fold predictions to results/oof/ (not committed).
"""
import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.config import CFG
from src.data import ensure_data
from src.metric import score
from src.targets import RISK_SIGN

RESULTS = Path(CFG.base_directory) / 'results'

# same order as the notebook; ensemble.py addresses the OOF predictions by position
TREE_CONFIGS = [
    ('CatBoost', 'efs', CFG.ctb_class_params), ('XGBoost', 'efs', CFG.xgb_class_params),
    ('LightGBM', 'efs', CFG.lgb_class_params), ('HistGBM', 'efs', CFG.hist_class_params),
    ('CatBoost', 'log_efs_time', CFG.cat_reg_params), ('LightGBM', 'log_efs_time', CFG.lgb_reg_params),
    ('HistGBM', 'log_efs_time', CFG.hist_reg_log_EFSTime_params),
    ('CatBoost', 'km_survival_prob', CFG.cat_reg_params), ('LightGBM', 'km_survival_prob', CFG.lgb_reg_params),
    ('HistGBM', 'km_survival_prob', CFG.hist_reg_KMSurv_params),
    ('CatBoost', 'na_cum_hazard', CFG.cat_reg_params), ('LightGBM', 'na_cum_hazard', CFG.lgb_reg_params),
    ('HistGBM', 'na_cum_hazard', CFG.hist_reg_NACumHaz_params),
    ('CatBoost', 'ranked_efs_time', CFG.cat_reg_params), ('LightGBM', 'ranked_efs_time', CFG.lgb_reg_params),
    ('HistGBM', 'ranked_efs_time', CFG.hist_reg_log_EFSTime_params),
]
COX = 'CoxResNet | cox'
NAMES = [f'{lib} | {target}' for lib, target, _ in TREE_CONFIGS] + [COX]


def file_stem(name):
    return name.replace(' | ', '_').replace(' ', '_')


def score_rows(data, rows, risk):
    truth = data.iloc[rows][['ID', 'efs', 'efs_time', 'race_group']].reset_index(drop=True)
    return score(truth, pd.DataFrame({'ID': truth['ID'], 'prediction': np.asarray(risk)}), 'ID')


def save(name, fold_scores, **extra):
    (RESULTS / 'cv').mkdir(parents=True, exist_ok=True)
    result = {'config': name, 'mean': float(np.mean(fold_scores)), 'std': float(np.std(fold_scores)),
              'folds': [float(s) for s in fold_scores], **extra}
    (RESULTS / 'cv' / f'{file_stem(name)}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(f"{name}: {result['mean']:.4f} +/- {result['std']:.4f}")


def run_config(name, threads=None, device=None):
    from src.train import MD

    data = pd.read_csv(CFG.train_path)
    md = MD(CFG.color, data, n_splits=CFG.n_splits)
    start = time.time()
    if name == COX:
        sign = 1
        _, oof = md.train_cox_resnet(device=device)
        used = ['torch']
    else:
        library, target, params = TREE_CONFIGS[NAMES.index(name)]
        params, sign = dict(params), RISK_SIGN[target]
        if threads:  # speed only
            key = {'CatBoost': 'thread_count', 'XGBoost': 'nthread', 'LightGBM': 'n_jobs'}.get(library)
            params.update({key: threads} if key else {})
        _, oof = md.train_tree_model(library, params, target, target == 'efs', name)
        used = [{'HistGBM': 'scikit-learn'}.get(library, library.lower())]
    (RESULTS / 'oof').mkdir(parents=True, exist_ok=True)
    np.save(RESULTS / 'oof' / f'{file_stem(name)}.npy', oof)
    folds = [score_rows(data, val, sign * oof[val]) for _, val in md.cv.split(data, md.strat_col)]
    save(name, folds, seconds=round(time.time() - start), python=platform.python_version(),
         versions={p: version(p) for p in used}, device=device or 'default')


def _tune_and_blend(tune_rows, score_sets, n_trials):
    """Tune the notebook's Optuna blend on tune_rows, then score it on each set of rows"""
    import contextlib
    import io

    import optuna

    from src.ensemble import ensemble_objective, model_merge

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = pd.read_csv(CFG.train_path)
    tree = [np.load(RESULTS / 'oof' / f'{file_stem(n)}.npy') for n in NAMES[:-1]]
    cox = np.load(RESULTS / 'oof' / f'{file_stem(COX)}.npy')
    truth = {c: data[c].iloc[tune_rows].reset_index(drop=True) for c in ('ID', 'efs', 'efs_time', 'race_group')}
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    scores = []
    with contextlib.redirect_stdout(io.StringIO()):
        study.optimize(lambda t: ensemble_objective(t, [p[tune_rows] for p in tree], cox[tune_rows], truth), n_trials=n_trials)
        for rows in score_sets:
            p = [t[rows] for t in tree]
            risk = model_merge(p[4:7], p[7:10], p[10:13], p[13:16], cox[rows], p[:4], study.best_params)
            scores.append(score_rows(data, rows, risk))
    return scores


def run_ensemble(n_trials, jobs):
    """
    Score the blend two ways: weights tuned and scored on the same OOF rows (what optimize_merge_params
    prints), and weights tuned on four folds and scored on the fifth.
    """
    from joblib import Parallel, delayed

    from src.targets import Targets

    data = pd.read_csv(CFG.train_path)
    cv, strat = Targets(data, CFG.n_splits).get_stratified_cv()
    splits = list(cv.split(data, strat))
    tasks = [(np.arange(len(data)), [val for _, val in splits])] + [(tr, [val]) for tr, val in splits]
    results = Parallel(n_jobs=jobs)(delayed(_tune_and_blend)(tr, sets, n_trials) for tr, sets in tasks)
    save('Ensemble | weights tuned on the scored rows', results[0], n_trials=n_trials)
    save('Ensemble | weights tuned on other folds', [r[0] for r in results[1:]], n_trials=n_trials)


def write_table():
    rows = [json.loads(p.read_text()) for p in (RESULTS / 'cv').glob('*.json')]
    order = {n: i for i, n in enumerate(NAMES)}
    rows.sort(key=lambda r: (order.get(r['config'], len(order)), r['config']))
    table = pd.DataFrame([{'config': r['config'], 'mean': r['mean'], 'std': r['std'],
                           **{f'fold{i + 1}': s for i, s in enumerate(r['folds'])}} for r in rows])
    table.round(4).to_csv(RESULTS / 'cv_scores.csv', index=False)
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    matplotlib.use('Agg')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', choices=NAMES)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--ensemble', action='store_true')
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--device', help='torch device for CoxResNet (default: cuda if available, else cpu)')
    parser.add_argument('--trials', type=int, default=300)
    parser.add_argument('--jobs', type=int, default=1, help='parallel processes for --ensemble')
    args = parser.parse_args()
    if args.config or args.all or args.ensemble:
        ensure_data()
    for config in ([args.config] if args.config else NAMES if args.all else []):
        run_config(config, args.threads, args.device)
    if args.ensemble:
        run_ensemble(args.trials, args.jobs)
    if args.table or args.all:
        write_table()
