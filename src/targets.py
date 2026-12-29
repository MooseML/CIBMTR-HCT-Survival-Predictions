import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from lifelines import KaplanMeierFitter, NelsonAalenFitter
from src.metric import score

# Direction of each target: +1 if larger means higher risk, -1 if larger means longer survival.
# Used only to orient a single model's predictions before scoring; stored predictions keep their raw sign.
RISK_SIGN = {'efs': 1, 'log_efs_time': -1, 'km_survival_prob': 1, 'na_cum_hazard': -1,
             'neg_exp_na_cum_hazard': 1, 'ranked_efs_time': -1}


class Targets:
    def __init__(self, data, n_splits=5):
        """
        Target generation with EFS-time ranking, Kaplan-Meier survival probabilities,
        and Nelson-Aalen cumulative hazard.
        """
        self.data = data.copy()
        self.n_splits = n_splits

    def fit(self, df):
        """Learn the curves and time distribution from these rows only (the training rows of a fold)"""
        times = df['efs_time'].to_numpy(dtype=float)
        self.kmf = KaplanMeierFitter().fit(times, df['efs'])
        self.naf = NelsonAalenFitter().fit(times, df['efs'])
        km = self.kmf.survival_function_at_times(times).values
        self.km_min, self.km_max = km.min(), km.max()
        self.sorted_times = np.sort(times)
        return self

    def transform(self, df):
        """Evaluate the fitted curves at each row's efs_time"""
        times = df['efs_time'].to_numpy(dtype=float)
        out = pd.DataFrame(index=df.index)

        # 1. log EFS time (needs no fitting)
        out['log_efs_time'] = np.log1p(times)

        # 2. Kaplan-Meier survival probability, normalized with the training range
        km = self.kmf.survival_function_at_times(times).values
        out['km_survival_prob'] = (km - self.km_min) / (self.km_max - self.km_min)

        # 3. Nelson-Aalen cumulative hazard and its negative exponent
        out['na_cum_hazard'] = self.naf.cumulative_hazard_at_times(times).values
        out['neg_exp_na_cum_hazard'] = np.exp(-out['na_cum_hazard'])

        # 4. percentile rank among the training times (fit-and-apply form of rank(pct=True))
        out['ranked_efs_time'] = np.searchsorted(self.sorted_times, times, side='right') / len(self.sorted_times)
        return out

    def get_stratified_cv(self):
        """Creates Stratified KFold CV Splits based on efs & race_group"""
        strat_col = self.data['race_group'].astype(str).str.strip() + "_" + self.data['efs'].astype(str).str.strip()
        cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        return cv, strat_col

    def validate_model(self, preds, title):
        """Validate model predictions using Concordance Index"""
        y_true = self.data[['ID', 'efs', 'efs_time', 'race_group']].copy()
        y_pred = pd.DataFrame({'ID': self.data['ID'], 'prediction': preds})
        c_index = score(y_true, y_pred, 'ID')
        print(f'Stratified C-Index for {title}: {c_index:.4f}')
