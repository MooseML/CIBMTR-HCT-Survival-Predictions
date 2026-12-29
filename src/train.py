from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from src.eda import EDA
from src.targets import Targets, RISK_SIGN
from src.metric import score
from src.config import CFG
from src.models import CoxResNet, CoxPHLoss, train_cox_resnet_fullbatch
from src.feature_engineering import FE
from sklearn.metrics import roc_auc_score, log_loss

SEED = 42


@dataclass
class FoldModel:
    """A fold's model together with the feature engineering fitted on the same training rows"""
    model: Any
    fe: FE
    model_type: str


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _on_available_device(params):
    """CFG targets a CUDA machine; without one, run the same parameters on CPU"""
    params = dict(params)
    if params.get('device') in ('gpu', 'cuda') and not torch.cuda.is_available():
        params['device'] = 'cpu'
    return params


def _for_library(X, model_type, cat_cols):
    """Library-specific input format, shared by training, validation and test rows"""
    if model_type == "CatBoost":
        X = X.copy()
        X[cat_cols] = X[cat_cols].astype(str)
    return X


def _predict(model, X, model_type, is_classifier):
    """Probability of an event (classifiers) or predicted target (regressors)"""
    if model_type == "LightGBM" and is_classifier:
        # LightGBM classifier: use raw scores and convert to probability
        return 1 / (1 + np.exp(-model.predict(X, raw_score=True)))
    if is_classifier:
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


class MD:
    def __init__(self, color, data, n_splits):
        """data: the raw competition training frame. All fitting happens inside the CV folds."""
        self.data = data.reset_index(drop=True)
        self.eda = EDA(color, self.data)
        self.targets = Targets(self.data, n_splits)
        self.cv, self.strat_col = self.targets.get_stratified_cv()

    def _fold_score(self, val_idx, risk):
        """Competition metric on one fold; risk must be oriented so that larger = riskier"""
        truth = self.data.iloc[val_idx][['ID', 'efs', 'efs_time', 'race_group']].reset_index(drop=True)
        return score(truth, pd.DataFrame({'ID': truth['ID'], 'prediction': risk}), 'ID')

    def train_tree_model(self, model_type, params, target, is_classifier, title):
        """
        Train tree-based models (XGBoost, LightGBM, CatBoost, HistGBM) with stratified CV.

        No eval_set is passed: with one, CatBoost would keep the iteration that scores best on the
        very fold being evaluated. Every model uses its full configured number of trees.
        """
        params = _on_available_device(params)
        oof_preds = np.zeros(len(self.data))
        models, fold_scores, auc_scores, logloss_scores = [], [], [], []

        for fold, (tr_idx, val_idx) in enumerate(self.cv.split(self.data, self.strat_col)):
            print(f"\nFold {fold + 1}")
            train_rows, val_rows = self.data.iloc[tr_idx], self.data.iloc[val_idx]

            # everything learned from data is learned from the training rows
            fe = FE().fit(train_rows, "tree")
            X_train, X_val = fe.transform(train_rows), fe.transform(val_rows)
            if is_classifier:
                y_train, sample_weights = train_rows[target].astype(int), None
            else:
                y_train = self.targets.fit(train_rows).transform(train_rows)[target]
                # sample weights to emphasize when events happen
                sample_weights = np.where(train_rows['efs'] == 1, 0.6, 0.4)

            # small noise on the numerical training columns as regularization (never on validation or test)
            rng = np.random.default_rng(SEED + fold)
            X_train[fe.num_cols] += rng.normal(0, 1e-5, X_train[fe.num_cols].shape).astype(np.float32)

            X_train = _for_library(X_train, model_type, fe.feature_cat)
            X_val = _for_library(X_val, model_type, fe.feature_cat)

            if model_type == "CatBoost":
                cls = CatBoostClassifier if is_classifier else CatBoostRegressor
                model = cls(**params, cat_features=fe.feature_cat, verbose=0)
            elif model_type == "XGBoost":
                cls = XGBClassifier if is_classifier else XGBRegressor
                model = cls(**{**params, "enable_categorical": True})
            elif model_type == "LightGBM":
                model = LGBMClassifier(**params) if is_classifier else LGBMRegressor(**params)
            elif model_type == "HistGBM":
                model = (HistGradientBoostingClassifier(**params) if is_classifier else HistGradientBoostingRegressor(**params))
            else:
                raise ValueError(f"unknown model_type: {model_type}")
            model.fit(X_train, y_train, sample_weight=sample_weights)

            val_preds = _predict(model, X_val, model_type, is_classifier)
            oof_preds[val_idx] = val_preds
            models.append(FoldModel(model, fe, model_type))

            fold_score = self._fold_score(val_idx, RISK_SIGN[target] * val_preds)
            fold_scores.append(fold_score)
            if is_classifier:
                auc_scores.append(roc_auc_score(val_rows[target], val_preds))
                logloss_scores.append(log_loss(val_rows[target], val_preds))
                print(f"Fold {fold + 1} ROC AUC: {auc_scores[-1]:.4f}, Log Loss: {logloss_scores[-1]:.4f}")
            print(f"Fold {fold + 1} Stratified C-Index: {fold_score:.4f}")

        # plot CV scores
        if is_classifier:
            self.eda.plot_roc_auc_logloss(auc_scores, logloss_scores, title=title)
        self.eda.plot_cv(fold_scores, title=title)

        return models, oof_preds

    def infer_tree_model(self, data, models, is_classifier):
        """Average the fold models, each fed the raw test rows through its own feature engineering"""
        preds = []
        for fold_model in models:
            X_test = _for_library(fold_model.fe.transform(data), fold_model.model_type, fold_model.fe.feature_cat)
            preds.append(_predict(fold_model.model, X_test, fold_model.model_type, is_classifier))
        return np.mean(preds, axis=0)

    def train_cox_resnet(self, device=None):
        """Train CoxResNet with stratified CV using race & efs, return OOF predictions"""
        device = device or default_device()
        oof_preds = np.zeros(len(self.data))
        models, fold_scores = [], []

        def to_tensor(values):
            return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

        for fold, (train_idx, val_idx) in enumerate(self.cv.split(self.data, self.strat_col)):
            print(f"Training Fold {fold + 1}")
            torch.manual_seed(SEED + fold)
            train_rows, val_rows = self.data.iloc[train_idx], self.data.iloc[val_idx]

            fe = FE().fit(train_rows, "coxresnet")
            X_train, X_val = fe.transform(train_rows), fe.transform(val_rows)
            sample_weights = np.where(train_rows['efs'] == 1, 0.6, 0.4)

            # init model
            model = CoxResNet(input_size=X_train.shape[1], hidden_size=4096, dropout=0.05).to(device)
            optimizer = torch.optim.RAdam(model.parameters(), lr=CFG.cox_resnet_params['learning_rate'])

            # train the model
            train_cox_resnet_fullbatch(model, to_tensor(X_train), to_tensor(np.log1p(train_rows['efs_time'])),
                                       to_tensor(train_rows['efs']), optimizer, CoxPHLoss(),
                                       epochs=CFG.cox_resnet_params['epochs'], device=device,
                                       sample_weights=to_tensor(sample_weights))

            model.eval()
            with torch.no_grad():
                oof_preds[val_idx] = model(to_tensor(X_val)).cpu().numpy().squeeze()
            models.append(FoldModel(model, fe, "CoxResNet"))

            # the network outputs a log hazard, so larger is already riskier
            fold_scores.append(self._fold_score(val_idx, oof_preds[val_idx]))
            print(f"Fold {fold + 1} Stratified C-Index: {fold_scores[-1]:.4f}")

        self.eda.plot_cv(fold_scores, title="CoxResNet CV Results")
        return models, oof_preds

    def infer_cox_resnet(self, models, test_data, device=None):
        """Average the fold models, each fed the raw test rows through its own feature engineering"""
        device = device or default_device()
        preds = []
        for fold_model in models:
            X_test = fold_model.fe.transform(test_data)
            fold_model.model.eval()
            with torch.no_grad():
                out = fold_model.model(torch.tensor(X_test.to_numpy(), dtype=torch.float32, device=device))
            preds.append(out.cpu().numpy().reshape(-1))
        return np.mean(preds, axis=0)


def train_and_predict(md, model_configs, test_data):
    """Train every config with CV and predict the raw test frame with the averaged fold models"""
    models, oof_preds, test_preds = [], [], []

    for config in model_configs:
        if config["model_type"] == "CoxResNet":
            trained_models, oof_pred = md.train_cox_resnet()
            test_pred = md.infer_cox_resnet(trained_models, test_data)
        else:
            if "params" not in config:
                raise ValueError(f"missing params in model config: {config}")
            trained_models, oof_pred = md.train_tree_model(**config)
            test_pred = md.infer_tree_model(test_data, trained_models, config["is_classifier"])

        models.append(trained_models)
        oof_preds.append(oof_pred)
        test_preds.append(test_pred)

    return models, oof_preds, test_preds
