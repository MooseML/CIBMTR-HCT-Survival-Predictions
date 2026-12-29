import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# never model inputs: the identifier and the two label columns
NON_FEATURES = ['ID', 'efs', 'efs_time']


class FE:
    """
    Feature engineering with a fit/transform split.

    CV fits one FE per fold on that fold's training rows and keeps it with the fold's model, so
    validation and test rows go through the same transform. feature_engineering_pipeline() is the
    full-data fit whose artifacts are saved in transformer_directory; CV never reads those.
    """

    ENCODER_FILES = {'tree': 'ordinal_encoder.pkl', 'coxresnet': 'onehot_encoder.pkl'}

    def __init__(self, batch_size=32768, transformer_directory="transformers/"):
        self.batch_size = batch_size
        self.transformer_directory = Path(transformer_directory)

    def add_derived_features(self, df):
        df['age_karnofsky'] = df['age_at_hct'] * df['karnofsky_score']
        df['donor_recipient_age_diff'] = abs(df['donor_age'] - df['age_at_hct'])
        df['age_comorbidity'] = df['age_at_hct'] * df['comorbidity_score']
        df['donor_age_comorbidity'] = df['donor_age'] * df['comorbidity_score']
        return df

    def _numeric(self, df):
        return df[self.num_cols].fillna(self.medians).astype(np.float32)

    def _categorical(self, df):
        return df[self.feature_cat].fillna('Unknown').astype(str)

    def fit(self, df, model_type='tree'):
        """Learn medians, categories and (CoxResNet) scaling from these rows only"""
        if model_type not in self.ENCODER_FILES:
            raise ValueError(f"unknown model_type: {model_type}")
        self.model_type = model_type
        # race_group is a feature for the trees; CoxResNet has never used it as one
        excluded = NON_FEATURES + (['race_group'] if model_type == 'coxresnet' else [])
        self.columns = [col for col in df.columns if col not in excluded]
        self.feature_cat = [col for col in self.columns if not pd.api.types.is_numeric_dtype(df[col])]
        self.num_cols = [col for col in self.columns if col not in self.feature_cat]
        self.medians = df[self.num_cols].median()

        if model_type == 'tree':
            self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            self.scaler = StandardScaler().fit(self._numeric(df))
        self.encoder.fit(self._categorical(df))
        return self

    def transform(self, df):
        """Apply the fitted transforms. Never looks at statistics of df itself."""
        missing = [col for col in self.columns if col not in df.columns]
        if missing:
            raise ValueError(f"input is missing features the model was trained on: {missing}")

        num, cat = self._numeric(df), self._categorical(df)
        if self.model_type == 'tree':
            X = num.copy()
            codes = self.encoder.transform(cat).astype(int)
            for i, col in enumerate(self.feature_cat):
                # fixed category list, so a code means the same thing in every frame;
                # a category unseen in fit (-1) becomes missing
                X[col] = pd.Categorical(codes[:, i], categories=range(len(self.encoder.categories_[i])))
            return X[self.columns]

        # the one-hot columns replace the raw categoricals
        X = pd.DataFrame(self.scaler.transform(num), columns=self.num_cols, index=df.index)
        onehot = pd.DataFrame(self.encoder.transform(cat), index=df.index,
                              columns=self.encoder.get_feature_names_out(self.feature_cat))
        return pd.concat([X, onehot], axis=1).astype(np.float32)

    def _save(self):
        self.transformer_directory.mkdir(parents=True, exist_ok=True)
        artifacts = {self.ENCODER_FILES[self.model_type]: self.encoder,
                     f'columns_{self.model_type}.pkl': {'columns': self.columns, 'feature_cat': self.feature_cat,
                                                        'num_cols': self.num_cols, 'medians': self.medians}}
        if self.model_type == 'coxresnet':
            artifacts['scaler.pkl'] = self.scaler
        for name, obj in artifacts.items():
            with open(self.transformer_directory / name, "wb") as f:
                pickle.dump(obj, f)

    def _load(self, model_type):
        def read(name):
            with open(self.transformer_directory / name, "rb") as f:
                return pickle.load(f)

        self.model_type = model_type
        self.encoder = read(self.ENCODER_FILES[model_type])
        for key, value in read(f'columns_{model_type}.pkl').items():
            setattr(self, key, value)
        if model_type == 'coxresnet':
            self.scaler = read('scaler.pkl')

    def feature_engineering_pipeline(self, data, model_type='tree', train=True):
        """
        Full-data version: train=True fits on every row and saves the artifacts, train=False loads them.
        For exploration, or for a model refitted on all rows. Not for cross-validation.
        """
        df = pd.read_csv(data) if isinstance(data, str) else data.copy()
        if train:
            self.fit(df, model_type)
            self._save()
        else:
            self._load(model_type)
        return {'X': self.transform(df), 'efs': df.get('efs'), 'efs_time': df.get('efs_time'), 'ID': df['ID'],
                'race_group': df['race_group'], 'feature_cat': self.feature_cat}
