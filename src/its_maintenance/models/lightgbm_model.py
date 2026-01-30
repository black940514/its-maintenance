"""LightGBM model for failure prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt


class FailureLightGBM:
    """LightGBM classifier for failure prediction.

    Features:
    - is_unbalance/scale_pos_weight for imbalanced data
    - Early stopping with validation set
    - Feature importance extraction
    - Hyperparameter tuning with Optuna/GridSearch
    """

    DEFAULT_PARAMS = {
        'n_estimators': 200,
        'max_depth': -1,
        'num_leaves': 31,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'objective': 'binary',
        'metric': 'auc',
        'is_unbalance': True,
        'n_jobs': -1,
        'random_state': 42,
        'verbosity': -1
    }

    PARAM_GRID = {
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [5, 7, 10, -1],
        'num_leaves': [15, 31, 63],
        'n_estimators': [100, 200, 500],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }

    def __init__(self, scale_pos_weight: float = None, **kwargs):
        self.params = {**self.DEFAULT_PARAMS, **kwargs}
        self.scale_pos_weight = scale_pos_weight
        self.model = None

        self.feature_names_ = None
        self.feature_importance_ = None
        self.cv_results_ = None
        self.best_params_ = None
        self.training_metrics_ = None
        self.evals_result_ = None

    def fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        feature_names: list = None,
        early_stopping_rounds: int = 50,
        verbose: bool = False
    ):
        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]

        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Handle imbalance
        model_params = self.params.copy()
        if self.scale_pos_weight is not None:
            model_params['scale_pos_weight'] = self.scale_pos_weight
            model_params.pop('is_unbalance', None)

        self.model = lgb.LGBMClassifier(**model_params)

        # Prepare callbacks
        callbacks = []
        eval_set = [(X_arr, y_arr)]

        if X_val is not None and y_val is not None:
            X_val_arr = X_val.values if hasattr(X_val, 'values') else X_val
            y_val_arr = y_val.values if hasattr(y_val, 'values') else y_val
            eval_set.append((X_val_arr, y_val_arr))
            callbacks.append(lgb.early_stopping(early_stopping_rounds))

        if not verbose:
            callbacks.append(lgb.log_evaluation(period=0))

        self.model.fit(
            X_arr, y_arr,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None
        )

        self._extract_feature_importance()

        y_pred = self.model.predict(X_arr)
        y_prob = self.model.predict_proba(X_arr)[:, 1]

        self.training_metrics_ = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'best_iteration': self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') else None
        }

        return self

    def predict(self, X) -> np.ndarray:
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict(X_arr)

    def predict_proba(self, X) -> np.ndarray:
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict_proba(X_arr)

    def evaluate(self, X, y) -> Dict:
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1]

        return {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_arr, y_pred).tolist()
        }

    def cross_validate(self, X, y, n_splits: int = 5) -> Dict:
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_model = lgb.LGBMClassifier(**self.params)

        scores = {}
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            cv_scores = cross_val_score(cv_model, X_arr, y_arr, cv=cv, scoring=metric)
            scores[metric] = {
                'mean': cv_scores.mean(),
                'std': cv_scores.std(),
                'scores': cv_scores.tolist()
            }

        self.cv_results_ = scores
        return scores

    def grid_search(
        self,
        X,
        y,
        param_grid: dict = None,
        n_splits: int = 5,
        scoring: str = 'f1',
        verbose: int = 0
    ) -> Dict:
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        if param_grid is None:
            param_grid = self.PARAM_GRID

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        base_model = lgb.LGBMClassifier(
            objective='binary', metric='auc', is_unbalance=True,
            n_jobs=-1, random_state=42, verbosity=-1
        )

        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring=scoring,
            n_jobs=-1, verbose=verbose, return_train_score=True
        )

        grid_search.fit(X_arr, y_arr)

        self.best_params_ = grid_search.best_params_
        self.model = grid_search.best_estimator_

        if self.feature_names_:
            self._extract_feature_importance()

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': pd.DataFrame(grid_search.cv_results_)
        }

    def _extract_feature_importance(self):
        if self.model is None:
            return
        self.feature_importance_ = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

    def get_feature_importance(self, top_n: int = None) -> pd.DataFrame:
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted")
        return self.feature_importance_.head(top_n) if top_n else self.feature_importance_

    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'params': self.params,
            'scale_pos_weight': self.scale_pos_weight,
            'feature_names': self.feature_names_,
            'feature_importance': self.feature_importance_,
            'cv_results': self.cv_results_,
            'best_params': self.best_params_,
            'training_metrics': self.training_metrics_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FailureLightGBM':
        data = joblib.load(filepath)
        instance = cls(scale_pos_weight=data['scale_pos_weight'], **data['params'])
        instance.model = data['model']
        instance.feature_names_ = data['feature_names']
        instance.feature_importance_ = data['feature_importance']
        instance.cv_results_ = data['cv_results']
        instance.best_params_ = data['best_params']
        instance.training_metrics_ = data['training_metrics']
        return instance


def train_lightgbm(X_train, y_train, X_val=None, y_val=None, tune_hyperparams: bool = False, feature_names: list = None) -> Tuple[FailureLightGBM, Dict]:
    model = FailureLightGBM()

    if tune_hyperparams:
        results = model.grid_search(X_train, y_train)
        print(f"Best params: {results['best_params']}")

    model.fit(X_train, y_train, X_val, y_val, feature_names=feature_names)

    results = {
        'training_metrics': model.training_metrics_,
        'feature_importance': model.get_feature_importance(),
        'cv_results': model.cross_validate(X_train, y_train)
    }

    if X_val is not None:
        results['validation_metrics'] = model.evaluate(X_val, y_val)

    return model, results
