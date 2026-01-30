"""Optuna hyperparameter optimization for failure prediction models."""

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Tuple, Optional, Callable, Any


def create_rf_objective(X, y, n_splits: int = 5):
    """Create Optuna objective function for Random Forest."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 5, 30),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'class_weight': trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample']),
            'n_jobs': -1,
            'random_state': 42
        }

        model = RandomForestClassifier(**params)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1')

        return scores.mean()

    return objective


def create_xgb_objective(X, y, n_splits: int = 5):
    """Create Optuna objective function for XGBoost."""
    n_neg = np.sum(y == 0)
    n_pos = np.sum(y == 1)
    scale_pos_weight = n_neg / max(n_pos, 1)

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'scale_pos_weight': scale_pos_weight,
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_jobs': -1,
            'random_state': 42,
            'use_label_encoder': False
        }

        model = xgb.XGBClassifier(**params)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Use pruning callback
        pruning_callback = optuna.integration.XGBoostPruningCallback(trial, 'validation_0-auc')

        scores = []
        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[pruning_callback],
                verbose=False
            )

            y_pred = model.predict(X_val)
            from sklearn.metrics import f1_score
            scores.append(f1_score(y_val, y_pred, zero_division=0))

        return np.mean(scores)

    return objective


def create_lgbm_objective(X, y, n_splits: int = 5):
    """Create Optuna objective function for LightGBM."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'num_leaves': trial.suggest_int('num_leaves', 10, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'is_unbalance': True,
            'objective': 'binary',
            'metric': 'auc',
            'n_jobs': -1,
            'random_state': 42,
            'verbosity': -1
        }

        model = lgb.LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        pruning_callback = optuna.integration.LightGBMPruningCallback(trial, 'auc')

        scores = []
        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[pruning_callback, lgb.log_evaluation(period=0)],
            )

            y_pred = model.predict(X_val)
            from sklearn.metrics import f1_score
            scores.append(f1_score(y_val, y_pred, zero_division=0))

        return np.mean(scores)

    return objective


class OptunaOptimizer:
    """Optuna hyperparameter optimizer for failure prediction models.

    Supports:
    - Random Forest, XGBoost, LightGBM
    - Early pruning
    - Study persistence
    - Multi-objective optimization
    """

    def __init__(
        self,
        model_type: str = 'xgboost',
        n_trials: int = 100,
        n_splits: int = 5,
        timeout: int = None,
        study_name: str = None,
        storage: str = None
    ):
        """Initialize optimizer.

        Args:
            model_type: 'rf', 'xgboost', or 'lightgbm'
            n_trials: Number of optimization trials
            n_splits: CV folds
            timeout: Maximum time in seconds
            study_name: Name for study persistence
            storage: Database URL for persistence (e.g., 'sqlite:///study.db')
        """
        self.model_type = model_type
        self.n_trials = n_trials
        self.n_splits = n_splits
        self.timeout = timeout
        self.study_name = study_name or f'{model_type}_study'
        self.storage = storage

        self.study_ = None
        self.best_params_ = None
        self.best_score_ = None
        self.optimization_history_ = None

    def optimize(
        self,
        X,
        y,
        direction: str = 'maximize'
    ) -> Dict:
        """Run hyperparameter optimization.

        Args:
            X: Features
            y: Labels
            direction: 'maximize' for F1/AUC, 'minimize' for loss

        Returns:
            Dictionary with best params and results
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Create objective function
        if self.model_type == 'rf':
            objective = create_rf_objective(X_arr, y_arr, self.n_splits)
        elif self.model_type == 'xgboost':
            objective = create_xgb_objective(X_arr, y_arr, self.n_splits)
        elif self.model_type == 'lightgbm':
            objective = create_lgbm_objective(X_arr, y_arr, self.n_splits)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Create sampler and pruner
        sampler = TPESampler(seed=42)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)

        # Create or load study
        self.study_ = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction=direction,
            sampler=sampler,
            pruner=pruner,
            load_if_exists=True
        )

        # Optimize
        self.study_.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True
        )

        self.best_params_ = self.study_.best_params
        self.best_score_ = self.study_.best_value

        # Extract history
        self.optimization_history_ = pd.DataFrame([
            {
                'trial': t.number,
                'value': t.value,
                'state': str(t.state),
                **t.params
            }
            for t in self.study_.trials
        ])

        return {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'n_trials': len(self.study_.trials),
            'n_pruned': len([t for t in self.study_.trials if t.state == optuna.trial.TrialState.PRUNED])
        }

    def get_best_model(self, X, y):
        """Get trained model with best hyperparameters."""
        if self.best_params_ is None:
            raise ValueError("Run optimize() first")

        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        if self.model_type == 'rf':
            model = RandomForestClassifier(**self.best_params_, n_jobs=-1, random_state=42)
        elif self.model_type == 'xgboost':
            n_neg = np.sum(y_arr == 0)
            n_pos = np.sum(y_arr == 1)
            model = xgb.XGBClassifier(
                **self.best_params_,
                scale_pos_weight=n_neg / max(n_pos, 1),
                n_jobs=-1,
                random_state=42,
                use_label_encoder=False
            )
        elif self.model_type == 'lightgbm':
            model = lgb.LGBMClassifier(**self.best_params_, n_jobs=-1, random_state=42, verbosity=-1)

        model.fit(X_arr, y_arr)
        return model

    def plot_optimization_history(self, output_path: str = None):
        """Plot optimization history."""
        import matplotlib.pyplot as plt

        if self.study_ is None:
            raise ValueError("Run optimize() first")

        fig = optuna.visualization.matplotlib.plot_optimization_history(self.study_)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()
        return fig

    def plot_param_importances(self, output_path: str = None):
        """Plot parameter importance."""
        import matplotlib.pyplot as plt

        if self.study_ is None:
            raise ValueError("Run optimize() first")

        fig = optuna.visualization.matplotlib.plot_param_importances(self.study_)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()
        return fig

    def save(self, filepath: str):
        """Save optimization results."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model_type': self.model_type,
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'optimization_history': self.optimization_history_,
            'n_trials': self.n_trials,
            'n_splits': self.n_splits
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'OptunaOptimizer':
        """Load optimization results."""
        data = joblib.load(filepath)
        instance = cls(
            model_type=data['model_type'],
            n_trials=data['n_trials'],
            n_splits=data['n_splits']
        )
        instance.best_params_ = data['best_params']
        instance.best_score_ = data['best_score']
        instance.optimization_history_ = data['optimization_history']
        return instance


def quick_optimize(
    X,
    y,
    model_type: str = 'xgboost',
    n_trials: int = 50
) -> Tuple[Dict, Any]:
    """Quick hyperparameter optimization.

    Args:
        X: Features
        y: Labels
        model_type: 'rf', 'xgboost', or 'lightgbm'
        n_trials: Number of trials

    Returns:
        best_params, trained_model
    """
    optimizer = OptunaOptimizer(model_type=model_type, n_trials=n_trials)
    results = optimizer.optimize(X, y)
    model = optimizer.get_best_model(X, y)

    print(f"Best {model_type} params: {results['best_params']}")
    print(f"Best score: {results['best_score']:.4f}")

    return results['best_params'], model
