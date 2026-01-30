"""Optuna-based hyperparameter tuning for failure prediction models."""

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from typing import Dict, Tuple, Optional, Callable, Any
import warnings
import logging

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Suppress Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')


class OptunaModelTuner:
    """Optuna-based hyperparameter tuner for failure prediction models.

    Optimizes for F1 score with focus on handling extreme class imbalance.
    """

    def __init__(
        self,
        model_type: str = 'lightgbm',
        n_trials: int = 100,
        cv_folds: int = 5,
        metric: str = 'f1',
        random_state: int = 42,
        timeout: int = None,
        n_jobs: int = -1
    ):
        """Initialize tuner.

        Args:
            model_type: 'random_forest', 'xgboost', 'lightgbm', 'catboost'
            n_trials: Number of Optuna trials
            cv_folds: Number of cross-validation folds
            metric: Optimization metric ('f1', 'recall', 'auc')
            random_state: Random seed
            timeout: Maximum tuning time in seconds
            n_jobs: Number of parallel jobs
        """
        self.model_type = model_type.lower()
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.metric = metric
        self.random_state = random_state
        self.timeout = timeout
        self.n_jobs = n_jobs

        self.best_params_ = None
        self.best_score_ = None
        self.best_model_ = None
        self.study_ = None
        self.cv_results_ = None

    def _get_param_space(self, trial: optuna.Trial) -> Dict:
        """Get parameter search space for each model type."""

        if self.model_type == 'random_forest':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'class_weight': trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample']),
                'random_state': self.random_state,
                'n_jobs': self.n_jobs
            }

        elif self.model_type == 'xgboost':
            # Calculate scale_pos_weight based on class imbalance
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0.0, 5.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1, 1000, log=True),
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'eval_metric': 'aucpr'  # Better for imbalanced data
            }

        elif self.model_type == 'lightgbm':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1, 1000, log=True),
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'verbose': -1
            }

        elif self.model_type == 'catboost':
            return {
                'iterations': trial.suggest_int('iterations', 100, 500),
                'depth': trial.suggest_int('depth', 4, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
                'border_count': trial.suggest_int('border_count', 32, 255),
                'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 10.0),
                'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1, 1000, log=True),
                'random_seed': self.random_state,
                'verbose': False,
                'allow_writing_files': False
            }

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _create_model(self, params: Dict) -> Any:
        """Create model instance with given parameters."""

        if self.model_type == 'random_forest':
            return RandomForestClassifier(**params)
        elif self.model_type == 'xgboost':
            return xgb.XGBClassifier(**params)
        elif self.model_type == 'lightgbm':
            return lgb.LGBMClassifier(**params)
        elif self.model_type == 'catboost':
            return CatBoostClassifier(**params)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _objective(self, trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
        """Optuna objective function."""

        params = self._get_param_space(trial)
        model = self._create_model(params)

        # Stratified K-Fold cross-validation
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)

        scores = []
        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Skip if no positive samples in validation
            if y_val.sum() == 0:
                continue

            try:
                model_clone = self._create_model(params)
                model_clone.fit(X_train, y_train)
                y_pred = model_clone.predict(X_val)
                y_proba = model_clone.predict_proba(X_val)[:, 1]

                if self.metric == 'f1':
                    score = f1_score(y_val, y_pred, zero_division=0)
                elif self.metric == 'recall':
                    score = recall_score(y_val, y_pred, zero_division=0)
                elif self.metric == 'auc':
                    score = roc_auc_score(y_val, y_proba)
                else:
                    score = f1_score(y_val, y_pred, zero_division=0)

                scores.append(score)
            except Exception as e:
                continue

        if len(scores) == 0:
            return 0.0

        return np.mean(scores)

    def tune(
        self,
        X: np.ndarray,
        y: np.ndarray,
        study_name: str = None,
        show_progress: bool = True
    ) -> Dict:
        """Run hyperparameter tuning.

        Args:
            X: Training features
            y: Training labels
            study_name: Name for the Optuna study
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with best parameters and score
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Create study
        sampler = TPESampler(seed=self.random_state)
        self.study_ = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            study_name=study_name or f'{self.model_type}_tuning'
        )

        # Optimize
        self.study_.optimize(
            lambda trial: self._objective(trial, X_arr, y_arr),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=show_progress,
            n_jobs=1  # Parallel trials can cause issues with some models
        )

        self.best_params_ = self.study_.best_params
        self.best_score_ = self.study_.best_value

        # Train final model with best params
        full_params = self._get_full_params(self.best_params_)
        self.best_model_ = self._create_model(full_params)
        self.best_model_.fit(X_arr, y_arr)

        # Store CV results
        self.cv_results_ = {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'n_trials': len(self.study_.trials),
            'metric': self.metric
        }

        return self.cv_results_

    def _get_full_params(self, tuned_params: Dict) -> Dict:
        """Get full parameter dict including non-tuned params."""

        base_params = {
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }

        if self.model_type == 'xgboost':
            base_params['eval_metric'] = 'aucpr'
        elif self.model_type == 'lightgbm':
            base_params['verbose'] = -1
        elif self.model_type == 'catboost':
            base_params = {
                'random_seed': self.random_state,
                'verbose': False,
                'allow_writing_files': False
            }

        return {**base_params, **tuned_params}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using best model."""
        if self.best_model_ is None:
            raise ValueError("Model not tuned yet. Call tune() first.")
        X_arr = X.values if hasattr(X, 'values') else X
        return self.best_model_.predict(X_arr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities using best model."""
        if self.best_model_ is None:
            raise ValueError("Model not tuned yet. Call tune() first.")
        X_arr = X.values if hasattr(X, 'values') else X
        return self.best_model_.predict_proba(X_arr)

    def get_feature_importance(self, feature_names: list = None) -> pd.DataFrame:
        """Get feature importance from best model."""
        if self.best_model_ is None:
            raise ValueError("Model not tuned yet. Call tune() first.")

        if hasattr(self.best_model_, 'feature_importances_'):
            importance = self.best_model_.feature_importances_
        else:
            raise ValueError(f"Model {self.model_type} doesn't support feature importance")

        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importance))]

        return pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

    def get_optimization_history(self) -> pd.DataFrame:
        """Get optimization history as DataFrame."""
        if self.study_ is None:
            raise ValueError("No study available. Call tune() first.")

        return self.study_.trials_dataframe()


def tune_failure_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_types: list = None,
    n_trials: int = 50,
    cv_folds: int = 5,
    metric: str = 'f1',
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[Any, Dict]:
    """Tune multiple model types and return the best one.

    Args:
        X_train: Training features
        y_train: Training labels
        model_types: List of model types to tune
        n_trials: Number of trials per model
        cv_folds: Number of CV folds
        metric: Optimization metric
        random_state: Random seed
        verbose: Whether to print progress

    Returns:
        Tuple of (best_model, results_dict)
    """
    if model_types is None:
        model_types = ['lightgbm', 'xgboost', 'catboost']

    results = {}
    best_model = None
    best_score = -1
    best_type = None

    for model_type in model_types:
        if verbose:
            print(f"\n{'='*50}")
            print(f"Tuning {model_type.upper()}...")
            print(f"{'='*50}")

        tuner = OptunaModelTuner(
            model_type=model_type,
            n_trials=n_trials,
            cv_folds=cv_folds,
            metric=metric,
            random_state=random_state
        )

        result = tuner.tune(X_train, y_train, show_progress=verbose)

        results[model_type] = {
            'tuner': tuner,
            'best_params': result['best_params'],
            'best_score': result['best_score'],
            'model': tuner.best_model_
        }

        if verbose:
            print(f"Best {metric}: {result['best_score']:.4f}")
            print(f"Best params: {result['best_params']}")

        if result['best_score'] > best_score:
            best_score = result['best_score']
            best_model = tuner.best_model_
            best_type = model_type

    if verbose:
        print(f"\n{'='*50}")
        print(f"Best Model: {best_type.upper()} ({metric}: {best_score:.4f})")
        print(f"{'='*50}")

    return best_model, {
        'best_model_type': best_type,
        'best_score': best_score,
        'all_results': results
    }
