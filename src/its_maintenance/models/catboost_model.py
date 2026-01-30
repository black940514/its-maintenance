"""CatBoost model for failure prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from typing import Dict, Tuple, List, Optional


class FailureCatBoost:
    """CatBoost classifier for failure prediction.

    Features:
    - Native categorical feature support
    - Automatic class weight balancing
    - Built-in training visualization
    - GPU acceleration support
    """

    DEFAULT_PARAMS = {
        'iterations': 200,
        'depth': 6,
        'learning_rate': 0.1,
        'l2_leaf_reg': 3,
        'border_count': 254,
        'auto_class_weights': 'Balanced',
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'random_seed': 42,
        'verbose': False,
        'allow_writing_files': False
    }

    PARAM_GRID = {
        'learning_rate': [0.01, 0.05, 0.1],
        'depth': [4, 6, 8],
        'iterations': [100, 200, 500],
        'l2_leaf_reg': [1, 3, 5, 7]
    }

    def __init__(self, cat_features: List[int] = None, **kwargs):
        """Initialize CatBoost model.

        Args:
            cat_features: List of categorical feature indices
            **kwargs: Additional CatBoost parameters
        """
        self.params = {**self.DEFAULT_PARAMS, **kwargs}
        self.cat_features = cat_features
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
        plot: bool = False
    ):
        """Train the CatBoost model.

        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            feature_names: List of feature names
            early_stopping_rounds: Early stopping rounds for validation
            plot: Whether to plot training progress

        Returns:
            self
        """
        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]

        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        self.model = CatBoostClassifier(**self.params)

        eval_set = None
        if X_val is not None and y_val is not None:
            X_val_arr = X_val.values if hasattr(X_val, 'values') else X_val
            y_val_arr = y_val.values if hasattr(y_val, 'values') else y_val
            eval_set = Pool(X_val_arr, y_val_arr, cat_features=self.cat_features)

        train_pool = Pool(X_arr, y_arr, cat_features=self.cat_features)

        self.model.fit(
            train_pool,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds if eval_set else None,
            plot=plot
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
        """Predict class labels.

        Args:
            X: Features

        Returns:
            Predicted class labels
        """
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict(X_arr)

    def predict_proba(self, X) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Features

        Returns:
            Predicted class probabilities
        """
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict_proba(X_arr)

    def evaluate(self, X, y) -> Dict:
        """Evaluate model performance.

        Args:
            X: Features
            y: True labels

        Returns:
            Dictionary of evaluation metrics
        """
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
        """Perform cross-validation.

        Args:
            X: Features
            y: Labels
            n_splits: Number of CV folds

        Returns:
            Dictionary of CV metrics
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_model = CatBoostClassifier(**{**self.params, 'verbose': False})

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
        """Perform grid search for hyperparameter tuning.

        Args:
            X: Features
            y: Labels
            param_grid: Parameter grid for search
            n_splits: Number of CV folds
            scoring: Scoring metric
            verbose: Verbosity level

        Returns:
            Dictionary with best params and results
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        if param_grid is None:
            param_grid = self.PARAM_GRID

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        base_model = CatBoostClassifier(
            auto_class_weights='Balanced',
            loss_function='Logloss',
            eval_metric='AUC',
            random_seed=42,
            verbose=False,
            allow_writing_files=False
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
        """Extract feature importance from trained model."""
        if self.model is None:
            return
        self.feature_importance_ = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

    def get_feature_importance(self, top_n: int = None) -> pd.DataFrame:
        """Get feature importance rankings.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted")
        return self.feature_importance_.head(top_n) if top_n else self.feature_importance_

    def save(self, filepath: str):
        """Save model to disk.

        Args:
            filepath: Path to save model
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        # Save CatBoost model natively
        model_path = str(Path(filepath).with_suffix('.cbm'))
        self.model.save_model(model_path)

        # Save metadata
        joblib.dump({
            'model_path': model_path,
            'params': self.params,
            'cat_features': self.cat_features,
            'feature_names': self.feature_names_,
            'feature_importance': self.feature_importance_,
            'cv_results': self.cv_results_,
            'best_params': self.best_params_,
            'training_metrics': self.training_metrics_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FailureCatBoost':
        """Load model from disk.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded FailureCatBoost instance
        """
        data = joblib.load(filepath)
        instance = cls(cat_features=data['cat_features'], **data['params'])
        instance.model = CatBoostClassifier()
        instance.model.load_model(data['model_path'])
        instance.feature_names_ = data['feature_names']
        instance.feature_importance_ = data['feature_importance']
        instance.cv_results_ = data['cv_results']
        instance.best_params_ = data['best_params']
        instance.training_metrics_ = data['training_metrics']
        return instance


def train_catboost(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    tune_hyperparams: bool = False,
    feature_names: list = None,
    cat_features: list = None
) -> Tuple[FailureCatBoost, Dict]:
    """Train a CatBoost model with optional hyperparameter tuning.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (optional)
        y_val: Validation labels (optional)
        tune_hyperparams: Whether to perform grid search
        feature_names: List of feature names
        cat_features: List of categorical feature indices

    Returns:
        Tuple of (trained model, results dictionary)
    """
    model = FailureCatBoost(cat_features=cat_features)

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
