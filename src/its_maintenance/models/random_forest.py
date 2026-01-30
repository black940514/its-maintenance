"""Random Forest model for failure prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from typing import Dict, Tuple, Optional, Union


class FailureRandomForest:
    """Random Forest classifier optimized for failure prediction.

    Features:
    - Balanced class weights for imbalanced data
    - OOB score tracking
    - Feature importance extraction
    - Grid search hyperparameter tuning
    - Cross-validation support
    """

    DEFAULT_PARAMS = {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'class_weight': 'balanced',
        'oob_score': True,
        'n_jobs': -1,
        'random_state': 42
    }

    PARAM_GRID = {
        'n_estimators': [100, 200, 500],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced', 'balanced_subsample']
    }

    def __init__(self, **kwargs):
        """Initialize Random Forest with custom parameters.

        Args:
            **kwargs: Override default parameters
        """
        self.params = {**self.DEFAULT_PARAMS, **kwargs}
        self.model = RandomForestClassifier(**self.params)

        # Tracking
        self.feature_names_ = None
        self.feature_importance_ = None
        self.cv_results_ = None
        self.best_params_ = None
        self.training_metrics_ = None

    def fit(self, X, y, feature_names: list = None):
        """Train the Random Forest model.

        Args:
            X: Training features
            y: Training labels
            feature_names: Optional feature names for importance tracking
        """
        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]

        # Convert to numpy if needed
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        self.model.fit(X_arr, y_arr)

        # Extract feature importance
        self._extract_feature_importance()

        # Calculate training metrics
        y_pred = self.model.predict(X_arr)
        y_prob = self.model.predict_proba(X_arr)[:, 1]

        self.training_metrics_ = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'oob_score': self.model.oob_score_ if self.model.oob_score else None
        }

        return self

    def predict(self, X) -> np.ndarray:
        """Predict failure labels."""
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict(X_arr)

    def predict_proba(self, X) -> np.ndarray:
        """Predict failure probabilities."""
        X_arr = X.values if hasattr(X, 'values') else X
        return self.model.predict_proba(X_arr)

    def evaluate(self, X, y) -> Dict:
        """Evaluate model on test data."""
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_arr, y_pred).tolist()
        }

        return metrics

    def cross_validate(
        self,
        X,
        y,
        n_splits: int = 5,
        scoring: str = 'f1'
    ) -> Dict:
        """Perform stratified K-fold cross-validation.

        Args:
            X: Features
            y: Labels
            n_splits: Number of CV folds
            scoring: Scoring metric

        Returns:
            Dictionary with CV scores
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        scores = {}
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            cv_scores = cross_val_score(self.model, X_arr, y_arr, cv=cv, scoring=metric)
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
        verbose: int = 1
    ) -> Dict:
        """Perform grid search hyperparameter tuning.

        Args:
            X: Features
            y: Labels
            param_grid: Custom parameter grid (uses default if None)
            n_splits: CV folds
            scoring: Optimization metric
            verbose: Verbosity level

        Returns:
            Best parameters and scores
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        if param_grid is None:
            param_grid = self.PARAM_GRID

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        grid_search = GridSearchCV(
            RandomForestClassifier(oob_score=True, n_jobs=-1, random_state=42),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=verbose,
            return_train_score=True
        )

        grid_search.fit(X_arr, y_arr)

        self.best_params_ = grid_search.best_params_
        self.model = grid_search.best_estimator_

        # Update feature importance with best model
        if self.feature_names_:
            self._extract_feature_importance()

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': pd.DataFrame(grid_search.cv_results_)
        }

    def _extract_feature_importance(self):
        """Extract and store feature importance."""
        importance = self.model.feature_importances_

        self.feature_importance_ = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': importance
        }).sort_values('importance', ascending=False)

    def get_feature_importance(self, top_n: int = None) -> pd.DataFrame:
        """Get feature importance DataFrame.

        Args:
            top_n: Return only top N features

        Returns:
            DataFrame with feature names and importance scores
        """
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted yet")

        if top_n:
            return self.feature_importance_.head(top_n)
        return self.feature_importance_

    def save(self, filepath: str):
        """Save model to file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'model': self.model,
            'params': self.params,
            'feature_names': self.feature_names_,
            'feature_importance': self.feature_importance_,
            'cv_results': self.cv_results_,
            'best_params': self.best_params_,
            'training_metrics': self.training_metrics_
        }

        joblib.dump(save_dict, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FailureRandomForest':
        """Load model from file."""
        save_dict = joblib.load(filepath)

        instance = cls(**save_dict['params'])
        instance.model = save_dict['model']
        instance.feature_names_ = save_dict['feature_names']
        instance.feature_importance_ = save_dict['feature_importance']
        instance.cv_results_ = save_dict['cv_results']
        instance.best_params_ = save_dict['best_params']
        instance.training_metrics_ = save_dict['training_metrics']

        return instance


def train_random_forest(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    tune_hyperparams: bool = False,
    feature_names: list = None
) -> Tuple[FailureRandomForest, Dict]:
    """Convenience function to train Random Forest.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data (optional)
        tune_hyperparams: Whether to perform grid search
        feature_names: Feature names

    Returns:
        Trained model and results dictionary
    """
    model = FailureRandomForest()

    if tune_hyperparams:
        grid_results = model.grid_search(X_train, y_train)
        print(f"Best params: {grid_results['best_params']}")
        print(f"Best CV score: {grid_results['best_score']:.4f}")

    model.fit(X_train, y_train, feature_names=feature_names)

    results = {
        'training_metrics': model.training_metrics_,
        'feature_importance': model.get_feature_importance()
    }

    # CV results
    cv_results = model.cross_validate(X_train, y_train)
    results['cv_results'] = cv_results

    # Validation results
    if X_val is not None and y_val is not None:
        val_metrics = model.evaluate(X_val, y_val)
        results['validation_metrics'] = val_metrics

    return model, results
