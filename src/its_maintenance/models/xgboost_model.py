"""XGBoost model for failure prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from typing import Dict, Tuple, Optional, List
import matplotlib.pyplot as plt


class FailureXGBoost:
    """XGBoost classifier optimized for failure prediction.

    Features:
    - Automatic scale_pos_weight for imbalanced data
    - Early stopping with validation set
    - Multiple feature importance types (gain, weight, cover)
    - Learning curve visualization
    - Grid search hyperparameter tuning
    """

    DEFAULT_PARAMS = {
        'n_estimators': 200,
        'max_depth': 5,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0,
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'use_label_encoder': False,
        'n_jobs': -1,
        'random_state': 42
    }

    PARAM_GRID = {
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'n_estimators': [100, 200, 500],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2]
    }

    def __init__(self, scale_pos_weight: float = None, **kwargs):
        """Initialize XGBoost with custom parameters.

        Args:
            scale_pos_weight: Weight for positive class (auto-calculated if None)
            **kwargs: Override default parameters
        """
        self.params = {**self.DEFAULT_PARAMS, **kwargs}
        self.scale_pos_weight = scale_pos_weight
        self.model = None

        # Tracking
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
        verbose: bool = True
    ):
        """Train the XGBoost model.

        Args:
            X: Training features
            y: Training labels
            X_val, y_val: Validation data for early stopping
            feature_names: Optional feature names
            early_stopping_rounds: Early stopping patience
            verbose: Print training progress
        """
        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]

        # Convert to numpy
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Calculate scale_pos_weight if not provided
        if self.scale_pos_weight is None:
            n_negative = np.sum(y_arr == 0)
            n_positive = np.sum(y_arr == 1)
            self.scale_pos_weight = n_negative / max(n_positive, 1)

        # Create model with scale_pos_weight
        model_params = {**self.params, 'scale_pos_weight': self.scale_pos_weight}
        self.model = xgb.XGBClassifier(**model_params)

        # Prepare eval set
        eval_set = [(X_arr, y_arr)]
        if X_val is not None and y_val is not None:
            X_val_arr = X_val.values if hasattr(X_val, 'values') else X_val
            y_val_arr = y_val.values if hasattr(y_val, 'values') else y_val
            eval_set.append((X_val_arr, y_val_arr))

        # Train with early stopping
        self.model.fit(
            X_arr, y_arr,
            eval_set=eval_set,
            verbose=verbose
        )

        # Store evaluation results
        self.evals_result_ = self.model.evals_result()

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
            'scale_pos_weight': self.scale_pos_weight,
            'best_iteration': self.model.best_iteration if hasattr(self.model, 'best_iteration') else None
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
        n_splits: int = 5
    ) -> Dict:
        """Perform stratified K-fold cross-validation."""
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Create a fresh model for CV
        n_neg = np.sum(y_arr == 0)
        n_pos = np.sum(y_arr == 1)
        spw = n_neg / max(n_pos, 1)

        cv_model = xgb.XGBClassifier(
            **{**self.params, 'scale_pos_weight': spw}
        )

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
        verbose: int = 1
    ) -> Dict:
        """Perform grid search hyperparameter tuning."""
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        if param_grid is None:
            param_grid = self.PARAM_GRID

        # Calculate scale_pos_weight
        n_neg = np.sum(y_arr == 0)
        n_pos = np.sum(y_arr == 1)
        spw = n_neg / max(n_pos, 1)

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        base_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='auc',
            use_label_encoder=False,
            scale_pos_weight=spw,
            n_jobs=-1,
            random_state=42
        )

        grid_search = GridSearchCV(
            base_model,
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

        # Update feature importance
        if self.feature_names_:
            self._extract_feature_importance()

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': pd.DataFrame(grid_search.cv_results_)
        }

    def _extract_feature_importance(self):
        """Extract feature importance (gain, weight, cover)."""
        if self.model is None:
            return

        booster = self.model.get_booster()

        importance_types = ['weight', 'gain', 'cover']
        importance_data = []

        for feat in self.feature_names_:
            row = {'feature': feat}
            for imp_type in importance_types:
                scores = booster.get_score(importance_type=imp_type)
                # XGBoost uses f0, f1, etc. as feature names internally
                feat_key = feat
                if feat_key not in scores:
                    # Try finding by index
                    idx = self.feature_names_.index(feat)
                    feat_key = f'f{idx}'
                row[imp_type] = scores.get(feat_key, 0)
            importance_data.append(row)

        self.feature_importance_ = pd.DataFrame(importance_data)
        self.feature_importance_ = self.feature_importance_.sort_values(
            'gain', ascending=False
        )

    def get_feature_importance(
        self,
        importance_type: str = 'gain',
        top_n: int = None
    ) -> pd.DataFrame:
        """Get feature importance.

        Args:
            importance_type: 'gain', 'weight', or 'cover'
            top_n: Return only top N features
        """
        if self.feature_importance_ is None:
            raise ValueError("Model not fitted yet")

        df = self.feature_importance_.sort_values(importance_type, ascending=False)

        if top_n:
            return df.head(top_n)
        return df

    def plot_learning_curve(self, output_path: str = None):
        """Plot learning curves from training."""
        if self.evals_result_ is None:
            raise ValueError("No evaluation results. Fit model first.")

        fig, ax = plt.subplots(figsize=(10, 6))

        for dataset_name, metrics in self.evals_result_.items():
            for metric_name, values in metrics.items():
                ax.plot(values, label=f'{dataset_name} {metric_name}')

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Metric Value')
        ax.set_title('XGBoost Learning Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()
        return fig

    def save(self, filepath: str):
        """Save model to file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'model': self.model,
            'params': self.params,
            'scale_pos_weight': self.scale_pos_weight,
            'feature_names': self.feature_names_,
            'feature_importance': self.feature_importance_,
            'cv_results': self.cv_results_,
            'best_params': self.best_params_,
            'training_metrics': self.training_metrics_,
            'evals_result': self.evals_result_
        }

        joblib.dump(save_dict, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FailureXGBoost':
        """Load model from file."""
        save_dict = joblib.load(filepath)

        instance = cls(
            scale_pos_weight=save_dict['scale_pos_weight'],
            **save_dict['params']
        )
        instance.model = save_dict['model']
        instance.feature_names_ = save_dict['feature_names']
        instance.feature_importance_ = save_dict['feature_importance']
        instance.cv_results_ = save_dict['cv_results']
        instance.best_params_ = save_dict['best_params']
        instance.training_metrics_ = save_dict['training_metrics']
        instance.evals_result_ = save_dict['evals_result']

        return instance


def train_xgboost(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    tune_hyperparams: bool = False,
    feature_names: list = None
) -> Tuple[FailureXGBoost, Dict]:
    """Convenience function to train XGBoost.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data (optional)
        tune_hyperparams: Whether to perform grid search
        feature_names: Feature names

    Returns:
        Trained model and results dictionary
    """
    model = FailureXGBoost()

    if tune_hyperparams:
        grid_results = model.grid_search(X_train, y_train)
        print(f"Best params: {grid_results['best_params']}")
        print(f"Best CV score: {grid_results['best_score']:.4f}")

    model.fit(X_train, y_train, X_val, y_val, feature_names=feature_names)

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
