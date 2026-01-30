"""Ensemble models for failure prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from scipy.optimize import minimize
from typing import Dict, Tuple, List, Optional, Any


class VotingEnsemble:
    """Voting ensemble for failure prediction.

    Supports soft voting, hard voting, and optimized weighted voting.
    """

    def __init__(
        self,
        estimators: List[Tuple[str, Any]],
        voting: str = 'soft',
        weights: List[float] = None
    ):
        """Initialize voting ensemble.

        Args:
            estimators: List of (name, model) tuples
            voting: 'soft' or 'hard'
            weights: Model weights (auto-optimized if None and voting='soft')
        """
        self.estimators = estimators
        self.voting = voting
        self.weights = weights
        self.optimized_weights_ = None
        self.training_metrics_ = None

    def fit(self, X, y, optimize_weights: bool = True):
        """Fit all base models and optionally optimize weights.

        Args:
            X: Training features
            y: Training labels
            optimize_weights: Whether to optimize weights via CV
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Fit all base models
        for name, model in self.estimators:
            model.fit(X_arr, y_arr)

        # Optimize weights if soft voting
        if self.voting == 'soft' and optimize_weights and self.weights is None:
            self._optimize_weights(X_arr, y_arr)

        # Calculate training metrics
        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1] if self.voting == 'soft' else None

        self.training_metrics_ = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if y_prob is not None else None,
            'weights': self.optimized_weights_ if self.optimized_weights_ else self.weights
        }

        return self

    def _optimize_weights(self, X, y, n_splits: int = 5):
        """Optimize ensemble weights using cross-validation."""
        # Get OOF predictions from each model
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_probs = []

        for name, model in self.estimators:
            probs = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
            oof_probs.append(probs)

        oof_probs = np.column_stack(oof_probs)

        # Optimize weights to maximize F1
        def neg_f1(weights):
            weights = np.array(weights)
            weights = weights / weights.sum()  # Normalize
            combined_prob = np.dot(oof_probs, weights)
            y_pred = (combined_prob >= 0.5).astype(int)
            return -f1_score(y, y_pred, zero_division=0)

        n_models = len(self.estimators)
        initial_weights = np.ones(n_models) / n_models
        bounds = [(0, 1) for _ in range(n_models)]
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

        result = minimize(
            neg_f1,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        self.optimized_weights_ = result.x.tolist()
        self.weights = self.optimized_weights_

    def predict(self, X) -> np.ndarray:
        """Predict class labels."""
        X_arr = X.values if hasattr(X, 'values') else X

        if self.voting == 'hard':
            predictions = []
            for name, model in self.estimators:
                pred = model.predict(X_arr)
                predictions.append(pred)
            predictions = np.column_stack(predictions)
            # Majority vote
            return (predictions.mean(axis=1) >= 0.5).astype(int)
        else:
            proba = self.predict_proba(X_arr)
            return (proba[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """Predict class probabilities."""
        X_arr = X.values if hasattr(X, 'values') else X

        probs = []
        for name, model in self.estimators:
            prob = model.predict_proba(X_arr)[:, 1]
            probs.append(prob)

        probs = np.column_stack(probs)

        weights = self.weights if self.weights else np.ones(len(self.estimators)) / len(self.estimators)
        weights = np.array(weights)

        combined_prob = np.dot(probs, weights)
        return np.column_stack([1 - combined_prob, combined_prob])

    def evaluate(self, X, y) -> Dict:
        """Evaluate ensemble on test data."""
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

    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'estimators': self.estimators,
            'voting': self.voting,
            'weights': self.weights,
            'optimized_weights': self.optimized_weights_,
            'training_metrics': self.training_metrics_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'VotingEnsemble':
        data = joblib.load(filepath)
        instance = cls(
            estimators=data['estimators'],
            voting=data['voting'],
            weights=data['weights']
        )
        instance.optimized_weights_ = data['optimized_weights']
        instance.training_metrics_ = data['training_metrics']
        return instance


class StackingEnsemble:
    """Stacking ensemble with meta-learner.

    Uses out-of-fold predictions from base models as features for meta-learner.
    """

    def __init__(
        self,
        estimators: List[Tuple[str, Any]],
        meta_learner: Any = None,
        use_proba: bool = True,
        passthrough: bool = False
    ):
        """Initialize stacking ensemble.

        Args:
            estimators: List of (name, model) tuples
            meta_learner: Final estimator (default: LogisticRegression)
            use_proba: Use probability predictions for meta features
            passthrough: Include original features in meta-learner input
        """
        self.estimators = estimators
        self.meta_learner = meta_learner or LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        )
        self.use_proba = use_proba
        self.passthrough = passthrough

        self.meta_features_ = None
        self.training_metrics_ = None

    def fit(self, X, y, n_splits: int = 5):
        """Fit stacking ensemble.

        Args:
            X: Training features
            y: Training labels
            n_splits: CV folds for generating meta features
        """
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        # Generate OOF predictions for meta features
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        meta_features = []

        for name, model in self.estimators:
            if self.use_proba:
                oof_pred = cross_val_predict(model, X_arr, y_arr, cv=cv, method='predict_proba')[:, 1]
            else:
                oof_pred = cross_val_predict(model, X_arr, y_arr, cv=cv)
            meta_features.append(oof_pred)

            # Fit on full data
            model.fit(X_arr, y_arr)

        self.meta_features_ = np.column_stack(meta_features)

        # Add original features if passthrough
        if self.passthrough:
            meta_train = np.hstack([self.meta_features_, X_arr])
        else:
            meta_train = self.meta_features_

        # Fit meta-learner
        self.meta_learner.fit(meta_train, y_arr)

        # Calculate training metrics
        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1]

        self.training_metrics_ = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0
        }

        return self

    def _get_meta_features(self, X) -> np.ndarray:
        """Generate meta features from base model predictions."""
        X_arr = X.values if hasattr(X, 'values') else X

        meta_features = []
        for name, model in self.estimators:
            if self.use_proba:
                pred = model.predict_proba(X_arr)[:, 1]
            else:
                pred = model.predict(X_arr)
            meta_features.append(pred)

        meta_features = np.column_stack(meta_features)

        if self.passthrough:
            return np.hstack([meta_features, X_arr])
        return meta_features

    def predict(self, X) -> np.ndarray:
        """Predict class labels."""
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict(meta_features)

    def predict_proba(self, X) -> np.ndarray:
        """Predict class probabilities."""
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict_proba(meta_features)

    def evaluate(self, X, y) -> Dict:
        """Evaluate ensemble on test data."""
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

    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'estimators': self.estimators,
            'meta_learner': self.meta_learner,
            'use_proba': self.use_proba,
            'passthrough': self.passthrough,
            'training_metrics': self.training_metrics_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'StackingEnsemble':
        data = joblib.load(filepath)
        instance = cls(
            estimators=data['estimators'],
            meta_learner=data['meta_learner'],
            use_proba=data['use_proba'],
            passthrough=data['passthrough']
        )
        instance.training_metrics_ = data['training_metrics']
        return instance


def compare_ensembles(
    estimators: List[Tuple[str, Any]],
    X_train,
    y_train,
    X_test,
    y_test
) -> pd.DataFrame:
    """Compare different ensemble strategies."""
    results = []

    # Soft voting
    voting_soft = VotingEnsemble(estimators, voting='soft')
    voting_soft.fit(X_train, y_train)
    metrics = voting_soft.evaluate(X_test, y_test)
    results.append({
        'Ensemble': 'Soft Voting',
        'F1': metrics['f1'],
        'AUC-ROC': metrics['roc_auc'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall']
    })

    # Hard voting
    voting_hard = VotingEnsemble([(n, m) for n, m in estimators], voting='hard')
    voting_hard.fit(X_train, y_train)
    metrics = voting_hard.evaluate(X_test, y_test)
    results.append({
        'Ensemble': 'Hard Voting',
        'F1': metrics['f1'],
        'AUC-ROC': metrics['roc_auc'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall']
    })

    # Stacking
    stacking = StackingEnsemble([(n, m) for n, m in estimators])
    stacking.fit(X_train, y_train)
    metrics = stacking.evaluate(X_test, y_test)
    results.append({
        'Ensemble': 'Stacking',
        'F1': metrics['f1'],
        'AUC-ROC': metrics['roc_auc'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall']
    })

    return pd.DataFrame(results)
