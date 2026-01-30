"""Class imbalance handling for failure prediction."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Tuple, Union, Optional


class ImbalanceHandler(BaseEstimator, TransformerMixin):
    """Handle class imbalance with various strategies.

    Strategies:
    - 'smote': Synthetic Minority Over-sampling Technique
    - 'adasyn': Adaptive Synthetic Sampling
    - 'random_under': Random Under-sampling of majority class
    - 'smote_enn': SMOTE + Edited Nearest Neighbors
    - 'smote_tomek': SMOTE + Tomek links removal
    - 'class_weight': Returns weights for use in model training
    - None: No resampling
    """

    def __init__(
        self,
        strategy: str = 'smote',
        sampling_ratio: float = 0.5,
        random_state: int = 42,
        k_neighbors: int = 5
    ):
        self.strategy = strategy
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state
        self.k_neighbors = k_neighbors

        # Fitted parameters
        self.sampler_ = None
        self.class_weights_ = None

    def fit(self, X, y):
        """Fit the imbalance handler."""
        # Calculate class weights (always useful)
        unique_classes = np.unique(y)
        n_samples = len(y)
        n_classes = len(unique_classes)

        self.class_weights_ = {}
        for cls in unique_classes:
            n_cls = np.sum(y == cls)
            self.class_weights_[cls] = n_samples / (n_classes * n_cls)

        # Initialize sampler based on strategy
        if self.strategy == 'smote':
            self._init_smote()
        elif self.strategy == 'adasyn':
            self._init_adasyn()
        elif self.strategy == 'random_under':
            self._init_random_under()
        elif self.strategy == 'smote_enn':
            self._init_smote_enn()
        elif self.strategy == 'smote_tomek':
            self._init_smote_tomek()

        return self

    def _init_smote(self):
        """Initialize SMOTE sampler."""
        try:
            from imblearn.over_sampling import SMOTE
            self.sampler_ = SMOTE(
                sampling_strategy=self.sampling_ratio,
                random_state=self.random_state,
                k_neighbors=self.k_neighbors
            )
        except ImportError:
            raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    def _init_adasyn(self):
        """Initialize ADASYN sampler."""
        try:
            from imblearn.over_sampling import ADASYN
            self.sampler_ = ADASYN(
                sampling_strategy=self.sampling_ratio,
                random_state=self.random_state,
                n_neighbors=self.k_neighbors
            )
        except ImportError:
            raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    def _init_random_under(self):
        """Initialize Random Under-sampler."""
        try:
            from imblearn.under_sampling import RandomUnderSampler
            self.sampler_ = RandomUnderSampler(
                sampling_strategy=self.sampling_ratio,
                random_state=self.random_state
            )
        except ImportError:
            raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    def _init_smote_enn(self):
        """Initialize SMOTE + ENN."""
        try:
            from imblearn.combine import SMOTEENN
            self.sampler_ = SMOTEENN(
                random_state=self.random_state,
                smote=None  # Use default SMOTE
            )
        except ImportError:
            raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    def _init_smote_tomek(self):
        """Initialize SMOTE + Tomek links."""
        try:
            from imblearn.combine import SMOTETomek
            self.sampler_ = SMOTETomek(
                random_state=self.random_state,
                smote=None  # Use default SMOTE
            )
        except ImportError:
            raise ImportError("Install imbalanced-learn: pip install imbalanced-learn")

    def transform(self, X, y):
        """Apply resampling transformation.

        Args:
            X: Features
            y: Target

        Returns:
            X_resampled, y_resampled
        """
        if self.strategy == 'class_weight' or self.strategy is None:
            return X, y

        if self.sampler_ is None:
            self.fit(X, y)

        X_resampled, y_resampled = self.sampler_.fit_resample(X, y)

        return X_resampled, y_resampled

    def fit_resample(self, X, y) -> Tuple[np.ndarray, np.ndarray]:
        """Fit and resample in one step."""
        self.fit(X, y)
        return self.transform(X, y)

    def get_class_weights(self) -> dict:
        """Return class weights for model training."""
        if self.class_weights_ is None:
            raise ValueError("Call fit() first to calculate class weights")
        return self.class_weights_

    def get_scale_pos_weight(self) -> float:
        """Return scale_pos_weight for XGBoost/LightGBM.

        Returns:
            Ratio of negative to positive samples
        """
        if self.class_weights_ is None:
            raise ValueError("Call fit() first")
        return self.class_weights_[0] / self.class_weights_[1]


def get_resampling_summary(y_original, y_resampled) -> pd.DataFrame:
    """Get summary of resampling effect."""
    summary = {
        'Dataset': ['Original', 'Resampled'],
        'Total': [len(y_original), len(y_resampled)],
        'Negative (0)': [sum(y_original == 0), sum(y_resampled == 0)],
        'Positive (1)': [sum(y_original == 1), sum(y_resampled == 1)],
        'Ratio (neg:pos)': [
            f"{sum(y_original == 0) / max(sum(y_original == 1), 1):.1f}:1",
            f"{sum(y_resampled == 0) / max(sum(y_resampled == 1), 1):.1f}:1"
        ]
    }
    return pd.DataFrame(summary)


def calculate_class_weights(y: np.ndarray) -> dict:
    """Calculate balanced class weights.

    Formula: weight_i = n_samples / (n_classes * n_samples_i)

    Args:
        y: Target array

    Returns:
        Dictionary mapping class to weight
    """
    unique_classes = np.unique(y)
    n_samples = len(y)
    n_classes = len(unique_classes)

    weights = {}
    for cls in unique_classes:
        n_cls = np.sum(y == cls)
        weights[cls] = n_samples / (n_classes * n_cls)

    return weights


def get_scale_pos_weight(y: np.ndarray) -> float:
    """Calculate scale_pos_weight for XGBoost/LightGBM.

    Args:
        y: Target array (binary)

    Returns:
        Ratio of negative to positive samples
    """
    n_negative = np.sum(y == 0)
    n_positive = np.sum(y == 1)

    if n_positive == 0:
        raise ValueError("No positive samples found")

    return n_negative / n_positive


def compare_resampling_strategies(
    X: np.ndarray,
    y: np.ndarray,
    strategies: list = ['smote', 'adasyn', 'random_under', 'smote_enn']
) -> pd.DataFrame:
    """Compare different resampling strategies.

    Args:
        X: Features
        y: Target
        strategies: List of strategies to compare

    Returns:
        DataFrame with comparison results
    """
    results = []

    # Original
    results.append({
        'Strategy': 'Original',
        'Total': len(y),
        'Positive': sum(y == 1),
        'Negative': sum(y == 0),
        'Ratio': f"{sum(y == 0) / max(sum(y == 1), 1):.1f}:1"
    })

    for strategy in strategies:
        try:
            handler = ImbalanceHandler(strategy=strategy)
            X_res, y_res = handler.fit_resample(X, y)

            results.append({
                'Strategy': strategy.upper(),
                'Total': len(y_res),
                'Positive': sum(y_res == 1),
                'Negative': sum(y_res == 0),
                'Ratio': f"{sum(y_res == 0) / max(sum(y_res == 1), 1):.1f}:1"
            })
        except Exception as e:
            results.append({
                'Strategy': strategy.upper(),
                'Total': 'Error',
                'Positive': str(e),
                'Negative': '-',
                'Ratio': '-'
            })

    return pd.DataFrame(results)
