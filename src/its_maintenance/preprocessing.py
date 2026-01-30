"""Preprocessing pipeline for failure prediction."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer


class FailurePredictionPreprocessor(BaseEstimator, TransformerMixin):
    """sklearn-compatible preprocessing pipeline for failure prediction.

    Args:
        outlier_strategy: 'cap' (IQR capping), 'remove', or None
        scaler_type: 'standard', 'minmax', or None
        imputer_strategy: 'mean', 'median', 'most_frequent'
    """

    def __init__(
        self,
        outlier_strategy: str = 'cap',
        scaler_type: str = 'standard',
        imputer_strategy: str = 'median',
        outlier_factor: float = 1.5
    ):
        self.outlier_strategy = outlier_strategy
        self.scaler_type = scaler_type
        self.imputer_strategy = imputer_strategy
        self.outlier_factor = outlier_factor

        # Fitted parameters
        self.scaler_ = None
        self.imputer_ = None
        self.outlier_bounds_ = {}
        self.feature_names_ = None

    def fit(self, X, y=None):
        """Fit preprocessing parameters."""
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)

        self.feature_names_ = list(X.columns)

        # Fit imputer
        self.imputer_ = SimpleImputer(strategy=self.imputer_strategy)
        X_imputed = pd.DataFrame(
            self.imputer_.fit_transform(X),
            columns=self.feature_names_
        )

        # Calculate outlier bounds
        if self.outlier_strategy == 'cap':
            for col in self.feature_names_:
                Q1 = X_imputed[col].quantile(0.25)
                Q3 = X_imputed[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - self.outlier_factor * IQR
                upper = Q3 + self.outlier_factor * IQR
                self.outlier_bounds_[col] = (lower, upper)

        # Fit scaler on outlier-treated data
        if self.scaler_type == 'standard':
            self.scaler_ = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler_ = MinMaxScaler()

        if self.scaler_:
            X_capped = self._apply_outlier_capping(X_imputed)
            self.scaler_.fit(X_capped)

        return self

    def transform(self, X):
        """Apply preprocessing transformations."""
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names_)

        # Impute missing values
        X_imputed = pd.DataFrame(
            self.imputer_.transform(X),
            columns=self.feature_names_
        )

        # Apply outlier capping
        X_capped = self._apply_outlier_capping(X_imputed)

        # Scale features
        if self.scaler_:
            X_scaled = self.scaler_.transform(X_capped)
            return X_scaled

        return X_capped.values

    def fit_transform(self, X, y=None):
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)

    def _apply_outlier_capping(self, X):
        """Cap outliers using IQR bounds."""
        if self.outlier_strategy != 'cap':
            return X

        X_capped = X.copy()
        for col in self.feature_names_:
            if col in self.outlier_bounds_:
                lower, upper = self.outlier_bounds_[col]
                X_capped[col] = X_capped[col].clip(lower, upper)

        return X_capped

    def get_feature_names_out(self, input_features=None):
        """Return feature names after transformation."""
        return self.feature_names_ if self.feature_names_ else input_features


class OutlierDetector(BaseEstimator, TransformerMixin):
    """Detect outliers using multiple methods."""

    def __init__(self, method: str = 'iqr', contamination: float = 0.1):
        self.method = method
        self.contamination = contamination
        self.outlier_mask_ = None

    def fit(self, X, y=None):
        """Fit outlier detection."""
        if self.method == 'iqr':
            self._fit_iqr(X)
        elif self.method == 'isolation_forest':
            self._fit_isolation_forest(X)
        return self

    def _fit_iqr(self, X):
        """Fit IQR-based detection."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        Q1 = X.quantile(0.25)
        Q3 = X.quantile(0.75)
        IQR = Q3 - Q1
        self.outlier_mask_ = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)

    def _fit_isolation_forest(self, X):
        """Fit Isolation Forest detection."""
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(contamination=self.contamination, random_state=42)
        preds = iso.fit_predict(X)
        self.outlier_mask_ = preds == -1

    def transform(self, X):
        """Return outlier indicators."""
        return self.outlier_mask_

    def get_outlier_statistics(self, X):
        """Return outlier statistics per feature."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        stats = {}
        for col in X.columns:
            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = ((X[col] < lower) | (X[col] > upper)).sum()
            stats[col] = {
                'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                'lower_bound': lower, 'upper_bound': upper,
                'n_outliers': outliers, 'pct_outliers': outliers / len(X) * 100
            }
        return pd.DataFrame(stats).T
