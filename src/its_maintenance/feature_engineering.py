"""Feature engineering for failure prediction."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures


class FailureFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create engineered features for failure prediction.

    Features created:
    - Threshold flags (temperature, error thresholds)
    - Ratio features (hours per cycle, error rate)
    - Interaction features (temperature * hours)
    - Polynomial features (optional)
    - Composite health score
    """

    def __init__(
        self,
        create_threshold_flags: bool = True,
        create_ratios: bool = True,
        create_interactions: bool = True,
        create_polynomial: bool = False,
        polynomial_degree: int = 2
    ):
        self.create_threshold_flags = create_threshold_flags
        self.create_ratios = create_ratios
        self.create_interactions = create_interactions
        self.create_polynomial = create_polynomial
        self.polynomial_degree = polynomial_degree

        # Fitted parameters
        self.feature_names_ = None
        self.new_feature_names_ = None
        self.poly_transformer_ = None

    def fit(self, X, y=None):
        """Fit feature engineer (learn column names)."""
        if isinstance(X, np.ndarray):
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]
        else:
            self.feature_names_ = list(X.columns)

        if self.create_polynomial:
            self.poly_transformer_ = PolynomialFeatures(
                degree=self.polynomial_degree,
                include_bias=False,
                interaction_only=False
            )

        return self

    def transform(self, X):
        """Apply feature engineering."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names_)
        else:
            X = X.copy()

        new_features = pd.DataFrame(index=X.index)

        # 1. Threshold flags
        if self.create_threshold_flags:
            if 'cabinet_temperature' in X.columns:
                new_features['temp_high'] = (X['cabinet_temperature'] > 45).astype(int)
                new_features['temp_critical'] = (X['cabinet_temperature'] > 55).astype(int)

            if 'controller_temperature' in X.columns:
                new_features['ctrl_temp_high'] = (X['controller_temperature'] > 55).astype(int)

            if 'error_count' in X.columns:
                new_features['has_errors'] = (X['error_count'] > 0).astype(int)
                new_features['high_errors'] = (X['error_count'] > 5).astype(int)

            if 'operating_hours' in X.columns:
                new_features['long_operation'] = (X['operating_hours'] > 20000).astype(int)
                new_features['very_long_operation'] = (X['operating_hours'] > 40000).astype(int)

        # 2. Ratio features
        if self.create_ratios:
            if 'operating_hours' in X.columns and 'power_cycle_count' in X.columns:
                new_features['hours_per_cycle'] = X['operating_hours'] / (X['power_cycle_count'] + 1)

            if 'error_count' in X.columns and 'operating_hours' in X.columns:
                new_features['error_rate'] = X['error_count'] / (X['operating_hours'] + 1) * 1000

            if 'cabinet_temperature' in X.columns and 'controller_temperature' in X.columns:
                new_features['temp_diff'] = X['controller_temperature'] - X['cabinet_temperature']

        # 3. Interaction features
        if self.create_interactions:
            if 'cabinet_temperature' in X.columns and 'operating_hours' in X.columns:
                temp_norm = (X['cabinet_temperature'] - X['cabinet_temperature'].mean()) / (X['cabinet_temperature'].std() + 1e-8)
                hours_norm = (X['operating_hours'] - X['operating_hours'].mean()) / (X['operating_hours'].std() + 1e-8)
                new_features['temp_hours_interaction'] = temp_norm * hours_norm

            if 'error_count' in X.columns and 'operating_hours' in X.columns:
                err_norm = (X['error_count'] - X['error_count'].mean()) / (X['error_count'].std() + 1e-8)
                new_features['error_hours_interaction'] = err_norm * hours_norm

        # 4. Composite health score
        health_components = []
        weights = []

        if 'cabinet_temperature' in X.columns:
            temp_score = 1 - (X['cabinet_temperature'] - 20).clip(0, 40) / 40
            health_components.append(temp_score)
            weights.append(0.2)

        if 'error_count' in X.columns:
            error_score = 1 - X['error_count'].clip(0, 20) / 20
            health_components.append(error_score)
            weights.append(0.3)

        if 'fan_status' in X.columns:
            health_components.append(X['fan_status'])
            weights.append(0.15)

        if 'power_status' in X.columns:
            health_components.append(X['power_status'])
            weights.append(0.15)

        if 'comm_status' in X.columns:
            health_components.append(X['comm_status'])
            weights.append(0.2)

        if health_components:
            weights = np.array(weights) / sum(weights)
            health_score = sum(w * c for w, c in zip(weights, health_components))
            new_features['health_score'] = health_score

        # 5. Polynomial features (on numeric columns only)
        if self.create_polynomial and self.poly_transformer_:
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                poly_features = self.poly_transformer_.fit_transform(X[numeric_cols])
                poly_names = self.poly_transformer_.get_feature_names_out(numeric_cols)
                # Only keep interaction terms (skip original features)
                for i, name in enumerate(poly_names):
                    if ' ' in name:  # Interaction terms have spaces
                        new_features[f'poly_{name}'] = poly_features[:, i]

        # Combine original and new features
        result = pd.concat([X, new_features], axis=1)
        self.new_feature_names_ = list(new_features.columns)

        return result

    def fit_transform(self, X, y=None):
        """Fit and transform."""
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None):
        """Return all feature names."""
        if self.feature_names_ and self.new_feature_names_:
            return self.feature_names_ + self.new_feature_names_
        return input_features


class RollingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create rolling window features for time-series data.

    Requires data to be sorted by time/sequence.
    """

    def __init__(
        self,
        window_sizes: list = [3, 7, 14],
        agg_functions: list = ['mean', 'std', 'max', 'min'],
        feature_cols: list = None
    ):
        self.window_sizes = window_sizes
        self.agg_functions = agg_functions
        self.feature_cols = feature_cols

    def fit(self, X, y=None):
        """Fit (no-op, stateless transformer)."""
        return self

    def transform(self, X):
        """Create rolling features."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)

        X = X.copy()
        cols = self.feature_cols if self.feature_cols else X.select_dtypes(include=[np.number]).columns

        for col in cols:
            for window in self.window_sizes:
                for agg in self.agg_functions:
                    if agg == 'mean':
                        X[f'{col}_rolling_{window}_mean'] = X[col].rolling(window, min_periods=1).mean()
                    elif agg == 'std':
                        X[f'{col}_rolling_{window}_std'] = X[col].rolling(window, min_periods=1).std().fillna(0)
                    elif agg == 'max':
                        X[f'{col}_rolling_{window}_max'] = X[col].rolling(window, min_periods=1).max()
                    elif agg == 'min':
                        X[f'{col}_rolling_{window}_min'] = X[col].rolling(window, min_periods=1).min()

        return X


def create_all_features(df: pd.DataFrame, include_rolling: bool = False) -> pd.DataFrame:
    """Convenience function to create all engineered features.

    Args:
        df: Input DataFrame
        include_rolling: Whether to include rolling features (requires sorted time-series)

    Returns:
        DataFrame with all engineered features
    """
    engineer = FailureFeatureEngineer(
        create_threshold_flags=True,
        create_ratios=True,
        create_interactions=True,
        create_polynomial=False
    )

    result = engineer.fit_transform(df)

    if include_rolling:
        rolling_engineer = RollingFeatureEngineer(
            window_sizes=[3, 7],
            agg_functions=['mean', 'std'],
            feature_cols=['cabinet_temperature', 'error_count', 'operating_hours']
        )
        result = rolling_engineer.fit_transform(result)

    return result
