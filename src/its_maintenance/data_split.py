"""Data splitting utilities for failure prediction."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from typing import Tuple, Optional, Union


class DataSplitter:
    """Stratified data splitting with reproducibility support.

    Supports:
    - Train/val/test split with stratification
    - Equipment-level splitting (no data leakage)
    - K-fold cross-validation
    - Index persistence for reproducibility
    """

    def __init__(
        self,
        train_size: float = 0.70,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42
    ):
        if abs(train_size + val_size + test_size - 1.0) > 1e-6:
            raise ValueError("Split sizes must sum to 1.0")

        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state

        # Saved indices
        self.train_idx_ = None
        self.val_idx_ = None
        self.test_idx_ = None

    def split(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        equipment_col: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train/val/test sets.

        Args:
            X: Features
            y: Target
            equipment_col: Column name for equipment-level splitting (optional)

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        if isinstance(X, pd.DataFrame) and equipment_col and equipment_col in X.columns:
            return self._equipment_level_split(X, y, equipment_col)
        else:
            return self._stratified_split(X, y)

    def _stratified_split(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Standard stratified split."""
        # First split: train+val vs test
        test_ratio = self.test_size
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=y
        )

        # Second split: train vs val
        val_ratio = self.val_size / (self.train_size + self.val_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            random_state=self.random_state,
            stratify=y_temp
        )

        # Save indices
        if isinstance(X, pd.DataFrame):
            self.train_idx_ = X_train.index.tolist()
            self.val_idx_ = X_val.index.tolist()
            self.test_idx_ = X_test.index.tolist()
        else:
            self.train_idx_ = list(range(len(X_train)))
            self.val_idx_ = list(range(len(X_train), len(X_train) + len(X_val)))
            self.test_idx_ = list(range(len(X_train) + len(X_val), len(X)))

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _equipment_level_split(
        self,
        X: pd.DataFrame,
        y: Union[np.ndarray, pd.Series],
        equipment_col: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Split by equipment ID to prevent data leakage."""
        # Get unique equipment IDs
        equipment_ids = X[equipment_col].unique()

        # Calculate failure rate per equipment
        if isinstance(y, pd.Series):
            y_values = y.values
        else:
            y_values = y

        equipment_failure = pd.DataFrame({
            'equipment_id': X[equipment_col].values,
            'failure': y_values
        }).groupby('equipment_id')['failure'].max()

        # Stratify by equipment failure status
        eq_with_failure = equipment_failure[equipment_failure == 1].index.tolist()
        eq_without_failure = equipment_failure[equipment_failure == 0].index.tolist()

        # Split failed equipment
        n_failed = len(eq_with_failure)
        n_failed_test = max(1, int(n_failed * self.test_size))
        n_failed_val = max(1, int(n_failed * self.val_size))

        np.random.seed(self.random_state)
        np.random.shuffle(eq_with_failure)

        failed_test = eq_with_failure[:n_failed_test]
        failed_val = eq_with_failure[n_failed_test:n_failed_test + n_failed_val]
        failed_train = eq_with_failure[n_failed_test + n_failed_val:]

        # Split normal equipment
        n_normal = len(eq_without_failure)
        n_normal_test = int(n_normal * self.test_size)
        n_normal_val = int(n_normal * self.val_size)

        np.random.shuffle(eq_without_failure)

        normal_test = eq_without_failure[:n_normal_test]
        normal_val = eq_without_failure[n_normal_test:n_normal_test + n_normal_val]
        normal_train = eq_without_failure[n_normal_test + n_normal_val:]

        # Combine
        train_eq = failed_train + normal_train
        val_eq = failed_val + normal_val
        test_eq = failed_test + normal_test

        # Create masks
        train_mask = X[equipment_col].isin(train_eq)
        val_mask = X[equipment_col].isin(val_eq)
        test_mask = X[equipment_col].isin(test_eq)

        X_train = X[train_mask]
        X_val = X[val_mask]
        X_test = X[test_mask]

        y_train = y_values[train_mask]
        y_val = y_values[val_mask]
        y_test = y_values[test_mask]

        # Save indices
        self.train_idx_ = X_train.index.tolist()
        self.val_idx_ = X_val.index.tolist()
        self.test_idx_ = X_test.index.tolist()

        return X_train, X_val, X_test, y_train, y_val, y_test

    def get_cv_splits(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        n_splits: int = 5
    ):
        """Generate stratified K-fold cross-validation splits.

        Args:
            X: Features
            y: Target
            n_splits: Number of folds

        Yields:
            train_idx, val_idx for each fold
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        for train_idx, val_idx in skf.split(X, y):
            yield train_idx, val_idx

    def save_indices(self, filepath: str):
        """Save split indices to JSON file."""
        indices = {
            'train_idx': self.train_idx_,
            'val_idx': self.val_idx_,
            'test_idx': self.test_idx_,
            'random_state': self.random_state,
            'split_sizes': {
                'train': self.train_size,
                'val': self.val_size,
                'test': self.test_size
            }
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(indices, f, indent=2)

    def load_indices(self, filepath: str):
        """Load split indices from JSON file."""
        with open(filepath, 'r') as f:
            indices = json.load(f)

        self.train_idx_ = indices['train_idx']
        self.val_idx_ = indices['val_idx']
        self.test_idx_ = indices['test_idx']
        self.random_state = indices['random_state']

        return self

    def apply_saved_split(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> Tuple:
        """Apply previously saved split indices."""
        if self.train_idx_ is None:
            raise ValueError("No saved indices. Call split() or load_indices() first.")

        if isinstance(X, pd.DataFrame):
            X_train = X.loc[self.train_idx_]
            X_val = X.loc[self.val_idx_]
            X_test = X.loc[self.test_idx_]
        else:
            X_train = X[self.train_idx_]
            X_val = X[self.val_idx_]
            X_test = X[self.test_idx_]

        if isinstance(y, pd.Series):
            y_train = y.loc[self.train_idx_].values
            y_val = y.loc[self.val_idx_].values
            y_test = y.loc[self.test_idx_].values
        else:
            y_train = y[self.train_idx_]
            y_val = y[self.val_idx_]
            y_test = y[self.test_idx_]

        return X_train, X_val, X_test, y_train, y_val, y_test


def get_split_summary(y_train, y_val, y_test) -> pd.DataFrame:
    """Get summary statistics for data splits."""
    summary = {
        'Split': ['Train', 'Validation', 'Test', 'Total'],
        'Samples': [len(y_train), len(y_val), len(y_test), len(y_train) + len(y_val) + len(y_test)],
        'Failures': [sum(y_train), sum(y_val), sum(y_test), sum(y_train) + sum(y_val) + sum(y_test)],
        'Failure Rate (%)': [
            sum(y_train) / len(y_train) * 100 if len(y_train) > 0 else 0,
            sum(y_val) / len(y_val) * 100 if len(y_val) > 0 else 0,
            sum(y_test) / len(y_test) * 100 if len(y_test) > 0 else 0,
            (sum(y_train) + sum(y_val) + sum(y_test)) / (len(y_train) + len(y_val) + len(y_test)) * 100
        ]
    }
    return pd.DataFrame(summary)
