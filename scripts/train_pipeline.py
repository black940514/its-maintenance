#!/usr/bin/env python
"""HDD Failure Prediction Training Pipeline.

This script implements a complete training pipeline with:
1. Data loading and preprocessing
2. Feature engineering
3. Optuna hyperparameter tuning
4. Model training and evaluation
5. Model export

Usage:
    python train_pipeline.py --sample_size 100000 --n_trials 50
    python train_pipeline.py --tune --model lightgbm
"""

import sys
import os
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, recall_score, precision_score, roc_auc_score
)

from its_maintenance.data import load_backblaze_data
from its_maintenance.preprocessing import FailurePredictionPreprocessor
from its_maintenance.feature_engineering import FailureFeatureEngineer
from its_maintenance.data_split import DataSplitter
from its_maintenance.imbalance import ImbalanceHandler
from its_maintenance.models.lightgbm_model import FailureLightGBM
from its_maintenance.models.xgboost_model import FailureXGBoost
from its_maintenance.models.catboost_model import FailureCatBoost
from its_maintenance.models.random_forest import FailureRandomForest
from its_maintenance.models.ensemble import VotingEnsemble
from its_maintenance.models.threshold_optimizer import ThresholdOptimizer
from its_maintenance.tuning.optuna_tuner import OptunaModelTuner, tune_failure_model


class FailurePredictionPipeline:
    """Complete failure prediction pipeline."""

    def __init__(
        self,
        sample_size: int = 100000,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42,
        output_dir: str = None
    ):
        self.sample_size = sample_size
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(__file__), '..', 'outputs'
        )
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        # Pipeline components
        self.preprocessor = None
        self.feature_engineer = None
        self.splitter = None
        self.imbalance_handler = None
        self.best_model = None
        self.best_model_type = None
        self.optimal_threshold = 0.5

        # Data
        self.df = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.feature_names = None

        # Results
        self.results = {}

    def load_data(self) -> pd.DataFrame:
        """Step 1: Load Backblaze HDD data."""
        print("\n" + "=" * 60)
        print("[1/7] Loading Backblaze HDD Data")
        print("=" * 60)

        self.df = load_backblaze_data(sample_size=self.sample_size)

        print(f"  Records: {len(self.df):,}")
        print(f"  Features: {len(self.df.columns)}")
        print(f"  Failure rate: {self.df['failure'].mean() * 100:.4f}%")
        print(f"  Failures: {self.df['failure'].sum():,} / {len(self.df):,}")

        return self.df

    def preprocess(self) -> Tuple:
        """Step 2: Preprocess and engineer features."""
        print("\n" + "=" * 60)
        print("[2/7] Preprocessing & Feature Engineering")
        print("=" * 60)

        # Separate features and target
        exclude_cols = ['failure', 'equipment_id', 'equipment_model', 'failure_type', 'rul_hours']
        feature_cols = [col for col in self.df.columns if col not in exclude_cols]

        X = self.df[feature_cols].copy()
        y = self.df['failure'].copy()

        print(f"  Original features: {len(feature_cols)}")

        # Preprocessing
        self.preprocessor = FailurePredictionPreprocessor(
            outlier_strategy='cap',
            scaler_type='standard',
            imputer_strategy='median'
        )
        X_processed = self.preprocessor.fit_transform(X)
        X_processed = pd.DataFrame(X_processed, columns=feature_cols)

        print(f"  After preprocessing: {X_processed.shape}")

        # Feature engineering
        self.feature_engineer = FailureFeatureEngineer()
        X_engineered = self.feature_engineer.fit_transform(X_processed)

        self.feature_names = list(X_engineered.columns)
        print(f"  After feature engineering: {len(self.feature_names)} features")

        return X_engineered, y

    def split_data(self, X: pd.DataFrame, y: pd.Series):
        """Step 3: Split data into train/val/test."""
        print("\n" + "=" * 60)
        print("[3/7] Data Splitting")
        print("=" * 60)

        self.splitter = DataSplitter(
            test_size=self.test_size,
            val_size=self.val_size,
            random_state=self.random_state
        )

        self.X_train, self.X_val, self.X_test, \
        self.y_train, self.y_val, self.y_test = self.splitter.split(X, y)

        print(f"  Train: {len(self.X_train):,} samples ({self.y_train.mean()*100:.4f}% failure)")
        print(f"  Val:   {len(self.X_val):,} samples ({self.y_val.mean()*100:.4f}% failure)")
        print(f"  Test:  {len(self.X_test):,} samples ({self.y_test.mean()*100:.4f}% failure)")

    def handle_imbalance(self, strategy: str = 'smote'):
        """Step 4: Handle class imbalance."""
        print("\n" + "=" * 60)
        print("[4/7] Handling Class Imbalance")
        print("=" * 60)

        self.imbalance_handler = ImbalanceHandler(
            strategy=strategy,
            random_state=self.random_state
        )

        X_balanced, y_balanced = self.imbalance_handler.fit_resample(
            self.X_train, self.y_train
        )

        print(f"  Strategy: {strategy.upper()}")
        print(f"  Before: {len(self.X_train):,} samples ({self.y_train.mean()*100:.2f}% failure)")
        print(f"  After:  {len(X_balanced):,} samples ({y_balanced.mean()*100:.2f}% failure)")

        return X_balanced, y_balanced

    def tune_and_train(
        self,
        X_train_balanced: np.ndarray,
        y_train_balanced: np.ndarray,
        n_trials: int = 50,
        model_types: list = None
    ):
        """Step 5: Tune hyperparameters and train models."""
        print("\n" + "=" * 60)
        print("[5/7] Hyperparameter Tuning & Training")
        print("=" * 60)

        if model_types is None:
            model_types = ['lightgbm', 'xgboost', 'catboost']

        # Tune and find best model
        self.best_model, tuning_results = tune_failure_model(
            X_train_balanced,
            y_train_balanced,
            model_types=model_types,
            n_trials=n_trials,
            cv_folds=5,
            metric='f1',
            random_state=self.random_state,
            verbose=True
        )

        self.best_model_type = tuning_results['best_model_type']
        self.results['tuning'] = {
            'best_model_type': self.best_model_type,
            'best_cv_score': tuning_results['best_score'],
            'model_results': {
                k: {'best_score': v['best_score'], 'best_params': v['best_params']}
                for k, v in tuning_results['all_results'].items()
            }
        }

        print(f"\n  Best Model: {self.best_model_type.upper()}")
        print(f"  Best CV F1: {tuning_results['best_score']:.4f}")

    def optimize_threshold(self):
        """Step 6: Optimize classification threshold."""
        print("\n" + "=" * 60)
        print("[6/7] Threshold Optimization")
        print("=" * 60)

        # Get validation predictions
        y_val_proba = self.best_model.predict_proba(self.X_val)[:, 1]

        optimizer = ThresholdOptimizer()
        self.optimal_threshold, optimal_score = optimizer.find_optimal_threshold(
            self.y_val.values if hasattr(self.y_val, 'values') else self.y_val,
            y_val_proba,
            metric='f1'
        )

        print(f"  Optimal Threshold: {self.optimal_threshold:.3f}")
        print(f"  Optimal F1 (val): {optimal_score:.4f}")

        self.results['threshold'] = {
            'optimal_threshold': self.optimal_threshold,
            'optimal_val_f1': optimal_score
        }

    def evaluate(self) -> Dict:
        """Step 7: Final evaluation on test set."""
        print("\n" + "=" * 60)
        print("[7/7] Final Evaluation (Test Set)")
        print("=" * 60)

        # Predictions
        y_test_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        y_test_pred = (y_test_proba >= self.optimal_threshold).astype(int)

        # Metrics
        f1 = f1_score(self.y_test, y_test_pred, zero_division=0)
        recall = recall_score(self.y_test, y_test_pred, zero_division=0)
        precision = precision_score(self.y_test, y_test_pred, zero_division=0)
        auc = roc_auc_score(self.y_test, y_test_proba)

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        tn, fp, fn, tp = cm.ravel()

        print(f"\n  Test Set Results:")
        print(f"  {'='*40}")
        print(f"  F1 Score:  {f1:.4f} {'✓' if f1 >= 0.70 else '✗'} (target: >= 0.70)")
        print(f"  AUC-ROC:   {auc:.4f} {'✓' if auc >= 0.85 else '✗'} (target: >= 0.85)")
        print(f"  Recall:    {recall:.4f} {'✓' if recall >= 0.70 else '✗'} (target: >= 0.70)")
        print(f"  Precision: {precision:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"  TN: {tn:,} | FP: {fp:,}")
        print(f"  FN: {fn:,} | TP: {tp:,}")

        self.results['evaluation'] = {
            'f1_score': f1,
            'auc_roc': auc,
            'recall': recall,
            'precision': precision,
            'confusion_matrix': {
                'tn': int(tn), 'fp': int(fp),
                'fn': int(fn), 'tp': int(tp)
            },
            'threshold': self.optimal_threshold,
            'model_type': self.best_model_type
        }

        return self.results['evaluation']

    def save_model(self):
        """Save trained model and pipeline components."""
        print("\n" + "=" * 60)
        print("Saving Model & Artifacts")
        print("=" * 60)

        models_dir = Path(self.output_dir) / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save model
        model_path = models_dir / f'{self.best_model_type}_model_{timestamp}.joblib'
        joblib.dump(self.best_model, model_path)
        print(f"  Model: {model_path}")

        # Save preprocessor
        preprocessor_path = models_dir / f'preprocessor_{timestamp}.joblib'
        joblib.dump(self.preprocessor, preprocessor_path)
        print(f"  Preprocessor: {preprocessor_path}")

        # Save feature engineer
        fe_path = models_dir / f'feature_engineer_{timestamp}.joblib'
        joblib.dump(self.feature_engineer, fe_path)
        print(f"  Feature Engineer: {fe_path}")

        # Save metadata
        metadata = {
            'timestamp': timestamp,
            'model_type': self.best_model_type,
            'optimal_threshold': self.optimal_threshold,
            'feature_names': self.feature_names,
            'sample_size': self.sample_size,
            'results': self.results
        }
        metadata_path = models_dir / f'metadata_{timestamp}.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"  Metadata: {metadata_path}")

        # Save as 'latest' for easy loading
        latest_dir = models_dir / 'latest'
        latest_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.best_model, latest_dir / 'model.joblib')
        joblib.dump(self.preprocessor, latest_dir / 'preprocessor.joblib')
        joblib.dump(self.feature_engineer, latest_dir / 'feature_engineer.joblib')
        with open(latest_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"  Latest: {latest_dir}")

    def run(
        self,
        n_trials: int = 50,
        model_types: list = None,
        imbalance_strategy: str = 'smote',
        save: bool = True
    ):
        """Run complete pipeline."""
        print("\n" + "=" * 60)
        print("  HDD Failure Prediction Training Pipeline")
        print("=" * 60)

        # 1. Load data
        self.load_data()

        # 2. Preprocess
        X, y = self.preprocess()

        # 3. Split
        self.split_data(X, y)

        # 4. Handle imbalance
        X_balanced, y_balanced = self.handle_imbalance(imbalance_strategy)

        # 5. Tune and train
        self.tune_and_train(X_balanced, y_balanced, n_trials, model_types)

        # 6. Optimize threshold
        self.optimize_threshold()

        # 7. Evaluate
        metrics = self.evaluate()

        # Save
        if save:
            self.save_model()

        # Summary
        print("\n" + "=" * 60)
        print("  Pipeline Complete!")
        print("=" * 60)
        print(f"  Best Model: {self.best_model_type.upper()}")
        print(f"  Optimal Threshold: {self.optimal_threshold:.3f}")
        print(f"  Test F1: {metrics['f1_score']:.4f}")
        print(f"  Test AUC: {metrics['auc_roc']:.4f}")
        print(f"  Test Recall: {metrics['recall']:.4f}")

        goals_met = sum([
            metrics['f1_score'] >= 0.70,
            metrics['auc_roc'] >= 0.85,
            metrics['recall'] >= 0.70
        ])
        print(f"\n  Goals Met: {goals_met}/3")

        return self.results


def main():
    parser = argparse.ArgumentParser(description='HDD Failure Prediction Training Pipeline')
    parser.add_argument('--sample_size', type=int, default=100000,
                        help='Number of samples to load')
    parser.add_argument('--n_trials', type=int, default=50,
                        help='Number of Optuna trials per model')
    parser.add_argument('--models', nargs='+', default=['lightgbm', 'xgboost', 'catboost'],
                        help='Model types to tune')
    parser.add_argument('--imbalance', type=str, default='smote',
                        choices=['smote', 'adasyn', 'borderline_smote'],
                        help='Imbalance handling strategy')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory')
    parser.add_argument('--no_save', action='store_true',
                        help='Do not save model')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    pipeline = FailurePredictionPipeline(
        sample_size=args.sample_size,
        random_state=args.seed,
        output_dir=args.output_dir
    )

    results = pipeline.run(
        n_trials=args.n_trials,
        model_types=args.models,
        imbalance_strategy=args.imbalance,
        save=not args.no_save
    )


if __name__ == '__main__':
    main()
