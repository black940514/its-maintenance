#!/usr/bin/env python
"""HDD Failure Prediction Inference Script.

This script loads a trained model and makes predictions on new data.

Usage:
    python inference.py --input data.csv --output predictions.csv
    python inference.py --input data.csv --model_dir outputs/models/latest
"""

import sys
import os
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import joblib


class FailurePredictor:
    """Failure prediction inference class."""

    def __init__(self, model_dir: str = None):
        """Initialize predictor.

        Args:
            model_dir: Directory containing model artifacts.
                       If None, uses 'outputs/models/latest'
        """
        if model_dir is None:
            model_dir = os.path.join(
                os.path.dirname(__file__), '..', 'outputs', 'models', 'latest'
            )

        self.model_dir = Path(model_dir)

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self.model = None
        self.preprocessor = None
        self.feature_engineer = None
        self.metadata = None
        self.threshold = 0.5
        self.feature_names = None

        self._load_artifacts()

    def _load_artifacts(self):
        """Load model and pipeline components."""
        print(f"Loading model from: {self.model_dir}")

        # Load model
        model_path = self.model_dir / 'model.joblib'
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = joblib.load(model_path)
        print(f"  Model loaded: {type(self.model).__name__}")

        # Load preprocessor
        preprocessor_path = self.model_dir / 'preprocessor.joblib'
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
            print("  Preprocessor loaded")

        # Load feature engineer
        fe_path = self.model_dir / 'feature_engineer.joblib'
        if fe_path.exists():
            self.feature_engineer = joblib.load(fe_path)
            print("  Feature engineer loaded")

        # Load metadata
        metadata_path = self.model_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            self.threshold = self.metadata.get('optimal_threshold', 0.5)
            self.feature_names = self.metadata.get('feature_names', None)
            print(f"  Metadata loaded (threshold: {self.threshold:.3f})")

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess input data."""
        # Remove non-feature columns
        exclude_cols = ['failure', 'equipment_id', 'equipment_model', 'failure_type', 'rul_hours']
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        X = df[feature_cols].copy()

        # Apply preprocessing
        if self.preprocessor is not None:
            X_processed = self.preprocessor.transform(X)
            X_processed = pd.DataFrame(X_processed, columns=feature_cols)
        else:
            X_processed = X

        # Apply feature engineering
        if self.feature_engineer is not None:
            X_engineered = self.feature_engineer.transform(X_processed)
        else:
            X_engineered = X_processed

        return X_engineered

    def predict(
        self,
        df: pd.DataFrame,
        return_proba: bool = True,
        threshold: float = None
    ) -> pd.DataFrame:
        """Make predictions on input data.

        Args:
            df: Input DataFrame
            return_proba: Whether to include probabilities
            threshold: Custom threshold (uses optimal if None)

        Returns:
            DataFrame with predictions
        """
        if threshold is None:
            threshold = self.threshold

        # Preprocess
        X = self.preprocess(df)

        # Predict
        y_proba = self.model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        # Build result DataFrame
        result = pd.DataFrame({
            'prediction': y_pred,
            'risk_label': ['HIGH RISK' if p == 1 else 'Normal' for p in y_pred]
        })

        if return_proba:
            result['failure_probability'] = y_proba

        # Add original identifiers if present
        if 'equipment_id' in df.columns:
            result.insert(0, 'equipment_id', df['equipment_id'].values)

        return result

    def predict_batch(
        self,
        input_path: str,
        output_path: str = None,
        threshold: float = None
    ) -> pd.DataFrame:
        """Predict from file and optionally save results.

        Args:
            input_path: Path to input CSV
            output_path: Path to save predictions (optional)
            threshold: Custom threshold

        Returns:
            Predictions DataFrame
        """
        print(f"\nLoading data from: {input_path}")
        df = pd.read_csv(input_path)
        print(f"  Records: {len(df):,}")

        print("Making predictions...")
        predictions = self.predict(df, threshold=threshold)

        # Summary
        n_high_risk = (predictions['prediction'] == 1).sum()
        print(f"\nPrediction Summary:")
        print(f"  Total: {len(predictions):,}")
        print(f"  High Risk: {n_high_risk:,} ({n_high_risk/len(predictions)*100:.2f}%)")
        print(f"  Normal: {len(predictions) - n_high_risk:,}")

        if output_path:
            predictions.to_csv(output_path, index=False)
            print(f"\nPredictions saved to: {output_path}")

        return predictions

    def get_high_risk_equipment(
        self,
        df: pd.DataFrame,
        top_n: int = 10,
        threshold: float = None
    ) -> pd.DataFrame:
        """Get top high-risk equipment.

        Args:
            df: Input DataFrame
            top_n: Number of top equipment to return
            threshold: Custom threshold

        Returns:
            DataFrame with high-risk equipment sorted by probability
        """
        predictions = self.predict(df, return_proba=True, threshold=threshold)

        # Filter high risk
        high_risk = predictions[predictions['prediction'] == 1].copy()

        # Sort by probability
        high_risk = high_risk.sort_values('failure_probability', ascending=False)

        return high_risk.head(top_n)

    def explain_prediction(
        self,
        df: pd.DataFrame,
        idx: int = 0
    ) -> Dict:
        """Explain a single prediction (requires SHAP)."""
        try:
            import shap
        except ImportError:
            return {"error": "SHAP not installed"}

        X = self.preprocess(df)

        # Get prediction
        y_proba = self.model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= self.threshold).astype(int)

        # SHAP explanation
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class

        # Get feature contributions for the sample
        sample_shap = shap_values[idx]
        feature_names = self.feature_names or [f'feature_{i}' for i in range(len(sample_shap))]

        contributions = sorted(
            zip(feature_names, sample_shap),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10]

        return {
            'prediction': int(y_pred[idx]),
            'probability': float(y_proba[idx]),
            'threshold': self.threshold,
            'top_contributors': [
                {'feature': f, 'contribution': float(c)}
                for f, c in contributions
            ]
        }


def main():
    parser = argparse.ArgumentParser(description='HDD Failure Prediction Inference')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input CSV file path')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output CSV file path')
    parser.add_argument('--model_dir', '-m', type=str, default=None,
                        help='Model directory path')
    parser.add_argument('--threshold', '-t', type=float, default=None,
                        help='Custom classification threshold')
    parser.add_argument('--top_risk', type=int, default=None,
                        help='Show top N high-risk equipment')

    args = parser.parse_args()

    # Initialize predictor
    predictor = FailurePredictor(model_dir=args.model_dir)

    if args.top_risk:
        # Load and show top risk
        df = pd.read_csv(args.input)
        high_risk = predictor.get_high_risk_equipment(
            df, top_n=args.top_risk, threshold=args.threshold
        )
        print(f"\nTop {args.top_risk} High-Risk Equipment:")
        print(high_risk.to_string(index=False))
    else:
        # Standard batch prediction
        predictions = predictor.predict_batch(
            input_path=args.input,
            output_path=args.output,
            threshold=args.threshold
        )

        if args.output is None:
            print("\nFirst 10 predictions:")
            print(predictions.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
