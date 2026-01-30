"""SHAP analysis for model interpretability."""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import warnings


class SHAPAnalyzer:
    """SHAP-based model interpretation.

    Supports tree-based models (RF, XGBoost, LightGBM, CatBoost)
    and provides various visualization methods.
    """

    def __init__(self, model: Any, model_type: str = 'tree'):
        """Initialize SHAP analyzer.

        Args:
            model: Trained model
            model_type: 'tree' for tree-based, 'deep' for neural networks, 'linear' for linear models
        """
        self.model = model
        self.model_type = model_type

        self.explainer_ = None
        self.shap_values_ = None
        self.expected_value_ = None
        self.feature_names_ = None

    def compute_shap_values(
        self,
        X,
        feature_names: List[str] = None,
        check_additivity: bool = False
    ) -> np.ndarray:
        """Compute SHAP values for given data.

        Args:
            X: Features to explain
            feature_names: Feature names for plots
            check_additivity: Whether to check SHAP additivity

        Returns:
            SHAP values array
        """
        X_arr = X.values if hasattr(X, 'values') else X

        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X_arr.shape[1])]

        # Create explainer based on model type
        if self.model_type == 'tree':
            self.explainer_ = shap.TreeExplainer(self.model)
        elif self.model_type == 'deep':
            # For neural networks
            self.explainer_ = shap.DeepExplainer(self.model, X_arr[:100])
        elif self.model_type == 'linear':
            self.explainer_ = shap.LinearExplainer(self.model, X_arr)
        else:
            # Kernel explainer as fallback (slower)
            self.explainer_ = shap.KernelExplainer(
                self.model.predict_proba if hasattr(self.model, 'predict_proba') else self.model.predict,
                shap.sample(X_arr, 100)
            )

        # Compute SHAP values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.shap_values_ = self.explainer_.shap_values(X_arr, check_additivity=check_additivity)

        # Handle different output formats
        if isinstance(self.shap_values_, list):
            # For binary classification, use positive class
            self.shap_values_ = self.shap_values_[1] if len(self.shap_values_) > 1 else self.shap_values_[0]

        self.expected_value_ = self.explainer_.expected_value
        if isinstance(self.expected_value_, np.ndarray):
            self.expected_value_ = self.expected_value_[1] if len(self.expected_value_) > 1 else self.expected_value_[0]

        return self.shap_values_

    def get_feature_importance(self, top_n: int = None) -> pd.DataFrame:
        """Get feature importance from SHAP values.

        Args:
            top_n: Return only top N features

        Returns:
            DataFrame with feature importance
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        # Mean absolute SHAP value per feature
        importance = np.abs(self.shap_values_).mean(axis=0)

        df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': importance
        }).sort_values('importance', ascending=False)

        if top_n:
            return df.head(top_n)
        return df

    def plot_summary(
        self,
        X=None,
        plot_type: str = 'beeswarm',
        max_display: int = 15,
        output_path: str = None
    ):
        """Plot SHAP summary plot.

        Args:
            X: Features (required for beeswarm)
            plot_type: 'beeswarm', 'bar', or 'violin'
            max_display: Maximum features to display
            output_path: Path to save plot
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        plt.figure(figsize=(10, 8))

        if plot_type == 'beeswarm':
            X_arr = X.values if hasattr(X, 'values') else X
            shap.summary_plot(
                self.shap_values_,
                X_arr,
                feature_names=self.feature_names_,
                max_display=max_display,
                show=False
            )
        elif plot_type == 'bar':
            shap.summary_plot(
                self.shap_values_,
                feature_names=self.feature_names_,
                max_display=max_display,
                plot_type='bar',
                show=False
            )
        elif plot_type == 'violin':
            X_arr = X.values if hasattr(X, 'values') else X
            shap.summary_plot(
                self.shap_values_,
                X_arr,
                feature_names=self.feature_names_,
                max_display=max_display,
                plot_type='violin',
                show=False
            )

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_dependence(
        self,
        feature: str,
        X,
        interaction_feature: str = 'auto',
        output_path: str = None
    ):
        """Plot SHAP dependence plot for a feature.

        Args:
            feature: Feature name
            X: Features
            interaction_feature: Feature for interaction coloring
            output_path: Path to save plot
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        X_arr = X.values if hasattr(X, 'values') else X

        plt.figure(figsize=(10, 6))

        # Find feature index
        if feature in self.feature_names_:
            feature_idx = self.feature_names_.index(feature)
        else:
            feature_idx = int(feature) if feature.isdigit() else 0

        shap.dependence_plot(
            feature_idx,
            self.shap_values_,
            X_arr,
            feature_names=self.feature_names_,
            interaction_index=interaction_feature,
            show=False
        )

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_force(
        self,
        sample_idx: int,
        X,
        output_path: str = None
    ):
        """Plot SHAP force plot for a single prediction.

        Args:
            sample_idx: Index of sample to explain
            X: Features
            output_path: Path to save plot (HTML format)
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        X_arr = X.values if hasattr(X, 'values') else X

        force_plot = shap.force_plot(
            self.expected_value_,
            self.shap_values_[sample_idx],
            X_arr[sample_idx],
            feature_names=self.feature_names_,
            matplotlib=True,
            show=False
        )

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            if output_path.endswith('.html'):
                shap.save_html(output_path, force_plot)
            else:
                plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_waterfall(
        self,
        sample_idx: int,
        X,
        max_display: int = 10,
        output_path: str = None
    ):
        """Plot SHAP waterfall plot for a single prediction.

        Args:
            sample_idx: Index of sample to explain
            X: Features
            max_display: Maximum features to display
            output_path: Path to save plot
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        X_arr = X.values if hasattr(X, 'values') else X

        plt.figure(figsize=(10, 6))

        # Create Explanation object
        explanation = shap.Explanation(
            values=self.shap_values_[sample_idx],
            base_values=self.expected_value_,
            data=X_arr[sample_idx],
            feature_names=self.feature_names_
        )

        shap.plots.waterfall(explanation, max_display=max_display, show=False)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def explain_prediction(
        self,
        sample_idx: int,
        X,
        y_true: int = None,
        y_pred: int = None
    ) -> Dict:
        """Get detailed explanation for a single prediction.

        Args:
            sample_idx: Index of sample
            X: Features
            y_true: True label (optional)
            y_pred: Predicted label (optional)

        Returns:
            Dictionary with explanation details
        """
        if self.shap_values_ is None:
            raise ValueError("Call compute_shap_values() first")

        X_arr = X.values if hasattr(X, 'values') else X

        shap_vals = self.shap_values_[sample_idx]

        # Get top positive and negative contributors
        feature_contributions = pd.DataFrame({
            'feature': self.feature_names_,
            'value': X_arr[sample_idx],
            'shap_value': shap_vals
        }).sort_values('shap_value', key=abs, ascending=False)

        top_positive = feature_contributions[feature_contributions['shap_value'] > 0].head(5)
        top_negative = feature_contributions[feature_contributions['shap_value'] < 0].head(5)

        explanation = {
            'sample_idx': sample_idx,
            'base_value': float(self.expected_value_),
            'output_value': float(self.expected_value_ + shap_vals.sum()),
            'y_true': y_true,
            'y_pred': y_pred,
            'top_positive_contributors': top_positive.to_dict('records'),
            'top_negative_contributors': top_negative.to_dict('records'),
            'all_contributions': feature_contributions.to_dict('records')
        }

        return explanation

    def generate_report(
        self,
        X,
        output_dir: str,
        top_features: int = 10
    ):
        """Generate comprehensive SHAP analysis report.

        Args:
            X: Features
            output_dir: Directory to save all plots
            top_features: Number of top features to analyze
        """
        if self.shap_values_ is None:
            self.compute_shap_values(X)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 1. Summary plots
        self.plot_summary(X, plot_type='beeswarm', output_path=str(output_path / 'shap_beeswarm.png'))
        self.plot_summary(X, plot_type='bar', output_path=str(output_path / 'shap_bar.png'))

        # 2. Dependence plots for top features
        importance = self.get_feature_importance()
        top_features_list = importance.head(top_features)['feature'].tolist()

        for feat in top_features_list:
            self.plot_dependence(
                feat, X,
                output_path=str(output_path / f'shap_dependence_{feat}.png')
            )

        # 3. Save feature importance
        importance.to_csv(output_path / 'shap_feature_importance.csv', index=False)

        print(f"SHAP report generated in {output_dir}")


def compute_shap_values(model, X, feature_names: List[str] = None) -> Tuple[np.ndarray, pd.DataFrame]:
    """Convenience function for quick SHAP analysis.

    Args:
        model: Trained model
        X: Features
        feature_names: Feature names

    Returns:
        shap_values, feature_importance_df
    """
    analyzer = SHAPAnalyzer(model)
    shap_values = analyzer.compute_shap_values(X, feature_names)
    importance = analyzer.get_feature_importance()

    return shap_values, importance
