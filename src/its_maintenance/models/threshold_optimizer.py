"""Threshold optimization for binary classification."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, roc_curve, precision_recall_curve
)
from pathlib import Path
from typing import Dict, Tuple, Optional, Callable


class ThresholdOptimizer:
    """Optimize classification threshold for various objectives.

    Supports:
    - F1 optimization
    - Precision-Recall trade-off
    - Cost-sensitive optimization
    - Custom metric optimization
    """

    def __init__(self):
        self.optimal_threshold_ = None
        self.optimal_metrics_ = None
        self.threshold_metrics_ = None

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        metric: str = 'f1',
        n_thresholds: int = 100
    ) -> Tuple[float, float]:
        """Find optimal threshold for given metric.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            metric: 'f1', 'precision', 'recall', 'accuracy', or 'youden'
            n_thresholds: Number of thresholds to evaluate

        Returns:
            optimal_threshold, optimal_score
        """
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        scores = []

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)

            if metric == 'f1':
                score = f1_score(y_true, y_pred, zero_division=0)
            elif metric == 'precision':
                score = precision_score(y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred, zero_division=0)
            elif metric == 'accuracy':
                score = accuracy_score(y_true, y_pred)
            elif metric == 'youden':
                # Youden's J statistic: sensitivity + specificity - 1
                fpr, tpr, _ = roc_curve(y_true, y_proba)
                youden = tpr - fpr
                idx = np.argmax(youden)
                score = youden[idx]
            else:
                raise ValueError(f"Unknown metric: {metric}")

            scores.append(score)

        scores = np.array(scores)
        optimal_idx = np.argmax(scores)

        self.optimal_threshold_ = thresholds[optimal_idx]
        self.optimal_metrics_ = {
            'threshold': self.optimal_threshold_,
            'score': scores[optimal_idx],
            'metric': metric
        }

        return self.optimal_threshold_, scores[optimal_idx]

    def find_threshold_for_recall(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        min_recall: float = 0.8
    ) -> Tuple[float, Dict]:
        """Find threshold that achieves minimum recall while maximizing precision.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            min_recall: Minimum required recall

        Returns:
            threshold, metrics_dict
        """
        thresholds = np.linspace(0.01, 0.99, 100)
        best_threshold = 0.5
        best_precision = 0
        best_metrics = None

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            recall = recall_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)

            if recall >= min_recall and precision > best_precision:
                best_threshold = thresh
                best_precision = precision
                best_metrics = {
                    'threshold': thresh,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1_score(y_true, y_pred, zero_division=0)
                }

        if best_metrics is None:
            # If no threshold achieves min_recall, find closest
            recalls = []
            for thresh in thresholds:
                y_pred = (y_proba >= thresh).astype(int)
                recalls.append(recall_score(y_true, y_pred, zero_division=0))

            idx = np.argmin(np.abs(np.array(recalls) - min_recall))
            best_threshold = thresholds[idx]
            y_pred = (y_proba >= best_threshold).astype(int)
            best_metrics = {
                'threshold': best_threshold,
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recalls[idx],
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'note': f'Could not achieve {min_recall} recall'
            }

        self.optimal_threshold_ = best_threshold
        self.optimal_metrics_ = best_metrics

        return best_threshold, best_metrics

    def find_cost_sensitive_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        fp_cost: float = 1.0,
        fn_cost: float = 10.0
    ) -> Tuple[float, Dict]:
        """Find threshold that minimizes total cost.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            fp_cost: Cost of false positive
            fn_cost: Cost of false negative (usually higher for failure prediction)

        Returns:
            threshold, metrics_dict
        """
        thresholds = np.linspace(0.01, 0.99, 100)
        costs = []

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)

            fp = np.sum((y_pred == 1) & (y_true == 0))
            fn = np.sum((y_pred == 0) & (y_true == 1))

            total_cost = fp * fp_cost + fn * fn_cost
            costs.append(total_cost)

        costs = np.array(costs)
        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]

        y_pred = (y_proba >= optimal_threshold).astype(int)

        metrics = {
            'threshold': optimal_threshold,
            'total_cost': costs[optimal_idx],
            'fp_cost': fp_cost,
            'fn_cost': fn_cost,
            'n_fp': np.sum((y_pred == 1) & (y_true == 0)),
            'n_fn': np.sum((y_pred == 0) & (y_true == 1)),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }

        self.optimal_threshold_ = optimal_threshold
        self.optimal_metrics_ = metrics

        return optimal_threshold, metrics

    def compute_threshold_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_thresholds: int = 50
    ) -> pd.DataFrame:
        """Compute metrics at various thresholds.

        Returns DataFrame with metrics at each threshold.
        """
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        results = []

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)

            results.append({
                'threshold': thresh,
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'n_positive': np.sum(y_pred),
                'n_negative': np.sum(y_pred == 0)
            })

        self.threshold_metrics_ = pd.DataFrame(results)
        return self.threshold_metrics_

    def plot_threshold_curves(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        output_path: str = None,
        figsize: tuple = (12, 5)
    ):
        """Plot threshold vs metrics curves."""
        # Compute metrics if not already done
        if self.threshold_metrics_ is None:
            self.compute_threshold_metrics(y_true, y_proba)

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Plot 1: Precision, Recall, F1 vs Threshold
        ax1 = axes[0]
        df = self.threshold_metrics_

        ax1.plot(df['threshold'], df['precision'], 'b-', label='Precision')
        ax1.plot(df['threshold'], df['recall'], 'r-', label='Recall')
        ax1.plot(df['threshold'], df['f1'], 'g-', linewidth=2, label='F1')

        if self.optimal_threshold_:
            ax1.axvline(x=self.optimal_threshold_, color='purple', linestyle='--',
                       label=f'Optimal ({self.optimal_threshold_:.3f})')

        ax1.set_xlabel('Threshold')
        ax1.set_ylabel('Score')
        ax1.set_title('Metrics vs Classification Threshold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])

        # Plot 2: Precision-Recall Curve
        ax2 = axes[1]
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ax2.plot(recall, precision, 'b-')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1])

        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()
        return fig


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """Convenience function for quick threshold optimization."""
    optimizer = ThresholdOptimizer()
    return optimizer.find_optimal_threshold(y_true, y_proba, metric)


def apply_threshold(y_proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Apply threshold to probabilities."""
    return (y_proba >= threshold).astype(int)
