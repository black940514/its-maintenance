"""Final evaluation module for failure prediction models."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from pathlib import Path
from typing import Dict, Tuple, Any, Optional
import json


class FinalEvaluator:
    """Comprehensive model evaluation for failure prediction.

    Provides:
    - All standard classification metrics
    - Confusion matrix analysis
    - Error analysis (FP/FN breakdown)
    - Performance visualization
    """

    def __init__(self, model: Any):
        """Initialize evaluator.

        Args:
            model: Trained model with predict and predict_proba methods
        """
        self.model = model

        self.y_true_ = None
        self.y_pred_ = None
        self.y_proba_ = None
        self.metrics_ = None
        self.error_analysis_ = None

    def evaluate(
        self,
        X_test,
        y_test,
        threshold: float = 0.5
    ) -> Dict:
        """Evaluate model on test set.

        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Classification threshold

        Returns:
            Dictionary with all metrics
        """
        X_arr = X_test.values if hasattr(X_test, 'values') else X_test
        y_arr = y_test.values if hasattr(y_test, 'values') else y_test

        # Get predictions
        self.y_proba_ = self.model.predict_proba(X_arr)[:, 1]
        self.y_pred_ = (self.y_proba_ >= threshold).astype(int)
        self.y_true_ = y_arr

        # Compute metrics
        self.metrics_ = {
            'accuracy': accuracy_score(y_arr, self.y_pred_),
            'precision': precision_score(y_arr, self.y_pred_, zero_division=0),
            'recall': recall_score(y_arr, self.y_pred_, zero_division=0),
            'f1': f1_score(y_arr, self.y_pred_, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, self.y_proba_) if len(np.unique(y_arr)) > 1 else 0,
            'threshold': threshold,
            'n_samples': len(y_arr),
            'n_positive': int(np.sum(y_arr == 1)),
            'n_negative': int(np.sum(y_arr == 0)),
            'n_predicted_positive': int(np.sum(self.y_pred_ == 1)),
            'n_predicted_negative': int(np.sum(self.y_pred_ == 0))
        }

        # Confusion matrix breakdown
        cm = confusion_matrix(y_arr, self.y_pred_)
        self.metrics_['confusion_matrix'] = cm.tolist()
        self.metrics_['true_negatives'] = int(cm[0, 0])
        self.metrics_['false_positives'] = int(cm[0, 1])
        self.metrics_['false_negatives'] = int(cm[1, 0])
        self.metrics_['true_positives'] = int(cm[1, 1])

        # Additional metrics
        if self.metrics_['true_positives'] + self.metrics_['false_negatives'] > 0:
            self.metrics_['sensitivity'] = self.metrics_['recall']
        else:
            self.metrics_['sensitivity'] = 0

        if self.metrics_['true_negatives'] + self.metrics_['false_positives'] > 0:
            self.metrics_['specificity'] = self.metrics_['true_negatives'] / (
                self.metrics_['true_negatives'] + self.metrics_['false_positives']
            )
        else:
            self.metrics_['specificity'] = 0

        return self.metrics_

    def analyze_errors(
        self,
        X_test,
        feature_names: list = None
    ) -> Dict:
        """Analyze false positives and false negatives."""
        if self.y_true_ is None:
            raise ValueError("Call evaluate() first")

        X_arr = X_test.values if hasattr(X_test, 'values') else X_test

        if feature_names is None:
            if hasattr(X_test, 'columns'):
                feature_names = list(X_test.columns)
            else:
                feature_names = [f'feature_{i}' for i in range(X_arr.shape[1])]

        fp_mask = (self.y_pred_ == 1) & (self.y_true_ == 0)
        fn_mask = (self.y_pred_ == 0) & (self.y_true_ == 1)
        tp_mask = (self.y_pred_ == 1) & (self.y_true_ == 1)
        tn_mask = (self.y_pred_ == 0) & (self.y_true_ == 0)

        def compute_stats(mask):
            if np.sum(mask) == 0:
                return {}
            subset = X_arr[mask]
            return {
                'count': int(np.sum(mask)),
                'mean': subset.mean(axis=0).tolist(),
                'std': subset.std(axis=0).tolist()
            }

        self.error_analysis_ = {
            'false_positives': {
                'indices': np.where(fp_mask)[0].tolist(),
                'probabilities': self.y_proba_[fp_mask].tolist() if np.sum(fp_mask) > 0 else [],
                'stats': compute_stats(fp_mask)
            },
            'false_negatives': {
                'indices': np.where(fn_mask)[0].tolist(),
                'probabilities': self.y_proba_[fn_mask].tolist() if np.sum(fn_mask) > 0 else [],
                'stats': compute_stats(fn_mask)
            },
            'true_positives': {
                'indices': np.where(tp_mask)[0].tolist()[:10],
                'stats': compute_stats(tp_mask)
            },
            'true_negatives': {
                'indices': np.where(tn_mask)[0].tolist()[:10],
                'stats': compute_stats(tn_mask)
            },
            'feature_names': feature_names
        }

        if np.sum(fp_mask) > 0 and np.sum(tn_mask) > 0:
            fp_mean = X_arr[fp_mask].mean(axis=0)
            tn_mean = X_arr[tn_mask].mean(axis=0)
            diff = fp_mean - tn_mean
            self.error_analysis_['fp_vs_tn_diff'] = {
                feature_names[i]: float(diff[i])
                for i in np.argsort(np.abs(diff))[::-1][:5]
            }

        if np.sum(fn_mask) > 0 and np.sum(tp_mask) > 0:
            fn_mean = X_arr[fn_mask].mean(axis=0)
            tp_mean = X_arr[tp_mask].mean(axis=0)
            diff = fn_mean - tp_mean
            self.error_analysis_['fn_vs_tp_diff'] = {
                feature_names[i]: float(diff[i])
                for i in np.argsort(np.abs(diff))[::-1][:5]
            }

        return self.error_analysis_

    def plot_confusion_matrix(self, output_path: str = None, figsize: tuple = (8, 6)):
        """Plot confusion matrix heatmap."""
        if self.metrics_ is None:
            raise ValueError("Call evaluate() first")

        cm = np.array(self.metrics_['confusion_matrix'])

        plt.figure(figsize=figsize)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Failure'],
            yticklabels=['Normal', 'Failure']
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_roc_curve(self, output_path: str = None, figsize: tuple = (8, 6)):
        """Plot ROC curve."""
        if self.y_proba_ is None:
            raise ValueError("Call evaluate() first")

        fpr, tpr, _ = roc_curve(self.y_true_, self.y_proba_)
        auc = self.metrics_['roc_auc']

        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_precision_recall_curve(self, output_path: str = None, figsize: tuple = (8, 6)):
        """Plot Precision-Recall curve."""
        if self.y_proba_ is None:
            raise ValueError("Call evaluate() first")

        precision, recall, _ = precision_recall_curve(self.y_true_, self.y_proba_)

        plt.figure(figsize=figsize)
        plt.plot(recall, precision, 'g-', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        plt.close()

    def generate_report(
        self,
        X_test,
        y_test,
        output_dir: str,
        feature_names: list = None,
        threshold: float = 0.5
    ) -> Dict:
        """Generate comprehensive evaluation report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        metrics = self.evaluate(X_test, y_test, threshold)
        error_analysis = self.analyze_errors(X_test, feature_names)

        self.plot_confusion_matrix(str(output_path / 'confusion_matrix.png'))
        self.plot_roc_curve(str(output_path / 'roc_curve.png'))
        self.plot_precision_recall_curve(str(output_path / 'pr_curve.png'))

        report = classification_report(self.y_true_, self.y_pred_, target_names=['Normal', 'Failure'])

        with open(output_path / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        with open(output_path / 'error_analysis.json', 'w') as f:
            json.dump(error_analysis, f, indent=2, default=str)

        with open(output_path / 'classification_report.txt', 'w') as f:
            f.write("Classification Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)

        print(f"\nEvaluation Report Generated in {output_dir}")
        print("=" * 50)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"AUC-ROC:   {metrics['roc_auc']:.4f}")
        print("=" * 50)

        return {
            'metrics': metrics,
            'error_analysis': error_analysis,
            'classification_report': report
        }


def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> Dict:
    """Convenience function for quick evaluation."""
    evaluator = FinalEvaluator(model)
    return evaluator.evaluate(X_test, y_test, threshold)


def compare_models(
    models: Dict[str, Any],
    X_test,
    y_test
) -> pd.DataFrame:
    """Compare multiple models."""
    results = []

    for name, model in models.items():
        evaluator = FinalEvaluator(model)
        metrics = evaluator.evaluate(X_test, y_test)

        results.append({
            'Model': name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1': metrics['f1'],
            'AUC-ROC': metrics['roc_auc']
        })

    return pd.DataFrame(results).sort_values('F1', ascending=False)
