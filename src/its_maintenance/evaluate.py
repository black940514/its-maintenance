"""Evaluation metrics and visualization for predictive maintenance models."""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def evaluate_failure_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None
) -> dict:
    """Evaluate failure prediction model.

    Args:
        y_true: True labels (0/1)
        y_pred: Predicted labels (0/1)
        y_prob: Prediction probabilities (optional)

    Returns:
        Dictionary with metrics: accuracy, precision, recall, f1, auc_roc
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }

    if y_prob is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['auc_roc'] = None

    return metrics


def evaluate_rul_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate RUL prediction model.

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values

    Returns:
        Dictionary with metrics: rmse, mae, r2, mape
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # MAPE with protection against division by zero
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = None

    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }


def plot_failure_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_dir: str
) -> None:
    """Generate failure prediction plots.

    Creates:
    - Confusion matrix heatmap
    - ROC curve
    - Precision-Recall curve
    """
    os.makedirs(output_dir, exist_ok=True)

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Normal', 'Failure'],
        yticklabels=['Normal', 'Failure'],
        ax=axes[0]
    )
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # 2. ROC Curve
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        axes[1].plot(fpr, tpr, 'b-', label=f'AUC = {auc:.3f}')
        axes[1].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend(loc='lower right')
    else:
        axes[1].text(0.5, 0.5, 'No probability data', ha='center', va='center')
        axes[1].set_title('ROC Curve (N/A)')

    # 3. Precision-Recall Curve
    if y_prob is not None:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        axes[2].plot(recall, precision, 'g-')
        axes[2].set_xlabel('Recall')
        axes[2].set_ylabel('Precision')
        axes[2].set_title('Precision-Recall Curve')
        axes[2].set_xlim([0, 1])
        axes[2].set_ylim([0, 1])
    else:
        axes[2].text(0.5, 0.5, 'No probability data', ha='center', va='center')
        axes[2].set_title('Precision-Recall Curve (N/A)')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'failure_results.png'), dpi=150)
    plt.close()


def plot_rul_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str
) -> None:
    """Generate RUL prediction plots.

    Creates:
    - Actual vs Predicted scatter plot
    - Residual distribution
    - Error over RUL range
    """
    os.makedirs(output_dir, exist_ok=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Actual vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([0, max_val], [0, max_val], 'r--', label='Perfect')
    axes[0].set_xlabel('Actual RUL (hours)')
    axes[0].set_ylabel('Predicted RUL (hours)')
    axes[0].set_title('Actual vs Predicted RUL')
    axes[0].legend()

    # 2. Residual Distribution
    residuals = y_pred - y_true
    axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_xlabel('Residual (Predicted - Actual)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Residual Distribution\nMean: {residuals.mean():.1f}, Std: {residuals.std():.1f}')

    # 3. Error vs Actual RUL
    abs_error = np.abs(residuals)
    axes[2].scatter(y_true, abs_error, alpha=0.5, s=20)
    axes[2].set_xlabel('Actual RUL (hours)')
    axes[2].set_ylabel('Absolute Error (hours)')
    axes[2].set_title('Error vs Actual RUL')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rul_results.png'), dpi=150)
    plt.close()


def plot_feature_importance(
    importance: dict[str, float],
    output_dir: str
) -> None:
    """Plot feature importance bar chart.

    Args:
        importance: Dictionary mapping feature names to importance scores
        output_dir: Directory to save plot
    """
    os.makedirs(output_dir, exist_ok=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort by importance
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    features = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(features)))
    bars = ax.barh(features, values, color=colors)
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance (Ensemble Average)')
    ax.invert_yaxis()

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=150)
    plt.close()


def print_summary(failure_metrics: dict, rul_metrics: dict) -> None:
    """Print summary of model evaluation results."""
    print("\n" + "=" * 50)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 50)

    print("\n[Failure Prediction Model]")
    print(f"  Accuracy:  {failure_metrics['accuracy']:.4f}")
    print(f"  Precision: {failure_metrics['precision']:.4f}")
    print(f"  Recall:    {failure_metrics['recall']:.4f}")
    print(f"  F1 Score:  {failure_metrics['f1']:.4f}")
    if failure_metrics.get('auc_roc'):
        print(f"  AUC-ROC:   {failure_metrics['auc_roc']:.4f}")

    print("\n[RUL Prediction Model]")
    print(f"  RMSE:      {rul_metrics['rmse']:.2f} hours")
    print(f"  MAE:       {rul_metrics['mae']:.2f} hours")
    print(f"  R² Score:  {rul_metrics['r2']:.4f}")
    if rul_metrics.get('mape'):
        print(f"  MAPE:      {rul_metrics['mape']:.2f}%")

    print("\n" + "=" * 50)
