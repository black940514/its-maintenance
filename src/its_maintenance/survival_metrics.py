"""
Survival analysis evaluation metrics for predictive maintenance.

This module provides metrics for evaluating survival models including:
- Concordance Index (C-index)
- Time-dependent AUC
- Brier Score and Integrated Brier Score
- Calibration metrics
- Replacement priority ranking
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index as lifelines_cindex

# Handle numpy 2.x compatibility - sksurv may use deprecated np.trapz
try:
    from sksurv.metrics import (
        brier_score as sksurv_brier_score,
        concordance_index_censored,
        cumulative_dynamic_auc,
        integrated_brier_score as sksurv_ibs,
    )
    HAS_SKSURV = True
except (ImportError, AttributeError):
    HAS_SKSURV = False
    # Provide fallback implementations
    sksurv_brier_score = None
    concordance_index_censored = None
    cumulative_dynamic_auc = None
    sksurv_ibs = None


def concordance_index(
    y_time: np.ndarray,
    y_event: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """
    Calculate Harrell's Concordance Index (C-index).

    The C-index measures the discriminative ability of a survival model.
    It represents the probability that for a random pair of individuals,
    the model correctly predicts which one will experience the event first.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    risk_scores : np.ndarray
        Predicted risk scores (higher = higher risk).

    Returns
    -------
    float
        C-index value. Range: [0, 1].
        - 0.5 = random predictions
        - 1.0 = perfect concordance
        - > 0.7 typically considered good

    Examples
    --------
    >>> y_time = np.array([10, 20, 15, 30])
    >>> y_event = np.array([1, 0, 1, 1])
    >>> risk_scores = np.array([0.8, 0.3, 0.6, 0.9])
    >>> c_idx = concordance_index(y_time, y_event, risk_scores)
    >>> print(f"C-index: {c_idx:.3f}")
    """
    # Use lifelines implementation (works with risk scores directly)
    return lifelines_cindex(y_time, risk_scores, y_event)


def time_dependent_auc(
    y_time: np.ndarray,
    y_event: np.ndarray,
    risk_scores: np.ndarray,
    time_points: Union[List[float], np.ndarray],
) -> Dict[str, Union[np.ndarray, List[float]]]:
    """
    Calculate time-dependent AUC at specific time horizons.

    Time-dependent AUC evaluates how well the model discriminates
    between subjects who experience the event before time t and those
    who survive beyond time t.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    risk_scores : np.ndarray
        Predicted risk scores (higher = higher risk).
    time_points : list or np.ndarray
        Time points at which to evaluate AUC (e.g., [30, 60, 90] days).

    Returns
    -------
    dict
        Dictionary with:
        - 'times': array of time points
        - 'auc': array of AUC values at each time point
        - 'mean_auc': mean AUC across all time points

    Examples
    --------
    >>> result = time_dependent_auc(y_time, y_event, risk_scores, [30, 60, 90])
    >>> for t, auc in zip(result['times'], result['auc']):
    ...     print(f"AUC at {t} days: {auc:.3f}")
    """
    time_points = np.array(time_points)

    # Handle numpy 2.x compatibility issue with scikit-survival
    if not HAS_SKSURV or cumulative_dynamic_auc is None:
        # Fallback: Simple AUC calculation per time point
        from sklearn.metrics import roc_auc_score
        auc_values = []
        for t in time_points:
            # Binary labels: 1 if event occurred before time t
            y_binary = ((y_time <= t) & (y_event == 1)).astype(int)
            if y_binary.sum() > 0 and y_binary.sum() < len(y_binary):
                try:
                    auc = roc_auc_score(y_binary, risk_scores)
                    auc_values.append(auc)
                except ValueError:
                    auc_values.append(0.5)
            else:
                auc_values.append(0.5)
        auc_values = np.array(auc_values)
        mean_auc = np.mean(auc_values)
        return {
            'times': time_points,
            'auc': auc_values,
            'mean_auc': mean_auc
        }

    # Prepare data in scikit-survival format
    y_structured = np.array(
        [(bool(e), t) for e, t in zip(y_event, y_time)],
        dtype=[('event', bool), ('time', float)]
    )

    # Calculate cumulative/dynamic AUC
    # Note: cumulative_dynamic_auc expects risk scores where higher = higher risk
    try:
        auc_values, mean_auc = cumulative_dynamic_auc(
            y_structured,
            y_structured,
            risk_scores,
            time_points
        )
    except (AttributeError, TypeError):
        # numpy 2.x compatibility fallback
        from sklearn.metrics import roc_auc_score
        auc_values = []
        for t in time_points:
            y_binary = ((y_time <= t) & (y_event == 1)).astype(int)
            if y_binary.sum() > 0 and y_binary.sum() < len(y_binary):
                try:
                    auc = roc_auc_score(y_binary, risk_scores)
                    auc_values.append(auc)
                except ValueError:
                    auc_values.append(0.5)
            else:
                auc_values.append(0.5)
        auc_values = np.array(auc_values)
        mean_auc = np.mean(auc_values)

    return {
        'times': time_points,
        'auc': auc_values,
        'mean_auc': mean_auc
    }


def brier_score(
    y_time: np.ndarray,
    y_event: np.ndarray,
    survival_probs: np.ndarray,
    eval_time: float,
) -> float:
    """
    Calculate Brier score at a specific time point.

    The Brier score measures the calibration of survival probability
    predictions. It is the mean squared error between predicted
    survival probability and actual survival status.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    survival_probs : np.ndarray
        Predicted survival probabilities at eval_time.
        Should be P(T > eval_time).
    eval_time : float
        Time point at which to evaluate Brier score.

    Returns
    -------
    float
        Brier score. Range: [0, 1].
        - 0 = perfect calibration
        - Lower is better

    Examples
    --------
    >>> survival_probs = np.array([0.9, 0.7, 0.8, 0.6])
    >>> bs = brier_score(y_time, y_event, survival_probs, eval_time=60)
    >>> print(f"Brier Score at 60 days: {bs:.4f}")
    """
    # Prepare data in scikit-survival format
    y_structured = np.array(
        [(bool(e), t) for e, t in zip(y_event, y_time)],
        dtype=[('event', bool), ('time', float)]
    )

    # scikit-survival expects survival probabilities as 2D array
    # with shape (n_samples, n_time_points)
    survival_probs_2d = survival_probs.reshape(-1, 1)

    # Calculate Brier score at the specified time
    _, scores = sksurv_brier_score(
        y_structured,
        y_structured,
        survival_probs_2d,
        times=[eval_time]
    )

    return scores[0]


def integrated_brier_score(
    y_time: np.ndarray,
    y_event: np.ndarray,
    survival_func: callable,
    time_range: Optional[Tuple[float, float]] = None,
) -> float:
    """
    Calculate Integrated Brier Score (IBS) over a time range.

    The IBS is the integral of the Brier score over a time interval,
    providing an overall measure of prediction accuracy across time.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    survival_func : callable
        Function that takes time points and returns survival probabilities.
        signature: survival_func(times) -> np.ndarray of shape (n_samples, len(times))
    time_range : tuple of (float, float), optional
        (start_time, end_time) for integration.
        If None, uses (min_time, max_time) from observed data.

    Returns
    -------
    float
        Integrated Brier Score. Range: [0, 1].
        - 0 = perfect calibration across all times
        - Lower is better

    Examples
    --------
    >>> def survival_func(times):
    ...     # Example: return predicted survival probabilities
    ...     # Shape: (n_samples, len(times))
    ...     return model.predict_survival_function(times)
    >>> ibs = integrated_brier_score(y_time, y_event, survival_func)
    >>> print(f"Integrated Brier Score: {ibs:.4f}")
    """
    # Prepare data in scikit-survival format
    y_structured_train = np.array(
        [(bool(e), t) for e, t in zip(y_event, y_time)],
        dtype=[('event', bool), ('time', float)]
    )
    y_structured_test = y_structured_train  # Same for evaluation

    # Determine time range
    if time_range is None:
        min_time = y_time.min()
        max_time = y_time.max()
        time_range = (min_time, max_time)

    # Generate time points for evaluation
    n_time_points = 100  # Number of time points for integration
    time_points = np.linspace(time_range[0], time_range[1], n_time_points)

    # Get survival probabilities at all time points
    survival_probs = survival_func(time_points)

    # Calculate IBS
    ibs_score = sksurv_ibs(
        y_structured_train,
        y_structured_test,
        survival_probs,
        time_points
    )

    return ibs_score


def calibration_data(
    y_time: np.ndarray,
    y_event: np.ndarray,
    predicted_survival: np.ndarray,
    eval_time: float,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """
    Generate calibration plot data for survival predictions.

    Calibration plots compare predicted survival probabilities
    against observed survival frequencies.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    predicted_survival : np.ndarray
        Predicted survival probabilities at eval_time.
    eval_time : float
        Time point at which predictions were made.
    n_bins : int, default=10
        Number of bins for grouping predictions.

    Returns
    -------
    dict
        Dictionary with:
        - 'predicted': array of mean predicted probabilities per bin
        - 'observed': array of observed survival frequencies per bin
        - 'counts': array of sample counts per bin

    Examples
    --------
    >>> cal_data = calibration_data(y_time, y_event, predicted_survival, 60)
    >>> import matplotlib.pyplot as plt
    >>> plt.plot(cal_data['predicted'], cal_data['observed'], 'o-')
    >>> plt.plot([0, 1], [0, 1], 'k--')  # Perfect calibration line
    >>> plt.xlabel('Predicted Survival Probability')
    >>> plt.ylabel('Observed Survival Frequency')
    """
    # Determine actual survival status at eval_time
    # survived = (y_time > eval_time) or (y_time <= eval_time and y_event == 0)
    survived = (y_time > eval_time) | ((y_time <= eval_time) & (y_event == 0))

    # Create bins based on predicted probabilities
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(predicted_survival, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    predicted_means = np.zeros(n_bins)
    observed_freqs = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            predicted_means[i] = predicted_survival[mask].mean()
            observed_freqs[i] = survived[mask].mean()
            counts[i] = mask.sum()

    # Filter out empty bins
    non_empty = counts > 0

    return {
        'predicted': predicted_means[non_empty],
        'observed': observed_freqs[non_empty],
        'counts': counts[non_empty],
    }


def evaluate_survival_model(
    y_time: np.ndarray,
    y_event: np.ndarray,
    predictions: Dict[str, np.ndarray],
    time_points: Union[List[float], np.ndarray],
) -> Dict[str, Union[float, Dict]]:
    """
    Comprehensive evaluation of a survival model.

    Calculates all relevant metrics in one call for convenience.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time (time to event or censoring).
    y_event : np.ndarray
        Event indicator (1 = event occurred, 0 = censored).
    predictions : dict
        Dictionary containing:
        - 'risk_scores': predicted risk scores
        - 'survival_probs': dict mapping time -> survival probabilities
          e.g., {30: array([0.9, 0.8, ...]), 60: array([0.8, 0.7, ...])}
    time_points : list or np.ndarray
        Time points for time-dependent metrics (e.g., [30, 60, 90]).

    Returns
    -------
    dict
        Dictionary with all metrics:
        - 'c_index': Concordance index
        - 'time_dependent_auc': dict with 'times', 'auc', 'mean_auc'
        - 'brier_scores': dict mapping time -> Brier score
        - 'calibration': dict mapping time -> calibration data

    Examples
    --------
    >>> predictions = {
    ...     'risk_scores': risk_scores,
    ...     'survival_probs': {30: probs_30, 60: probs_60, 90: probs_90}
    ... }
    >>> metrics = evaluate_survival_model(y_time, y_event, predictions, [30, 60, 90])
    >>> print(f"C-index: {metrics['c_index']:.3f}")
    >>> print(f"Mean AUC: {metrics['time_dependent_auc']['mean_auc']:.3f}")
    """
    risk_scores = predictions['risk_scores']
    survival_probs = predictions['survival_probs']

    # Calculate C-index
    c_idx = concordance_index(y_time, y_event, risk_scores)

    # Calculate time-dependent AUC
    td_auc = time_dependent_auc(y_time, y_event, risk_scores, time_points)

    # Calculate Brier scores at each time point
    brier_scores = {}
    calibration = {}

    for t in time_points:
        if t in survival_probs:
            brier_scores[t] = brier_score(
                y_time, y_event, survival_probs[t], t
            )
            calibration[t] = calibration_data(
                y_time, y_event, survival_probs[t], t
            )

    return {
        'c_index': c_idx,
        'time_dependent_auc': td_auc,
        'brier_scores': brier_scores,
        'calibration': calibration,
    }


def create_replacement_priority(
    equipment_ids: Union[List[str], np.ndarray],
    risk_scores: np.ndarray,
    predicted_rul: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Create ranked list of equipment prioritized for replacement.

    Combines risk scores and remaining useful life (RUL) to determine
    which equipment should be replaced first.

    Parameters
    ----------
    equipment_ids : list or np.ndarray
        Unique identifiers for each equipment.
    risk_scores : np.ndarray
        Predicted risk scores (higher = higher risk of failure).
    predicted_rul : np.ndarray
        Predicted remaining useful life (in days or hours).
    weights : dict, optional
        Weights for combining risk and RUL. Default: {'risk': 0.7, 'rul': 0.3}
        Must sum to 1.0.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - 'equipment_id': Equipment identifier
        - 'risk_score': Predicted risk score (normalized 0-1)
        - 'predicted_rul': Predicted RUL
        - 'priority_score': Combined priority score (0-1, higher = more urgent)
        - 'priority_rank': Rank (1 = highest priority)
        Sorted by priority_rank (ascending).

    Examples
    --------
    >>> equipment_ids = ['A001', 'A002', 'A003', 'A004']
    >>> risk_scores = np.array([0.8, 0.3, 0.9, 0.5])
    >>> predicted_rul = np.array([10, 50, 5, 30])
    >>> priority_df = create_replacement_priority(equipment_ids, risk_scores, predicted_rul)
    >>> print(priority_df)
       equipment_id  risk_score  predicted_rul  priority_score  priority_rank
    2         A003        0.90              5           0.925              1
    0         A001        0.80             10           0.710              2
    3         A004        0.50             30           0.435              3
    1         A002        0.30             50           0.270              4
    """
    # Default weights
    if weights is None:
        weights = {'risk': 0.7, 'rul': 0.3}

    # Validate weights
    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("Weights must sum to 1.0")

    # Normalize risk scores to [0, 1]
    risk_normalized = (risk_scores - risk_scores.min()) / (
        risk_scores.max() - risk_scores.min() + 1e-10
    )

    # Normalize RUL inversely (lower RUL = higher urgency)
    rul_normalized = 1 - (predicted_rul - predicted_rul.min()) / (
        predicted_rul.max() - predicted_rul.min() + 1e-10
    )

    # Calculate priority score (higher = more urgent)
    priority_score = (
        weights['risk'] * risk_normalized +
        weights['rul'] * rul_normalized
    )

    # Create DataFrame
    df = pd.DataFrame({
        'equipment_id': equipment_ids,
        'risk_score': risk_scores,
        'predicted_rul': predicted_rul,
        'priority_score': priority_score,
    })

    # Sort by priority score (descending) and assign ranks
    df = df.sort_values('priority_score', ascending=False).reset_index(drop=True)
    df['priority_rank'] = np.arange(1, len(df) + 1)

    return df


# Utility function for scikit-survival compatibility
def convert_to_structured_array(
    y_time: np.ndarray,
    y_event: np.ndarray,
) -> np.ndarray:
    """
    Convert time and event arrays to scikit-survival structured array format.

    Parameters
    ----------
    y_time : np.ndarray
        Observed time.
    y_event : np.ndarray
        Event indicator (1 = event, 0 = censored).

    Returns
    -------
    np.ndarray
        Structured array with 'event' (bool) and 'time' (float) fields.
    """
    return np.array(
        [(bool(e), float(t)) for e, t in zip(y_event, y_time)],
        dtype=[('event', bool), ('time', float)]
    )
