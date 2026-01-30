"""ITS Predictive Maintenance POC.

This package provides tools for:
1. Failure Prediction (classification) - RF, XGBoost, LightGBM, CatBoost, Neural Network
2. RUL Prediction (regression) - LSTM, Survival Analysis
3. Survival Analysis - WTTE-RNN, DeepHit

Usage:
    # Failure prediction (no TensorFlow required)
    from its_maintenance.preprocessing import FailurePredictionPreprocessor
    from its_maintenance.models.random_forest import FailureRandomForest
    from its_maintenance.models.xgboost_model import FailureXGBoost

    # Survival analysis (requires TensorFlow)
    from its_maintenance.survival_model import build_wtte_rnn
"""

__version__ = "0.1.0"

# Lazy imports to avoid TensorFlow dependency for failure prediction modules


def __getattr__(name):
    """Lazy import for TensorFlow-dependent modules."""
    # Survival model exports
    if name in ['build_wtte_rnn', 'train_wtte_rnn', 'predict_weibull_params',
                'predict_median_rul', 'predict_survival_curve']:
        from .survival_model import (
            build_wtte_rnn,
            train_wtte_rnn,
            predict_weibull_params,
            predict_median_rul,
            predict_survival_curve,
        )
        return locals()[name]

    # DeepHit model exports
    if name in ['build_deephit', 'train_deephit', 'predict_cdf',
                'predict_survival_function', 'predict_risk_score',
                'predict_median_survival_time']:
        from .deephit_model import (
            build_deephit,
            train_deephit,
            predict_cdf,
            predict_survival_function,
            predict_risk_score,
            predict_median_survival_time,
        )
        return locals()[name]

    # Survival metrics (no TensorFlow)
    if name in ['concordance_index', 'time_dependent_auc', 'brier_score',
                'evaluate_survival_model', 'create_replacement_priority']:
        from .survival_metrics import (
            concordance_index,
            time_dependent_auc,
            brier_score,
            evaluate_survival_model,
            create_replacement_priority,
        )
        return locals()[name]

    # Device utilities (no TensorFlow)
    if name in ['configure_device', 'get_device', 'get_device_info', 'print_device_info']:
        from .device import (
            configure_device,
            get_device,
            get_device_info,
            print_device_info,
        )
        return locals()[name]

    raise AttributeError(f"module 'its_maintenance' has no attribute '{name}'")
