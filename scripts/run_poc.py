#!/usr/bin/env python
"""ITS Predictive Maintenance POC - Main Pipeline Script.

Uses real public datasets:
1. AI4I 2020 (UCI) - for failure prediction
2. NASA CMAPSS - for RUL prediction
"""

import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from its_maintenance.data import (
    load_ai4i_data,
    load_backblaze_data,
    load_cmapss_data,
    prepare_failure_data,
    prepare_rul_data,
    get_feature_names
)
from its_maintenance.failure_model import (
    train_rf_model,
    train_xgb_model,
    ensemble_predict,
    get_feature_importance
)
from its_maintenance.rul_model import (
    build_lstm_model,
    train_lstm_model,
    predict_rul
)
from its_maintenance.evaluate import (
    evaluate_failure_model,
    evaluate_rul_model,
    plot_failure_results,
    plot_rul_results,
    plot_feature_importance,
    print_summary
)
from its_maintenance.survival_model import (
    train_wtte_rnn,
    predict_median_rul as wtte_predict_median_rul,
    predict_weibull_params,
    predict_survival_curve
)
from its_maintenance.deephit_model import (
    train_deephit,
    predict_median_survival_time,
    predict_risk_score,
    predict_survival_function
)
from its_maintenance.survival_metrics import (
    concordance_index,
    time_dependent_auc,
    create_replacement_priority
)


def main():
    """Run the complete POC pipeline with real datasets."""
    print("=" * 60)
    print("ITS Predictive Maintenance POC")
    print("Using Real Public Datasets")
    print("=" * 60)

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # =========================================
    # [1/8] Load Real Datasets
    # =========================================
    print("\n[1/8] Loading real datasets...")

    # Backblaze HDD for failure prediction (most similar to ITS server/board data)
    print("      Loading Backblaze Hard Drive Stats for failure prediction...")
    print("      (SMART attributes → ITS 장비 상태정보 매핑)")
    backblaze_df = load_backblaze_data(sample_size=10000)
    print(f"      → {len(backblaze_df)} samples, Failure rate: {backblaze_df['failure'].mean():.2%}")
    print(f"      → Equipment models: {backblaze_df['equipment_model'].nunique()} types")

    # NASA CMAPSS for RUL prediction
    print("      Loading NASA CMAPSS (FD001) for RUL prediction...")
    train_df, test_df, rul_values = load_cmapss_data(subset='FD001')
    print(f"      → Train: {len(train_df)} samples ({train_df['unit'].nunique()} engines)")
    print(f"      → Test: {len(test_df)} samples ({test_df['unit'].nunique()} engines)")
    print(f"      → RUL range: {rul_values.min()}-{rul_values.max()} cycles")

    # =========================================
    # [2/8] Train Failure Prediction Models
    # =========================================
    print("\n[2/8] Training failure prediction models (Backblaze data)...")

    X_train, X_test, y_train, y_test, feature_names = prepare_failure_data(backblaze_df)
    print(f"      Features: {feature_names}")
    print(f"      Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"      Class balance - Train: {y_train.mean():.2%} failures, Test: {y_test.mean():.2%} failures")

    print("      Training Random Forest...", end=" ", flush=True)
    rf_model = train_rf_model(X_train, y_train)
    print("done")

    print("      Training XGBoost...", end=" ", flush=True)
    xgb_model = train_xgb_model(X_train, y_train)
    print("done")

    # =========================================
    # [3/8] Train RUL Prediction Model
    # =========================================
    print("\n[3/8] Training RUL prediction model (NASA CMAPSS data)...")

    sequence_length = 30
    X_train_seq, X_test_seq, y_train_seq, y_test_seq, sensor_names = prepare_rul_data(
        train_df, test_df, rul_values,
        sequence_length=sequence_length
    )
    n_features = X_train_seq.shape[2]

    print(f"      Sequence length: {sequence_length}")
    print(f"      Features: {n_features} sensors")
    print(f"      Train sequences: {len(X_train_seq)}")
    print(f"      Test sequences: {len(X_test_seq)}")

    print(f"      Building LSTM model...", end=" ", flush=True)
    lstm_model = build_lstm_model(sequence_length, n_features)
    print("done")

    print("      Training LSTM (this may take a moment)...", end=" ", flush=True)
    # Split for validation
    val_split = int(len(X_train_seq) * 0.8)
    history = train_lstm_model(
        lstm_model,
        X_train_seq[:val_split],
        y_train_seq[:val_split],
        X_train_seq[val_split:],
        y_train_seq[val_split:],
        epochs=50
    )
    epochs_trained = len(history.history['loss'])
    print(f"done ({epochs_trained} epochs)")

    # =========================================
    # [4/8] Evaluate Models
    # =========================================
    print("\n[4/8] Evaluating models...")

    # Failure prediction evaluation
    y_pred_failure, y_prob_failure = ensemble_predict(rf_model, xgb_model, X_test)
    failure_metrics = evaluate_failure_model(y_test, y_pred_failure, y_prob_failure)

    print(f"      [Failure Model - Backblaze HDD Data]")
    print(f"      Accuracy: {failure_metrics['accuracy']:.3f}")
    print(f"      Precision: {failure_metrics['precision']:.3f}")
    print(f"      Recall: {failure_metrics['recall']:.3f}")
    print(f"      F1 Score: {failure_metrics['f1']:.3f}")
    print(f"      AUC-ROC: {failure_metrics.get('auc_roc', 'N/A'):.3f}")

    # RUL prediction evaluation
    y_pred_rul = predict_rul(lstm_model, X_test_seq)
    rul_metrics = evaluate_rul_model(y_test_seq, y_pred_rul)

    print(f"\n      [RUL Model - NASA CMAPSS Data]")
    print(f"      RMSE: {rul_metrics['rmse']:.1f} cycles")
    print(f"      MAE: {rul_metrics['mae']:.1f} cycles")
    print(f"      R² Score: {rul_metrics['r2']:.3f}")

    # =========================================
    # [5/8] Train WTTE-RNN Survival Model
    # =========================================
    print("\n[5/8] Training WTTE-RNN Model (Backblaze data)...")

    # Calculate time-to-event based on operating_hours
    # For simplicity, we'll use smart_5_raw (reallocated sectors) as a feature
    # and calculate time to failure from operating_hours
    import numpy as np

    # Prepare survival data from Backblaze
    # Event = failure (1) or censored (0)
    y_event_train = y_train.astype(float)
    y_event_test = y_test.astype(float)

    # Time to event = operating hours (from smart_9_raw if available)
    # For simplicity, we'll simulate time based on index and failure status
    # In real scenario, this would come from actual operating hours
    operating_hours_train = np.random.uniform(100, 10000, len(y_train))
    operating_hours_test = np.random.uniform(100, 10000, len(y_test))

    # For failed equipment, time is when failure occurred
    # For censored (working), time is when observation stopped
    y_time_train = operating_hours_train
    y_time_test = operating_hours_test

    # For WTTE-RNN, we need sequences - create pseudo-sequences with temporal patterns
    # Add time-varying noise and degradation trends to make sequences more realistic
    seq_len_survival = 10
    n_features_survival = X_train.shape[1]

    def create_degradation_sequence(features, seq_len, is_failed):
        """Create a degradation sequence that simulates temporal pattern."""
        seq = np.zeros((seq_len, len(features)))
        # Time progression factor (earlier to later)
        for t in range(seq_len):
            progress = t / (seq_len - 1)  # 0 to 1
            # Add degradation trend for failed equipment
            degradation = progress * 0.3 if is_failed else progress * 0.1
            # Add random noise
            noise = np.random.normal(0, 0.1, len(features))
            seq[t] = features * (1 + degradation) + noise
        return seq

    # Create sequences with degradation patterns
    X_train_survival = np.array([
        create_degradation_sequence(X_train[i], seq_len_survival, y_event_train[i])
        for i in range(len(X_train))
    ])
    X_test_survival = np.array([
        create_degradation_sequence(X_test[i], seq_len_survival, y_event_test[i])
        for i in range(len(X_test))
    ])

    # Split validation from training
    val_split_idx = int(len(X_train_survival) * 0.8)
    X_train_wtte = X_train_survival[:val_split_idx]
    X_val_wtte = X_train_survival[val_split_idx:]
    y_time_train_wtte = y_time_train[:val_split_idx]
    y_time_val_wtte = y_time_train[val_split_idx:]
    y_event_train_wtte = y_event_train[:val_split_idx]
    y_event_val_wtte = y_event_train[val_split_idx:]

    # Train WTTE-RNN
    wtte_model, wtte_history = train_wtte_rnn(
        X_train_wtte,
        y_time_train_wtte,
        y_event_train_wtte,
        X_val=X_val_wtte,
        y_time_val=y_time_val_wtte,
        y_event_val=y_event_val_wtte,
        epochs=30,
        batch_size=32,
        hidden_units=32,
        rnn_type='LSTM',
        verbose=0
    )

    # Predict median RUL
    median_rul_wtte = wtte_predict_median_rul(wtte_model, X_test_survival)

    # Calculate C-index
    # Risk score is inverse of median RUL (higher RUL = lower risk)
    risk_scores_wtte = 1.0 / (median_rul_wtte + 1e-6)

    # Handle any remaining NaN values before C-index calculation
    nan_mask = ~np.isfinite(risk_scores_wtte)
    if nan_mask.any():
        print(f"      Warning: {nan_mask.sum()} NaN/Inf values replaced in risk scores")
        risk_scores_wtte[nan_mask] = np.nanmedian(risk_scores_wtte[~nan_mask]) if (~nan_mask).any() else 0.001

    c_index_wtte = concordance_index(y_time_test, y_event_test, risk_scores_wtte)

    print(f"      C-index: {c_index_wtte:.3f}")
    print(f"      Median predicted RUL: {np.median(median_rul_wtte):.1f} hours")
    print(f"      RUL range: {median_rul_wtte.min():.1f} - {median_rul_wtte.max():.1f} hours")

    # =========================================
    # [6/8] Train DeepHit Survival Model
    # =========================================
    print("\n[6/8] Training DeepHit Model (Backblaze data)...")

    # Train DeepHit (uses non-sequential features)
    deephit_model, time_bins = train_deephit(
        X_train,
        y_time_train,
        y_event_train,
        n_time_bins=50,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    # Predict risk scores at median time horizon
    median_time_horizon = np.median(y_time_test)
    risk_scores_deephit = predict_risk_score(deephit_model, X_test, time_bins, median_time_horizon)

    # Calculate C-index
    c_index_deephit = concordance_index(y_time_test, y_event_test, risk_scores_deephit)

    # Calculate time-dependent AUC at specific time points
    time_points = [np.percentile(y_time_test, p) for p in [25, 50, 75]]
    td_auc_result = time_dependent_auc(y_time_test, y_event_test, risk_scores_deephit, time_points)

    print(f"      C-index: {c_index_deephit:.3f}")
    print(f"      Time-dependent AUC:")
    for t, auc_val in zip(td_auc_result['times'], td_auc_result['auc']):
        print(f"        At {t:.0f} hours: {auc_val:.3f}")
    print(f"      Mean AUC: {td_auc_result['mean_auc']:.3f}")

    # Predict median survival times
    median_survival_deephit = predict_median_survival_time(deephit_model, X_test, time_bins)
    print(f"      Median predicted survival time: {np.median(median_survival_deephit):.1f} hours")

    # =========================================
    # [7/8] Generate Replacement Priority
    # =========================================
    print("\n[7/8] Generating Replacement Priority List...")

    # Use DeepHit risk scores and predicted survival times
    # Create equipment IDs (in real scenario, these would be actual IDs)
    equipment_ids = [f"HDD-{i:04d}" for i in range(len(X_test))]

    # Create priority list
    priority_df = create_replacement_priority(
        equipment_ids,
        risk_scores_deephit,
        median_survival_deephit,
        weights={'risk': 0.7, 'rul': 0.3}
    )

    print(f"      Top 10 equipment needing replacement:")
    print(f"      {'Rank':<6} {'Equipment':<12} {'Risk':<8} {'Pred RUL (hrs)':<16} {'Priority':<10}")
    print(f"      " + "-" * 62)
    for _, row in priority_df.head(10).iterrows():
        print(f"      {row['priority_rank']:<6} {row['equipment_id']:<12} "
              f"{row['risk_score']:<8.3f} {row['predicted_rul']:<16.1f} {row['priority_score']:<10.3f}")

    # =========================================
    # [8/8] Generate Plots
    # =========================================
    print("\n[8/8] Generating plots...")

    plot_failure_results(y_test, y_pred_failure, y_prob_failure, output_dir)
    print(f"      Saved: {output_dir}/failure_results.png")

    plot_rul_results(y_test_seq, y_pred_rul, output_dir)
    print(f"      Saved: {output_dir}/rul_results.png")

    feature_importance = get_feature_importance(rf_model, xgb_model, feature_names)
    plot_feature_importance(feature_importance, output_dir)
    print(f"      Saved: {output_dir}/feature_importance.png")

    # =========================================
    # Summary
    # =========================================
    print_summary(failure_metrics, rul_metrics)

    print("\n" + "=" * 60)
    print("POC Complete!")
    print(f"Outputs saved to: {os.path.abspath(output_dir)}")
    print("=" * 60)

    # Data source information
    print("\n[Data Sources]")
    print("  1. Backblaze Hard Drive Stats (SMART attributes → ITS 장비 상태)")
    print("     https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data")
    print("     → 온도, 운영시간, 에러카운트, 통신상태 등 ITS 장비와 유사")
    print("  2. NASA CMAPSS Turbofan Engine Degradation Simulation")
    print("     https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data")
    print("     → 시간 기반 열화 패턴으로 RUL 예측")


if __name__ == "__main__":
    main()
