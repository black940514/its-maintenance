"""Verification test for WTTE-RNN with controlled synthetic data."""

import numpy as np
import sys
sys.path.insert(0, 'src')

from its_maintenance.survival_model import (
    build_wtte_rnn,
    train_wtte_rnn,
    predict_median_rul,
    predict_survival_curve,
    predict_weibull_params,
    weibull_survival,
)

print("=== WTTE-RNN Verification Test ===\n")

# Generate small, well-conditioned synthetic data
np.random.seed(42)
n_samples = 100
seq_length = 20
n_features = 3

# Simple sequences (normalized)
X = np.random.randn(n_samples, seq_length, n_features).astype(np.float32) * 0.1

# Reasonable Weibull parameters
true_alpha = np.random.uniform(30, 60, n_samples)
true_beta = np.ones(n_samples) * 2.0  # Fixed shape for simplicity

# Sample times
u = np.random.uniform(0.01, 0.99, n_samples)
y_time = true_alpha * np.power(-np.log(u), 1.0 / true_beta)

# 20% censoring
censoring_time = np.random.uniform(40, 80, n_samples)
y_event = (y_time < censoring_time).astype(np.float32)
y_time = np.minimum(y_time, censoring_time)

print(f"Data statistics:")
print(f"  Samples: {n_samples}")
print(f"  Event rate: {y_event.mean():.1%}")
print(f"  Time range: [{y_time.min():.1f}, {y_time.max():.1f}]")
print(f"  Mean time: {y_time.mean():.1f}")

# Split
split = 80
X_train, X_test = X[:split], X[split:]
y_time_train, y_time_test = y_time[:split], y_time[split:]
y_event_train, y_event_test = y_event[:split], y_event[split:]

# Train with conservative settings
print(f"\nTraining model (10 epochs)...")
model, history = train_wtte_rnn(
    X_train, y_time_train, y_event_train,
    X_val=X_test,
    y_time_val=y_time_test,
    y_event_val=y_event_test,
    epochs=10,
    batch_size=16,
    learning_rate=0.0001,  # Lower LR
    hidden_units=16,       # Smaller network
    dropout_rate=0.1,      # Less dropout
    verbose=0
)

# Check training
losses = history.history['loss']
val_losses = history.history['val_loss']
print(f"  Initial loss: {losses[0]:.2f}")
print(f"  Final loss: {losses[-1]:.2f}")
print(f"  Final val_loss: {val_losses[-1]:.2f}")

if np.isnan(losses[-1]):
    print("  ⚠️ Training produced NaN - numerical issues detected")
else:
    print("  ✓ Training completed without NaN")

# Predictions
alpha_pred, beta_pred = predict_weibull_params(model, X_test)
median_rul = predict_median_rul(model, X_test)

print(f"\nPredictions:")
print(f"  Alpha range: [{alpha_pred.min():.2f}, {alpha_pred.max():.2f}]")
print(f"  Beta range: [{beta_pred.min():.2f}, {beta_pred.max():.2f}]")
print(f"  Median RUL range: [{median_rul.min():.2f}, {median_rul.max():.2f}]")

# Verify survival curve properties
time_points = np.linspace(0, 100, 30)
survival_curves = predict_survival_curve(model, X_test[:5], time_points)

print(f"\nSurvival curve verification:")
print(f"  Shape: {survival_curves.shape}")
print(f"  Range: [{survival_curves.min():.4f}, {survival_curves.max():.4f}]")

# Check monotonicity (should be non-increasing)
monotonic = True
for i in range(5):
    diffs = np.diff(survival_curves[i])
    if np.any(diffs > 1e-4):  # Allow small numerical errors
        monotonic = False
        break

if monotonic:
    print(f"  ✓ Survival curves are monotonically decreasing")
else:
    print(f"  ⚠️ Survival curves are not monotonic")

# Show example
print(f"\nExample survival curve (sample 0):")
for t in [10, 25, 50, 75, 100]:
    idx = np.argmin(np.abs(time_points - t))
    s_t = survival_curves[0, idx]
    print(f"  S(t={t:3d}) = {s_t:.4f}")

print(f"\n=== Verification Complete ===")
