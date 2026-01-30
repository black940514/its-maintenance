"""Quick test script for WTTE-RNN survival model."""

import numpy as np
import sys

sys.path.insert(0, 'src')

from its_maintenance.survival_model import (
    build_wtte_rnn,
    train_wtte_rnn,
    predict_median_rul,
    predict_survival_curve,
    weibull_survival,
    weibull_hazard,
    weibull_quantile,
)

print("=== WTTE-RNN Quick Test ===\n")

# Test 1: Weibull utility functions
print("[1] Testing Weibull utility functions...")
alpha = np.array([[100.0]])
beta = np.array([[2.0]])
t = np.array([50.0])

s_t = weibull_survival(t, alpha, beta)
h_t = weibull_hazard(t, alpha, beta)
q_50 = weibull_quantile(0.5, alpha, beta)

print(f"    S(t=50) = {s_t[0,0]:.4f}")
print(f"    h(t=50) = {h_t[0,0]:.6f}")
print(f"    Median (50% quantile) = {q_50[0,0]:.2f}")
assert 0 <= s_t[0,0] <= 1, "Survival probability should be in [0,1]"
assert h_t[0,0] > 0, "Hazard should be positive"
print("    ✓ Weibull functions work correctly")

# Test 2: Model architecture
print("\n[2] Testing model architecture...")
model = build_wtte_rnn(
    sequence_length=30,
    n_features=5,
    hidden_units=32,
    rnn_type='LSTM'
)
print(f"    Model inputs: {model.input_shape}")
print(f"    Model outputs: {model.output_shape}")
assert model.output_shape == (None, 2), "Output should be [batch, 2] for [alpha, beta]"
print("    ✓ Model architecture is correct")

# Test 3: Small synthetic training
print("\n[3] Testing model training with synthetic data...")
n_samples = 200
seq_length = 30
n_features = 5

# Generate random sequences
X = np.random.randn(n_samples, seq_length, n_features).astype(np.float32)

# Simulate Weibull-distributed times
true_alpha = np.random.uniform(50, 100, n_samples)
true_beta = np.random.uniform(1.5, 2.5, n_samples)
y_time = true_alpha * np.power(-np.log(np.random.uniform(0.01, 0.99, n_samples)), 1.0 / true_beta)

# Add censoring (20%)
censoring_time = np.random.uniform(50, 150, n_samples)
y_event = (y_time < censoring_time).astype(np.float32)
y_time = np.minimum(y_time, censoring_time)

print(f"    Training samples: {n_samples}")
print(f"    Event rate: {y_event.mean():.2%}")
print(f"    Time range: [{y_time.min():.1f}, {y_time.max():.1f}]")

# Split train/test
split = int(0.8 * n_samples)
X_train, X_test = X[:split], X[split:]
y_time_train, y_time_test = y_time[:split], y_time[split:]
y_event_train, y_event_test = y_event[:split], y_event[split:]

# Train model (just a few epochs for testing)
print("    Training for 5 epochs...")
model, history = train_wtte_rnn(
    X_train, y_time_train, y_event_train,
    X_val=X_test,
    y_time_val=y_time_test,
    y_event_val=y_event_test,
    epochs=5,
    batch_size=32,
    hidden_units=16,
    verbose=0
)

initial_loss = history.history['loss'][0]
final_loss = history.history['loss'][-1]
print(f"    Initial loss: {initial_loss:.4f}")
print(f"    Final loss: {final_loss:.4f}")
assert final_loss < initial_loss, "Loss should decrease during training"
print("    ✓ Model trains successfully")

# Test 4: Predictions
print("\n[4] Testing predictions...")

# Predict median RUL
median_rul = predict_median_rul(model, X_test)
print(f"    Predicted median RUL range: [{median_rul.min():.1f}, {median_rul.max():.1f}]")
assert len(median_rul) == len(X_test), "Should predict one RUL per sample"
assert np.all(median_rul > 0), "RUL should be positive"
print("    ✓ Median RUL prediction works")

# Predict survival curve
time_points = np.linspace(0, 150, 20)
survival_curves = predict_survival_curve(model, X_test[:5], time_points)
print(f"    Survival curves shape: {survival_curves.shape}")
assert survival_curves.shape == (5, 20), "Should have 5 samples × 20 time points"
assert np.all(survival_curves >= 0) and np.all(survival_curves <= 1), "Probabilities in [0,1]"
# Survival should be non-increasing
for i in range(5):
    diffs = np.diff(survival_curves[i])
    assert np.all(diffs <= 1e-5), "Survival probability should be non-increasing"
print("    ✓ Survival curve prediction works")

print("\n=== All Tests Passed ✓ ===")
