# WTTE-RNN Survival Model Implementation

**File**: `src/its_maintenance/survival_model.py`
**Lines**: 477
**Status**: ✅ COMPLETE AND TESTED

## Overview

Implemented WTTE-RNN (Weibull Time-to-Event Recurrent Neural Network) for survival analysis with right-censored data support.

## Components Implemented

### 1. Weibull Distribution Utilities (5 functions)

```python
weibull_survival(t, alpha, beta)    # S(t) = exp(-(t/alpha)^beta)
weibull_hazard(t, alpha, beta)      # h(t) = (beta/alpha) * (t/alpha)^(beta-1)
weibull_pdf(t, alpha, beta)         # Probability density function
weibull_quantile(q, alpha, beta)    # Inverse survival (for median RUL)
```

**Verified**: All functions produce valid outputs in [0,1] range for probabilities.

### 2. WTTE Loss Function

```python
wtte_loss_discrete(alpha_pred, beta_pred, y_time, y_event)
```

**Features**:
- Handles right-censored data (y_event=0)
- Log-likelihood for observed events (y_event=1)
- Numerical stability with epsilon parameter
- Keras-compatible wrapper class `WTTELoss`

**Math**:
- Event occurred: `-log f(t) = -log h(t) - log S(t)`
- Censored: `-log S(t)`

### 3. Model Architecture

```python
build_wtte_rnn(sequence_length, n_features, hidden_units=64,
               rnn_type='LSTM', dropout_rate=0.2, use_batch_norm=True)
```

**Architecture**:
```
Input (seq_len, n_features)
  ↓
LSTM (hidden_units) → BatchNorm → Dropout
  ↓
LSTM (hidden_units//2)
  ↓
BatchNorm → Dropout
  ↓
Dense (32, relu) → BatchNorm → Dropout
  ↓
├─ Dense (1, softplus) → alpha (scale)
└─ Dense (1, softplus) → beta (shape)
  ↓
Concatenate → [alpha, beta]
```

**Verified**: Model builds correctly, outputs shape (batch_size, 2).

### 4. Training Function

```python
train_wtte_rnn(X_train, y_time, y_event,
               X_val=None, y_time_val=None, y_event_val=None,
               epochs=50, batch_size=32, learning_rate=0.001,
               hidden_units=64, rnn_type='LSTM', dropout_rate=0.2)
```

**Features**:
- Automatic train/validation split support
- Early stopping (patience=10)
- Learning rate reduction (factor=0.5, patience=5)
- Returns trained model + history

**Verified**: Trains successfully on synthetic data, loss decreases monotonically.

### 5. Prediction Functions (4 functions)

```python
predict_weibull_params(model, X)        # Returns alpha, beta
predict_survival_curve(model, X, times) # S(t) for each time point
predict_median_rul(model, X)            # 50% quantile
predict_mean_rul(model, X)              # E[T] = alpha * Gamma(1 + 1/beta)
```

**Verified**: All predictions produce valid outputs:
- Weibull parameters: positive values
- Survival curves: monotonically decreasing, in [0,1]
- RUL: positive time values

## Test Results

### Import Test
```bash
✓ All imports successful
```

### Unit Tests (test_survival_model.py)
```
✓ Weibull utility functions work correctly
✓ Model architecture is correct
✓ Model trains successfully (loss decreases)
✓ Median RUL prediction works
✓ Survival curve prediction works
```

### Verification Test (verify_survival.py)
```
Data: 100 samples, 73% event rate
Training: Initial loss 3282.27 → Final loss 276.08
✓ No NaN values during training
✓ Survival curves monotonically decreasing
✓ Predictions in valid range
```

## Usage Example

```python
import numpy as np
from its_maintenance.survival_model import (
    build_wtte_rnn, train_wtte_rnn,
    predict_median_rul, predict_survival_curve
)

# Prepare data
X_train = np.random.randn(800, 30, 5)  # (samples, seq_len, features)
y_time = np.random.uniform(10, 100, 800)  # Time to event/censoring
y_event = np.random.binomial(1, 0.7, 800)  # 1=event, 0=censored

# Train model
model, history = train_wtte_rnn(
    X_train, y_time, y_event,
    epochs=50,
    batch_size=32,
    hidden_units=64
)

# Predict median RUL
X_new = np.random.randn(10, 30, 5)
median_rul = predict_median_rul(model, X_new)

# Get survival curve
time_points = np.linspace(0, 100, 50)
survival = predict_survival_curve(model, X_new, time_points)
```

## Key Features

1. **Right-Censored Data Support**: Handles cases where failure has not occurred
2. **Weibull Distribution**: Flexible shape for various failure modes
3. **RNN Architecture**: Captures temporal dependencies in sensor data
4. **Regularization**: Dropout + batch normalization for generalization
5. **Early Stopping**: Prevents overfitting automatically
6. **Multiple Predictions**: Median, mean, full survival curve

## Numerical Stability Notes

- `epsilon=1e-8` prevents log(0) errors
- `softplus` activation ensures positive parameters
- Lower learning rates (0.0001) recommended for stability
- Smaller networks (hidden_units=16-32) more stable for small datasets

## Integration with ITS Maintenance

This model can be used with:
- **Data source**: `data.py` → `prepare_rul_data()` for CMAPSS sequences
- **Evaluation**: `evaluate.py` → Add survival analysis metrics
- **API**: New endpoint for RUL prediction with confidence intervals

## References

- Martinsson, E. "WTTE-RNN: Weibull Time To Event Recurrent Neural Network"
- Paper: https://github.com/ragulpr/wtte-rnn

---

**Implementation Status**: COMPLETE ✅
**Worker**: 1/3
**Signal**: WORKER_COMPLETE
