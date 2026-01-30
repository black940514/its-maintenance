"""WTTE-RNN (Weibull Time-to-Event RNN) for survival analysis.

Implements Weibull distribution-based survival model for predicting
time-to-failure with right-censored data support.

Reference:
Egil Martinsson. "WTTE-RNN: Weibull Time To Event Recurrent Neural Network"
https://github.com/ragulpr/wtte-rnn
"""

import logging
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional

# Configure logging
logger = logging.getLogger(__name__)


# ============================================================
# Weibull Distribution Utilities
# ============================================================

def weibull_survival(t: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Compute Weibull survival function S(t).

    S(t) = exp(-(t/alpha)^beta)

    Args:
        t: Time points (shape: [n_samples] or [n_samples, n_time_points])
        alpha: Scale parameter (shape: [n_samples, 1])
        beta: Shape parameter (shape: [n_samples, 1])

    Returns:
        Survival probability at time t (shape matches t)
    """
    return np.exp(-np.power(t / alpha, beta))


def weibull_hazard(t: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Compute Weibull hazard function h(t).

    h(t) = (beta/alpha) * (t/alpha)^(beta-1)

    Args:
        t: Time points
        alpha: Scale parameter
        beta: Shape parameter

    Returns:
        Hazard rate at time t
    """
    return (beta / alpha) * np.power(t / alpha, beta - 1)


def weibull_pdf(t: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Compute Weibull probability density function f(t).

    f(t) = (beta/alpha) * (t/alpha)^(beta-1) * exp(-(t/alpha)^beta)

    Args:
        t: Time points
        alpha: Scale parameter
        beta: Shape parameter

    Returns:
        Probability density at time t
    """
    return weibull_hazard(t, alpha, beta) * weibull_survival(t, alpha, beta)


def weibull_quantile(q: float, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Compute quantile (inverse survival function).

    For median RUL, use q=0.5

    Args:
        q: Quantile (0 < q < 1)
        alpha: Scale parameter
        beta: Shape parameter

    Returns:
        Time at which survival probability equals q
    """
    return alpha * np.power(-np.log(q), 1.0 / beta)


# ============================================================
# WTTE Loss Function
# ============================================================

def wtte_loss_discrete(alpha_pred, beta_pred, y_time, y_event, epsilon=1e-8):
    """WTTE loss for right-censored data (discrete time).

    For each sample:
    - If event occurred (y_event=1): log P(T = y_time)
    - If censored (y_event=0): log P(T > y_time) = log S(y_time)

    Loss = -log-likelihood

    Args:
        alpha_pred: Predicted scale parameter (shape: [batch_size, 1])
        beta_pred: Predicted shape parameter (shape: [batch_size, 1])
        y_time: Time to event or censoring (shape: [batch_size, 1])
        y_event: Event indicator (1=failed, 0=censored) (shape: [batch_size, 1])
        epsilon: Small constant for numerical stability

    Returns:
        Scalar loss value
    """
    # Ensure positive parameters
    alpha = tf.maximum(alpha_pred, epsilon)
    beta = tf.maximum(beta_pred, epsilon)
    y_time = tf.maximum(y_time, epsilon)

    # Hazard function: h(t) = (beta/alpha) * (t/alpha)^(beta-1)
    hazard = (beta / alpha) * tf.pow(y_time / alpha, beta - 1)

    # Log survival: log S(t) = -(t/alpha)^beta
    log_survival = -tf.pow(y_time / alpha, beta)

    # Log PDF: log f(t) = log h(t) + log S(t)
    log_pdf = tf.math.log(hazard + epsilon) + log_survival

    # Negative log-likelihood
    # If event: -log f(t)
    # If censored: -log S(t)
    nll = -y_event * log_pdf - (1 - y_event) * log_survival

    return tf.reduce_mean(nll)


class WTTELoss(keras.losses.Loss):
    """Keras-compatible WTTE loss wrapper."""

    def __init__(self, epsilon=1e-8, name='wtte_loss'):
        super().__init__(name=name)
        self.epsilon = epsilon

    def call(self, y_true, y_pred):
        """
        Args:
            y_true: [y_time, y_event] concatenated (shape: [batch_size, 2])
            y_pred: [alpha, beta] concatenated (shape: [batch_size, 2])
        """
        y_time = y_true[:, 0:1]
        y_event = y_true[:, 1:2]

        alpha_pred = y_pred[:, 0:1]
        beta_pred = y_pred[:, 1:2]

        return wtte_loss_discrete(alpha_pred, beta_pred, y_time, y_event, self.epsilon)


# ============================================================
# WTTE-RNN Model Architecture
# ============================================================

def build_wtte_rnn(
    sequence_length: int,
    n_features: int,
    hidden_units: int = 64,
    rnn_type: str = 'LSTM',
    dropout_rate: float = 0.2,
    use_batch_norm: bool = True
) -> keras.Model:
    """Build WTTE-RNN model for survival analysis.

    Architecture:
    - RNN layers (LSTM or GRU) for sequence encoding
    - Dense layers to output Weibull parameters
    - Activation ensures positive parameters

    Args:
        sequence_length: Length of input sequences
        n_features: Number of features per timestep
        hidden_units: Number of RNN hidden units
        rnn_type: 'LSTM' or 'GRU'
        dropout_rate: Dropout rate for regularization
        use_batch_norm: Whether to use batch normalization

    Returns:
        Keras model that outputs [alpha, beta]
    """
    inputs = layers.Input(shape=(sequence_length, n_features), name='sequence_input')

    # RNN layers
    if rnn_type == 'LSTM':
        x = layers.LSTM(hidden_units, return_sequences=True)(inputs)
        if use_batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.LSTM(hidden_units // 2, return_sequences=False)(x)
    elif rnn_type == 'GRU':
        x = layers.GRU(hidden_units, return_sequences=True)(inputs)
        if use_batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.GRU(hidden_units // 2, return_sequences=False)(x)
    else:
        raise ValueError(f"Unknown rnn_type: {rnn_type}")

    if use_batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    # Dense layers
    x = layers.Dense(32, activation='relu')(x)
    if use_batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    # Output: [alpha, beta]
    # Use softplus activation to ensure positive values
    alpha = layers.Dense(1, activation='softplus', name='alpha')(x)
    beta = layers.Dense(1, activation='softplus', name='beta')(x)

    # Concatenate outputs
    outputs = layers.Concatenate(name='weibull_params')([alpha, beta])

    model = keras.Model(inputs=inputs, outputs=outputs, name='WTTE_RNN')

    return model


# ============================================================
# Training and Prediction
# ============================================================

def train_wtte_rnn(
    X_train: np.ndarray,
    y_time: np.ndarray,
    y_event: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_time_val: Optional[np.ndarray] = None,
    y_event_val: Optional[np.ndarray] = None,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_units: int = 64,
    rnn_type: str = 'LSTM',
    dropout_rate: float = 0.2,
    verbose: int = 1,
    log_device_info: bool = False
) -> Tuple[keras.Model, keras.callbacks.History]:
    """Train WTTE-RNN model.

    Args:
        X_train: Training sequences (shape: [n_samples, seq_length, n_features])
        y_time: Time to event or censoring (shape: [n_samples])
        y_event: Event indicator (1=failed, 0=censored) (shape: [n_samples])
        X_val: Validation sequences (optional)
        y_time_val: Validation times (optional)
        y_event_val: Validation events (optional)
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        hidden_units: RNN hidden units
        rnn_type: 'LSTM' or 'GRU'
        dropout_rate: Dropout rate
        verbose: Verbosity level
        log_device_info: Whether to log device information before training (optional)

    Returns:
        Trained model, training history
    """
    # Log device information if requested
    if log_device_info:
        from .device import get_device_info
        device_info = get_device_info()
        logger.info(f"Training on device: {device_info['device_type']} - {device_info['device_name']}")
        if verbose:
            print(f"Training on {device_info['device_type']}: {device_info['device_name']}")

    # Get data dimensions
    n_samples, sequence_length, n_features = X_train.shape

    # Build model
    model = build_wtte_rnn(
        sequence_length=sequence_length,
        n_features=n_features,
        hidden_units=hidden_units,
        rnn_type=rnn_type,
        dropout_rate=dropout_rate
    )

    # Compile with WTTE loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=WTTELoss()
    )

    # Prepare y_train (concatenate time and event)
    y_train = np.column_stack([y_time, y_event])

    # Validation data
    validation_data = None
    if X_val is not None and y_time_val is not None and y_event_val is not None:
        y_val = np.column_stack([y_time_val, y_event_val])
        validation_data = (X_val, y_val)

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss' if validation_data else 'loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss' if validation_data else 'loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )

    return model, history


def predict_weibull_params(model: keras.Model, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict Weibull parameters for input sequences.

    Args:
        model: Trained WTTE-RNN model
        X: Input sequences (shape: [n_samples, seq_length, n_features])

    Returns:
        alpha (scale), beta (shape) parameters
    """
    params = model.predict(X, verbose=0)
    alpha = params[:, 0:1]
    beta = params[:, 1:2]
    return alpha, beta


def predict_survival_curve(
    model: keras.Model,
    X: np.ndarray,
    time_points: np.ndarray
) -> np.ndarray:
    """Predict survival probability curve.

    Args:
        model: Trained WTTE-RNN model
        X: Input sequences (shape: [n_samples, seq_length, n_features])
        time_points: Time points to evaluate (shape: [n_time_points])

    Returns:
        Survival probabilities (shape: [n_samples, n_time_points])
    """
    alpha, beta = predict_weibull_params(model, X)

    # Broadcast to compute S(t) for all samples and time points
    survival_probs = []
    for t in time_points:
        s_t = weibull_survival(t, alpha, beta)
        survival_probs.append(s_t.flatten())

    return np.column_stack(survival_probs)


def predict_median_rul(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Predict median remaining useful life.

    Median RUL is the time at which S(t) = 0.5

    Args:
        model: Trained WTTE-RNN model
        X: Input sequences (shape: [n_samples, seq_length, n_features])

    Returns:
        Median RUL for each sample (shape: [n_samples])
    """
    alpha, beta = predict_weibull_params(model, X)

    # Ensure numerical stability - clip to prevent extreme values
    alpha = np.clip(alpha, 1e-6, 1e6)
    beta = np.clip(beta, 1e-2, 100.0)  # beta < 0.01 causes overflow in 1/beta

    median_rul = weibull_quantile(0.5, alpha, beta)

    # Replace any remaining NaN/Inf with median of valid values
    median_rul = median_rul.flatten()
    valid_mask = np.isfinite(median_rul)
    if not np.all(valid_mask):
        if np.any(valid_mask):
            median_rul[~valid_mask] = np.median(median_rul[valid_mask])
        else:
            # All values are NaN/Inf - use fallback
            median_rul[:] = 1000.0  # Default fallback value

    return median_rul


def predict_mean_rul(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Predict mean remaining useful life.

    Mean of Weibull: alpha * Gamma(1 + 1/beta)

    Args:
        model: Trained WTTE-RNN model
        X: Input sequences (shape: [n_samples, seq_length, n_features])

    Returns:
        Mean RUL for each sample (shape: [n_samples])
    """
    from scipy.special import gamma

    alpha, beta = predict_weibull_params(model, X)
    mean_rul = alpha * gamma(1 + 1.0 / beta)
    return mean_rul.flatten()


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("=== WTTE-RNN Survival Model Demo ===\n")

    # Generate synthetic data
    print("[1] Generating synthetic data...")
    n_samples = 1000
    seq_length = 30
    n_features = 5

    # Random sequences
    X = np.random.randn(n_samples, seq_length, n_features)

    # Simulate time-to-event with censoring
    true_alpha = np.random.uniform(50, 150, n_samples)
    true_beta = np.random.uniform(1.5, 3.0, n_samples)

    # Sample from Weibull distribution
    y_time = true_alpha * np.power(-np.log(np.random.uniform(0, 1, n_samples)), 1.0 / true_beta)

    # Add censoring (30% censored)
    censoring_time = np.random.uniform(0, 200, n_samples)
    y_event = (y_time < censoring_time).astype(float)
    y_time = np.minimum(y_time, censoring_time)

    print(f"    Samples: {n_samples}")
    print(f"    Sequence length: {seq_length}")
    print(f"    Features: {n_features}")
    print(f"    Censoring rate: {1 - y_event.mean():.2%}")
    print(f"    Time range: {y_time.min():.1f} - {y_time.max():.1f}")

    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_time_train, y_time_test = y_time[:split_idx], y_time[split_idx:]
    y_event_train, y_event_test = y_event[:split_idx], y_event[split_idx:]

    print(f"\n[2] Training WTTE-RNN model...")
    model, history = train_wtte_rnn(
        X_train, y_time_train, y_event_train,
        X_val=X_test,
        y_time_val=y_time_test,
        y_event_val=y_event_test,
        epochs=20,
        batch_size=32,
        hidden_units=32,
        rnn_type='LSTM',
        verbose=1
    )

    print(f"\n[3] Making predictions...")

    # Predict Weibull parameters
    alpha_pred, beta_pred = predict_weibull_params(model, X_test)
    print(f"    Alpha range: {alpha_pred.min():.1f} - {alpha_pred.max():.1f}")
    print(f"    Beta range: {beta_pred.min():.2f} - {beta_pred.max():.2f}")

    # Predict median RUL
    median_rul = predict_median_rul(model, X_test)
    print(f"    Median RUL range: {median_rul.min():.1f} - {median_rul.max():.1f}")

    # Predict survival curve
    time_points = np.linspace(0, 200, 50)
    survival_curves = predict_survival_curve(model, X_test[:5], time_points)
    print(f"    Survival curves shape: {survival_curves.shape}")

    # Show example survival curve
    print(f"\n[4] Example survival probabilities (first test sample):")
    for i, t in enumerate([10, 50, 100, 150, 200]):
        idx = np.argmin(np.abs(time_points - t))
        s_t = survival_curves[0, idx]
        print(f"    S(t={t:3d}) = {s_t:.3f}")

    print("\n[5] Model architecture:")
    model.summary()

    print("\n=== WTTE-RNN Demo Complete ===")
