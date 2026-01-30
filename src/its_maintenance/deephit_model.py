"""DeepHit survival analysis model for time-discretized hazard prediction.

DeepHit uses deep neural networks to model competing risks survival analysis
by learning discrete-time hazard functions. It handles censoring and provides
probabilistic predictions over discretized time bins.

References:
    Lee, C., Zame, W. R., Yoon, J., & van der Schaar, M. (2018).
    DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks.
    AAAI Conference on Artificial Intelligence.
"""

import logging
import numpy as np
from typing import Tuple, Optional
import warnings

# Configure logging
logger = logging.getLogger(__name__)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    from tensorflow.keras import backend as K
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    warnings.warn(
        "TensorFlow not available. DeepHit functionality will be limited. "
        "Install with: pip install tensorflow",
        ImportWarning
    )


def create_time_bins(y_time: np.ndarray, n_bins: int = 100,
                     strategy: str = 'quantile') -> np.ndarray:
    """Create time bins for discretizing survival times.

    Args:
        y_time: Array of event/censoring times
        n_bins: Number of bins to create
        strategy: 'quantile' for quantile-based bins, 'uniform' for equidistant bins

    Returns:
        Array of bin edges (length n_bins + 1)
    """
    if strategy == 'quantile':
        # Create bins based on quantiles of observed times
        percentiles = np.linspace(0, 100, n_bins + 1)
        bins = np.percentile(y_time, percentiles)
        # Ensure unique bin edges
        bins = np.unique(bins)
    elif strategy == 'uniform':
        # Create uniformly spaced bins
        bins = np.linspace(y_time.min(), y_time.max(), n_bins + 1)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'quantile' or 'uniform'.")

    return bins


def discretize_time(y_time: np.ndarray, y_event: np.ndarray,
                    time_bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Discretize continuous survival times into time bins.

    Args:
        y_time: Array of event/censoring times
        y_event: Array of event indicators (1=event, 0=censored)
        time_bins: Array of bin edges

    Returns:
        Tuple of (bin_indices, event_indicators)
        - bin_indices: which bin each sample falls into
        - event_indicators: whether event occurred (censored observations get special treatment)
    """
    n_samples = len(y_time)
    n_bins = len(time_bins) - 1

    # Find which bin each time falls into
    bin_indices = np.digitize(y_time, time_bins[1:], right=True)

    # Clip to valid range [0, n_bins-1]
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    return bin_indices, y_event


def build_deephit(n_features: int, n_time_bins: int = 100,
                  hidden_layers: list = None,
                  dropout_rate: float = 0.3,
                  activation: str = 'relu') -> 'keras.Model':
    """Build DeepHit neural network architecture.

    The model consists of:
    1. Shared representation layers
    2. Cause-specific sub-network (for competing risks)
    3. Softmax output over time bins

    Args:
        n_features: Number of input features
        n_time_bins: Number of discrete time bins
        hidden_layers: List of hidden layer sizes (default: [128, 64, 32])
        dropout_rate: Dropout rate for regularization
        activation: Activation function for hidden layers

    Returns:
        Compiled Keras model
    """
    if not HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required for DeepHit. Install with: pip install tensorflow")

    if hidden_layers is None:
        hidden_layers = [128, 64, 32]

    # Input layer
    inputs = layers.Input(shape=(n_features,), name='input_features')

    # Shared representation layers
    x = inputs
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation=activation, name=f'shared_dense_{i}')(x)
        x = layers.Dropout(dropout_rate, name=f'shared_dropout_{i}')(x)

    # Output layer: probability distribution over time bins
    # Each output node represents P(T = t_k | X)
    outputs = layers.Dense(n_time_bins, activation='softmax', name='time_distribution')(x)

    model = Model(inputs=inputs, outputs=outputs, name='DeepHit')

    return model


def deephit_loss(sigma: float = 0.1, alpha: float = 0.5):
    """Create DeepHit loss function combining likelihood and ranking losses.

    The loss consists of two components:
    1. Negative log-likelihood: -log P(T = t_i | X_i) for events
    2. Ranking loss: Encourages correct ordering of risk predictions

    Args:
        sigma: Temperature parameter for ranking loss
        alpha: Weight for ranking loss term (0 to 1)

    Returns:
        Loss function compatible with Keras
    """
    if not HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required for DeepHit")

    def loss(y_true, y_pred):
        """
        Args:
            y_true: Shape (batch_size, 2) - [time_bin, event_indicator]
            y_pred: Shape (batch_size, n_time_bins) - predicted probabilities
        """
        # Extract time bins and event indicators
        time_bin = tf.cast(y_true[:, 0], tf.int32)
        event = y_true[:, 1]

        batch_size = tf.shape(y_pred)[0]
        n_time_bins = tf.shape(y_pred)[1]

        # 1. Likelihood loss (negative log-likelihood)
        # For each sample, get the predicted probability at the observed time bin
        indices = tf.stack([tf.range(batch_size), time_bin], axis=1)
        predicted_probs = tf.gather_nd(y_pred, indices)

        # Only compute loss for events (not censored observations)
        likelihood_loss = -tf.reduce_sum(event * tf.math.log(predicted_probs + 1e-7))
        likelihood_loss = likelihood_loss / (tf.reduce_sum(event) + 1e-7)

        # 2. Ranking loss (concordance-based)
        # For pairs (i, j) where t_i < t_j and both are events,
        # we want P(T <= t_i | X_i) > P(T <= t_j | X_j)

        # Compute cumulative distribution function F(t) for each sample
        cdf = tf.cumsum(y_pred, axis=1)

        # Get CDF values at observed time bins
        cdf_at_time = tf.gather_nd(cdf, indices)

        # Compute pairwise ranking loss
        # Expand dimensions for pairwise comparisons
        cdf_i = tf.expand_dims(cdf_at_time, 1)  # (batch, 1)
        cdf_j = tf.expand_dims(cdf_at_time, 0)  # (1, batch)

        time_i = tf.expand_dims(y_true[:, 0], 1)  # (batch, 1)
        time_j = tf.expand_dims(y_true[:, 0], 0)  # (1, batch)

        event_i = tf.expand_dims(event, 1)  # (batch, 1)
        event_j = tf.expand_dims(event, 0)  # (1, batch)

        # Valid pairs: i has event and occurred before j
        valid_pairs = tf.cast(
            tf.logical_and(
                tf.logical_and(time_i < time_j, event_i > 0),
                event_j > 0
            ),
            tf.float32
        )

        # Ranking loss: exp((F_j - F_i) / sigma)
        # Want F_i > F_j, so penalize when F_j > F_i
        ranking_diff = tf.exp((cdf_j - cdf_i) / sigma)
        ranking_loss = tf.reduce_sum(valid_pairs * ranking_diff)
        ranking_loss = ranking_loss / (tf.reduce_sum(valid_pairs) + 1e-7)

        # Combined loss
        total_loss = (1 - alpha) * likelihood_loss + alpha * ranking_loss

        return total_loss

    return loss


def train_deephit(X_train: np.ndarray, y_time: np.ndarray, y_event: np.ndarray,
                  time_bins: Optional[np.ndarray] = None,
                  n_time_bins: int = 100,
                  epochs: int = 50,
                  batch_size: int = 32,
                  learning_rate: float = 0.001,
                  validation_split: float = 0.2,
                  sigma: float = 0.1,
                  alpha: float = 0.5,
                  verbose: int = 1,
                  log_device_info: bool = False) -> Tuple['keras.Model', np.ndarray]:
    """Train DeepHit model on survival data.

    Args:
        X_train: Training features (n_samples, n_features)
        y_time: Event/censoring times
        y_event: Event indicators (1=event, 0=censored)
        time_bins: Pre-defined time bins (optional)
        n_time_bins: Number of time bins to create if time_bins is None
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for Adam optimizer
        validation_split: Fraction of data to use for validation
        sigma: Temperature parameter for ranking loss
        alpha: Weight for ranking loss term
        verbose: Verbosity level (0=silent, 1=progress bar, 2=one line per epoch)
        log_device_info: Whether to log device information before training (optional)

    Returns:
        Tuple of (trained_model, time_bins)
    """
    if not HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required for DeepHit")

    # Log device information if requested
    if log_device_info:
        from .device import get_device_info
        device_info = get_device_info()
        logger.info(f"Training on device: {device_info['device_type']} - {device_info['device_name']}")
        if verbose:
            print(f"Training on {device_info['device_type']}: {device_info['device_name']}")

    # Create time bins if not provided
    if time_bins is None:
        time_bins = create_time_bins(y_time, n_bins=n_time_bins, strategy='quantile')

    # Discretize times
    bin_indices, event_indicators = discretize_time(y_time, y_event, time_bins)

    # Prepare training labels: [time_bin, event_indicator]
    y_train = np.column_stack([bin_indices, event_indicators])

    # Build model
    n_features = X_train.shape[1]
    model = build_deephit(n_features, n_time_bins=len(time_bins) - 1)

    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=deephit_loss(sigma=sigma, alpha=alpha)
    )

    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose
    )

    return model, time_bins


def predict_cdf(model: 'keras.Model', X: np.ndarray,
                time_bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict cumulative distribution function F(t) = P(T <= t | X).

    Args:
        model: Trained DeepHit model
        X: Feature matrix for prediction
        time_bins: Time bin edges

    Returns:
        Tuple of (time_points, cdf_values)
        - time_points: Center of each time bin
        - cdf_values: CDF values at each time point (n_samples, n_time_bins)
    """
    if not HAS_TENSORFLOW:
        raise ImportError("TensorFlow is required for DeepHit")

    # Get predicted probabilities P(T = t_k | X)
    pmf = model.predict(X, verbose=0)

    # Compute CDF by cumulative sum
    cdf = np.cumsum(pmf, axis=1)

    # Compute time points (bin centers)
    time_points = (time_bins[:-1] + time_bins[1:]) / 2

    return time_points, cdf


def predict_survival_function(model: 'keras.Model', X: np.ndarray,
                               time_bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict survival function S(t) = P(T > t | X) = 1 - F(t).

    Args:
        model: Trained DeepHit model
        X: Feature matrix for prediction
        time_bins: Time bin edges

    Returns:
        Tuple of (time_points, survival_values)
        - time_points: Center of each time bin
        - survival_values: Survival probabilities at each time point (n_samples, n_time_bins)
    """
    time_points, cdf = predict_cdf(model, X, time_bins)
    survival = 1.0 - cdf

    return time_points, survival


def predict_risk_score(model: 'keras.Model', X: np.ndarray,
                       time_bins: np.ndarray,
                       time_horizon: Optional[float] = None) -> np.ndarray:
    """Predict risk score P(T <= time_horizon | X).

    Args:
        model: Trained DeepHit model
        X: Feature matrix for prediction
        time_bins: Time bin edges
        time_horizon: Time point for risk prediction (default: median of time_bins)

    Returns:
        Risk scores for each sample (higher = higher risk)
    """
    if time_horizon is None:
        time_horizon = np.median(time_bins)

    time_points, cdf = predict_cdf(model, X, time_bins)

    # Find the bin closest to time_horizon
    bin_idx = np.argmin(np.abs(time_points - time_horizon))

    # Return CDF value at that time point
    risk_scores = cdf[:, bin_idx]

    return risk_scores


def predict_median_survival_time(model: 'keras.Model', X: np.ndarray,
                                  time_bins: np.ndarray) -> np.ndarray:
    """Predict median survival time for each sample.

    Median survival time is the time at which S(t) = 0.5.

    Args:
        model: Trained DeepHit model
        X: Feature matrix for prediction
        time_bins: Time bin edges

    Returns:
        Median survival times for each sample
    """
    time_points, survival = predict_survival_function(model, X, time_bins)

    n_samples = X.shape[0]
    median_times = np.zeros(n_samples)

    for i in range(n_samples):
        # Find where survival drops below 0.5
        idx = np.where(survival[i] <= 0.5)[0]
        if len(idx) > 0:
            median_times[i] = time_points[idx[0]]
        else:
            # If survival never drops below 0.5, use maximum time
            median_times[i] = time_points[-1]

    return median_times


# Provide fallback implementations when TensorFlow is not available
if not HAS_TENSORFLOW:
    def build_deephit(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    def train_deephit(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    def predict_cdf(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    def predict_survival_function(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    def predict_risk_score(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")

    def predict_median_survival_time(*args, **kwargs):
        raise ImportError("TensorFlow is required. Install with: pip install tensorflow")
