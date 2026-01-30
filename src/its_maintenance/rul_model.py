"""RUL (Remaining Useful Life) prediction using LSTM."""

import numpy as np
import tensorflow as tf
from tensorflow import keras


def build_lstm_model(sequence_length: int, n_features: int) -> keras.Model:
    """Build LSTM model for RUL prediction.

    Args:
        sequence_length: Length of input sequences
        n_features: Number of features per timestep

    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        keras.layers.LSTM(
            64,
            input_shape=(sequence_length, n_features),
            return_sequences=True
        ),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32, return_sequences=False),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    return model


def train_lstm_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    epochs: int = 50
) -> keras.callbacks.History:
    """Train LSTM model with early stopping.

    Args:
        model: Compiled Keras model
        X_train: Training sequences (samples, sequence_length, n_features)
        y_train: Training targets (samples,)
        X_val: Validation sequences (optional)
        y_val: Validation targets (optional)
        epochs: Maximum number of training epochs

    Returns:
        Training history object
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True
        )
    ]

    validation_data = None
    if X_val is not None and y_val is not None:
        validation_data = (X_val, y_val)

    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0
    )

    return history


def predict_rul(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Predict RUL values for input sequences.

    Args:
        model: Trained Keras model
        X: Input sequences (samples, sequence_length, n_features)

    Returns:
        Flattened RUL predictions (samples,)
    """
    predictions = model.predict(X, verbose=0)
    return predictions.flatten()
