"""Basic tests for ITS Predictive Maintenance POC."""

import sys
import os
import numpy as np
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from its_maintenance.data import (
    generate_sample_data,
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
    evaluate_rul_model
)


class TestDataGeneration:
    """Tests for data generation module."""

    def test_data_generation_shape(self):
        """Test that data generation produces correct shape."""
        df = generate_sample_data(n_samples=100)
        assert len(df) == 100
        assert len(df.columns) == 10  # 8 features + failure + rul_hours

    def test_data_generation_types(self):
        """Test that data has correct types."""
        df = generate_sample_data(n_samples=100)

        # Check feature ranges
        assert df['cpu_usage'].min() >= 0
        assert df['cpu_usage'].max() <= 100
        assert df['failure'].isin([0, 1]).all()
        assert (df['rul_hours'] > 0).all()

    def test_data_generation_features(self):
        """Test that all expected features are present."""
        df = generate_sample_data(n_samples=100)
        expected_features = get_feature_names()

        for feature in expected_features:
            assert feature in df.columns

    def test_prepare_failure_data(self):
        """Test failure data preparation."""
        df = generate_sample_data(n_samples=100)
        X_train, X_test, y_train, y_test = prepare_failure_data(df)

        assert X_train.shape[0] == 80  # 80% train
        assert X_test.shape[0] == 20   # 20% test
        assert X_train.shape[1] == 8   # 8 features
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_prepare_rul_data(self):
        """Test RUL data preparation with sliding window."""
        df = generate_sample_data(n_samples=100)
        sequence_length = 10
        X_train, X_test, y_train, y_test = prepare_rul_data(df, sequence_length=sequence_length)

        # Check shape: (samples, sequence_length, n_features)
        assert X_train.shape[1] == sequence_length
        assert X_train.shape[2] == 8  # 8 features


class TestFailureModel:
    """Tests for failure prediction models."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data for tests."""
        df = generate_sample_data(n_samples=200, random_state=42)
        return prepare_failure_data(df)

    def test_rf_model_training(self, sample_data):
        """Test Random Forest model trains and predicts."""
        X_train, X_test, y_train, y_test = sample_data

        model = train_rf_model(X_train, y_train)
        predictions = model.predict(X_test)

        assert len(predictions) == len(y_test)
        assert set(predictions).issubset({0, 1})

    def test_xgb_model_training(self, sample_data):
        """Test XGBoost model trains and predicts."""
        X_train, X_test, y_train, y_test = sample_data

        model = train_xgb_model(X_train, y_train)
        predictions = model.predict(X_test)

        assert len(predictions) == len(y_test)
        assert set(predictions).issubset({0, 1})

    def test_ensemble_predict(self, sample_data):
        """Test ensemble prediction."""
        X_train, X_test, y_train, y_test = sample_data

        rf_model = train_rf_model(X_train, y_train)
        xgb_model = train_xgb_model(X_train, y_train)

        predictions, probabilities = ensemble_predict(rf_model, xgb_model, X_test)

        assert len(predictions) == len(y_test)
        assert len(probabilities) == len(y_test)
        assert (probabilities >= 0).all() and (probabilities <= 1).all()

    def test_feature_importance(self, sample_data):
        """Test feature importance extraction."""
        X_train, X_test, y_train, y_test = sample_data
        feature_names = get_feature_names()

        rf_model = train_rf_model(X_train, y_train)
        xgb_model = train_xgb_model(X_train, y_train)

        importance = get_feature_importance(rf_model, xgb_model, feature_names)

        assert len(importance) == len(feature_names)
        assert all(v >= 0 for v in importance.values())


class TestRULModel:
    """Tests for RUL prediction model."""

    @pytest.fixture
    def sample_sequences(self):
        """Generate sample sequences for tests."""
        df = generate_sample_data(n_samples=200, random_state=42)
        return prepare_rul_data(df, sequence_length=10)

    def test_lstm_model_build(self):
        """Test LSTM model builds correctly."""
        model = build_lstm_model(sequence_length=10, n_features=8)

        assert model is not None
        # Check input shape
        assert model.input_shape == (None, 10, 8)
        # Check output shape
        assert model.output_shape == (None, 1)

    def test_lstm_model_training(self, sample_sequences):
        """Test LSTM model trains."""
        X_train, X_test, y_train, y_test = sample_sequences

        model = build_lstm_model(sequence_length=10, n_features=8)
        history = train_lstm_model(model, X_train[:50], y_train[:50], epochs=2)

        assert 'loss' in history.history
        assert len(history.history['loss']) > 0

    def test_lstm_predict(self, sample_sequences):
        """Test LSTM prediction."""
        X_train, X_test, y_train, y_test = sample_sequences

        model = build_lstm_model(sequence_length=10, n_features=8)
        train_lstm_model(model, X_train[:50], y_train[:50], epochs=2)

        predictions = predict_rul(model, X_test[:10])

        assert len(predictions) == 10
        assert predictions.ndim == 1


class TestEvaluation:
    """Tests for evaluation metrics."""

    def test_failure_metrics(self):
        """Test failure model evaluation returns expected metrics."""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_prob = np.array([0.2, 0.6, 0.8, 0.9, 0.3, 0.4])

        metrics = evaluate_failure_model(y_true, y_pred, y_prob)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'auc_roc' in metrics
        assert 'confusion_matrix' in metrics

        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1'] <= 1

    def test_rul_metrics(self):
        """Test RUL model evaluation returns expected metrics."""
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 380, 520])

        metrics = evaluate_rul_model(y_true, y_pred)

        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'r2' in metrics

        assert metrics['rmse'] >= 0
        assert metrics['mae'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
