"""Neural Network model for failure prediction using PyTorch."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from typing import Dict, Tuple, List, Optional


def get_device():
    """Get best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class FailureMLP(nn.Module):
    """Multi-Layer Perceptron for binary classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class FailureNeuralNetwork:
    """PyTorch Neural Network for failure prediction.

    Features:
    - MLP architecture with BatchNorm and Dropout
    - Class weight support for imbalanced data
    - Learning rate scheduling
    - Early stopping
    - MPS/CUDA/CPU support
    """

    def __init__(
        self,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        device: str = None
    ):
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.device = torch.device(device) if device else get_device()

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.feature_names_ = None
        self.training_history_ = None
        self.training_metrics_ = None
        self.input_dim_ = None

    def _compute_class_weights(self, y: np.ndarray) -> torch.Tensor:
        """Compute class weights for imbalanced data."""
        n_samples = len(y)
        n_positive = np.sum(y == 1)
        n_negative = np.sum(y == 0)

        # Weight inversely proportional to class frequency
        weight_positive = n_samples / (2 * n_positive) if n_positive > 0 else 1.0
        weight_negative = n_samples / (2 * n_negative) if n_negative > 0 else 1.0

        # Normalize
        total = weight_positive + weight_negative
        return torch.tensor([weight_positive / total * 2], dtype=torch.float32, device=self.device)

    def fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        feature_names: list = None,
        verbose: bool = True
    ):
        if feature_names:
            self.feature_names_ = feature_names
        elif hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'feature_{i}' for i in range(X.shape[1])]

        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        self.input_dim_ = X_arr.shape[1]

        # Create model
        self.model = FailureMLP(
            self.input_dim_,
            self.hidden_dims,
            self.dropout_rate
        ).to(self.device)

        # Compute class weights
        pos_weight = self._compute_class_weights(y_arr)

        # Loss and optimizer
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        # Create DataLoaders
        X_tensor = torch.tensor(X_arr, dtype=torch.float32)
        y_tensor = torch.tensor(y_arr, dtype=torch.float32).unsqueeze(1)
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_arr = X_val.values if hasattr(X_val, 'values') else X_val
            y_val_arr = y_val.values if hasattr(y_val, 'values') else y_val
            X_val_tensor = torch.tensor(X_val_arr, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val_arr, dtype=torch.float32).unsqueeze(1)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        # Training history
        self.training_history_ = {
            'train_loss': [], 'val_loss': [],
            'train_f1': [], 'val_f1': []
        }

        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_preds, train_labels = [], []

            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                train_preds.extend((outputs.detach().cpu().numpy() > 0.5).astype(int).flatten())
                train_labels.extend(batch_y.cpu().numpy().flatten())

            train_loss /= len(train_loader)
            train_f1 = f1_score(train_labels, train_preds, zero_division=0)

            self.training_history_['train_loss'].append(train_loss)
            self.training_history_['train_f1'].append(train_f1)

            # Validation
            if val_loader:
                self.model.eval()
                val_loss = 0.0
                val_preds, val_labels = [], []

                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)

                        val_loss += loss.item()
                        val_preds.extend((outputs.cpu().numpy() > 0.5).astype(int).flatten())
                        val_labels.extend(batch_y.cpu().numpy().flatten())

                val_loss /= len(val_loader)
                val_f1 = f1_score(val_labels, val_preds, zero_division=0)

                self.training_history_['val_loss'].append(val_loss)
                self.training_history_['val_f1'].append(val_f1)

                self.scheduler.step(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1

                if patience_counter >= self.early_stopping_patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_f1={val_f1:.4f}")

        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)

        # Calculate final metrics
        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1]

        self.training_metrics_ = {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'epochs_trained': len(self.training_history_['train_loss'])
        }

        return self

    def predict(self, X) -> np.ndarray:
        X_arr = X.values if hasattr(X, 'values') else X
        X_tensor = torch.tensor(X_arr, dtype=torch.float32).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = (outputs.cpu().numpy() > 0.5).astype(int).flatten()

        return predictions

    def predict_proba(self, X) -> np.ndarray:
        X_arr = X.values if hasattr(X, 'values') else X
        X_tensor = torch.tensor(X_arr, dtype=torch.float32).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor).cpu().numpy().flatten()
            proba = np.column_stack([1 - outputs, outputs])

        return proba

    def evaluate(self, X, y) -> Dict:
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y

        y_pred = self.predict(X_arr)
        y_prob = self.predict_proba(X_arr)[:, 1]

        return {
            'accuracy': accuracy_score(y_arr, y_pred),
            'precision': precision_score(y_arr, y_pred, zero_division=0),
            'recall': recall_score(y_arr, y_pred, zero_division=0),
            'f1': f1_score(y_arr, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_arr, y_prob) if len(np.unique(y_arr)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_arr, y_pred).tolist()
        }

    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim_,
            'hidden_dims': self.hidden_dims,
            'dropout_rate': self.dropout_rate,
            'feature_names': self.feature_names_,
            'training_history': self.training_history_,
            'training_metrics': self.training_metrics_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FailureNeuralNetwork':
        checkpoint = torch.load(filepath, map_location=get_device())

        instance = cls(
            hidden_dims=checkpoint['hidden_dims'],
            dropout_rate=checkpoint['dropout_rate']
        )
        instance.input_dim_ = checkpoint['input_dim']
        instance.feature_names_ = checkpoint['feature_names']
        instance.training_history_ = checkpoint['training_history']
        instance.training_metrics_ = checkpoint['training_metrics']

        instance.model = FailureMLP(
            instance.input_dim_,
            instance.hidden_dims,
            instance.dropout_rate
        ).to(instance.device)
        instance.model.load_state_dict(checkpoint['model_state_dict'])

        return instance


def train_neural_network(X_train, y_train, X_val=None, y_val=None, feature_names: list = None, **kwargs) -> Tuple[FailureNeuralNetwork, Dict]:
    model = FailureNeuralNetwork(**kwargs)
    model.fit(X_train, y_train, X_val, y_val, feature_names=feature_names)

    results = {
        'training_metrics': model.training_metrics_,
        'training_history': model.training_history_
    }

    if X_val is not None:
        results['validation_metrics'] = model.evaluate(X_val, y_val)

    return model, results
