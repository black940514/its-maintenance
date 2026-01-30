"""Model export utilities for production deployment."""

import json
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List
import numpy as np
import hashlib


class ModelExporter:
    """Export trained models for production deployment.

    Creates a versioned model package with:
    - Trained model
    - Preprocessing pipeline
    - Feature configuration
    - Optimal threshold
    - Metadata and metrics
    """

    def __init__(
        self,
        model: Any,
        preprocessor: Any = None,
        version: str = None
    ):
        """Initialize exporter.

        Args:
            model: Trained model
            preprocessor: Preprocessing pipeline (optional)
            version: Version string (auto-generated if None)
        """
        self.model = model
        self.preprocessor = preprocessor
        self.version = version or self._generate_version()

    def _generate_version(self) -> str:
        """Generate version string based on timestamp."""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def export(
        self,
        output_dir: str,
        model_name: str = "failure_prediction",
        feature_names: List[str] = None,
        optimal_threshold: float = 0.5,
        metrics: Dict = None,
        metadata: Dict = None
    ) -> str:
        """Export model package.

        Args:
            output_dir: Base output directory
            model_name: Name for the model
            feature_names: List of feature names in order
            optimal_threshold: Classification threshold
            metrics: Model performance metrics
            metadata: Additional metadata

        Returns:
            Path to exported model directory
        """
        # Create version directory
        export_path = Path(output_dir) / f"{model_name}_v{self.version}"
        export_path.mkdir(parents=True, exist_ok=True)

        # 1. Save model
        model_path = export_path / "model.joblib"
        joblib.dump(self.model, model_path)

        # 2. Save preprocessor
        if self.preprocessor is not None:
            preprocessor_path = export_path / "preprocessor.joblib"
            joblib.dump(self.preprocessor, preprocessor_path)

        # 3. Create config
        config = {
            "model_name": model_name,
            "version": self.version,
            "created_at": datetime.now().isoformat(),
            "optimal_threshold": optimal_threshold,
            "feature_names": feature_names or [],
            "n_features": len(feature_names) if feature_names else 0,
            "has_preprocessor": self.preprocessor is not None,
            "model_type": type(self.model).__name__
        }

        # 4. Add metrics
        if metrics:
            config["metrics"] = metrics

        # 5. Add metadata
        if metadata:
            config["metadata"] = metadata

        # 6. Calculate model hash for integrity
        with open(model_path, 'rb') as f:
            config["model_hash"] = hashlib.sha256(f.read()).hexdigest()[:16]

        # Save config
        config_path = export_path / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        # 7. Create requirements
        requirements = self._get_requirements()
        req_path = export_path / "requirements.txt"
        with open(req_path, 'w') as f:
            f.write("\n".join(requirements))

        # 8. Create README
        readme = self._create_readme(config)
        readme_path = export_path / "README.md"
        with open(readme_path, 'w') as f:
            f.write(readme)

        print(f"Model exported to: {export_path}")
        print(f"  - model.joblib: {model_path.stat().st_size / 1024:.1f} KB")
        if self.preprocessor:
            print(f"  - preprocessor.joblib")
        print(f"  - config.json")
        print(f"  - requirements.txt")
        print(f"  - README.md")

        return str(export_path)

    def _get_requirements(self) -> List[str]:
        """Get package requirements for the model."""
        requirements = [
            "numpy>=1.21.0",
            "pandas>=1.3.0",
            "scikit-learn>=1.0.0",
            "joblib>=1.1.0"
        ]

        model_type = type(self.model).__name__.lower()

        if 'xgb' in model_type or 'xgboost' in model_type:
            requirements.append("xgboost>=1.6.0")
        if 'lgbm' in model_type or 'lightgbm' in model_type:
            requirements.append("lightgbm>=3.3.0")
        if 'catboost' in model_type:
            requirements.append("catboost>=1.0.0")

        return requirements

    def _create_readme(self, config: Dict) -> str:
        """Create README for the model package."""
        readme = f"""# {config['model_name']} v{config['version']}

## Model Information
- **Type**: {config['model_type']}
- **Created**: {config['created_at']}
- **Features**: {config['n_features']}
- **Optimal Threshold**: {config['optimal_threshold']}
- **Model Hash**: {config['model_hash']}

## Performance Metrics
"""
        if 'metrics' in config:
            for key, value in config['metrics'].items():
                if isinstance(value, (int, float)):
                    readme += f"- **{key}**: {value:.4f}\n"

        readme += """
## Usage

```python
import joblib
import json

# Load model
model = joblib.load('model.joblib')

# Load config
with open('config.json') as f:
    config = json.load(f)

# Load preprocessor (if exists)
preprocessor = joblib.load('preprocessor.joblib') if config['has_preprocessor'] else None

# Make predictions
def predict(X):
    if preprocessor:
        X = preprocessor.transform(X)
    proba = model.predict_proba(X)[:, 1]
    predictions = (proba >= config['optimal_threshold']).astype(int)
    return predictions, proba
```

## Feature Order
"""
        if config.get('feature_names'):
            for i, feat in enumerate(config['feature_names']):
                readme += f"{i+1}. {feat}\n"

        return readme


class ModelLoader:
    """Load exported model package."""

    def __init__(self, model_dir: str):
        """Initialize loader.

        Args:
            model_dir: Path to exported model directory
        """
        self.model_dir = Path(model_dir)
        self.config = None
        self.model = None
        self.preprocessor = None

    def load(self):
        """Load model and configuration."""
        # Load config
        config_path = self.model_dir / "config.json"
        with open(config_path) as f:
            self.config = json.load(f)

        # Load model
        model_path = self.model_dir / "model.joblib"
        self.model = joblib.load(model_path)

        # Load preprocessor if exists
        preprocessor_path = self.model_dir / "preprocessor.joblib"
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)

        return self

    def predict(self, X) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            self.load()

        if self.preprocessor:
            X = self.preprocessor.transform(X)

        proba = self.model.predict_proba(X)[:, 1]
        threshold = self.config.get('optimal_threshold', 0.5)
        predictions = (proba >= threshold).astype(int)

        return predictions

    def predict_proba(self, X) -> np.ndarray:
        """Predict probabilities."""
        if self.model is None:
            self.load()

        if self.preprocessor:
            X = self.preprocessor.transform(X)

        return self.model.predict_proba(X)

    def get_feature_names(self) -> List[str]:
        """Get expected feature names."""
        if self.config is None:
            self.load()
        return self.config.get('feature_names', [])

    def get_threshold(self) -> float:
        """Get optimal threshold."""
        if self.config is None:
            self.load()
        return self.config.get('optimal_threshold', 0.5)


def export_model(
    model: Any,
    output_dir: str,
    model_name: str = "failure_prediction",
    preprocessor: Any = None,
    feature_names: List[str] = None,
    threshold: float = 0.5,
    metrics: Dict = None
) -> str:
    """Convenience function to export model.

    Args:
        model: Trained model
        output_dir: Output directory
        model_name: Name for the model
        preprocessor: Preprocessing pipeline
        feature_names: Feature names
        threshold: Classification threshold
        metrics: Performance metrics

    Returns:
        Path to exported model
    """
    exporter = ModelExporter(model, preprocessor)
    return exporter.export(
        output_dir=output_dir,
        model_name=model_name,
        feature_names=feature_names,
        optimal_threshold=threshold,
        metrics=metrics
    )


def load_model(model_dir: str) -> ModelLoader:
    """Convenience function to load model."""
    loader = ModelLoader(model_dir)
    loader.load()
    return loader
