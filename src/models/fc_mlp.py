"""
FC-MLP: Functional Connectivity Multi-Layer Perceptron
Binary classifier: schizophrenia vs healthy (bipolar removed - hard to obtain dataset)

Supports two model backends via FCMLPInference:
  - 'pytorch': original FCMLP neural network (default for legacy checkpoints)
  - 'sklearn':  SVM / Logistic Regression saved via pickle (v2.1 schiz, v1.1 parkinson)

Checkpoint format for sklearn backend:
  {
    'model_backend': 'sklearn',
    'sklearn_model': pickle_bytes,   # fitted sklearn estimator
    'scaler':        pickle_bytes,   # fitted StandardScaler (required)
    'pca':           pickle_bytes,   # fitted PCA (optional, None if unused)
    'feature_mask':  list[bool],     # first-stage boolean mask (literature ROIs)
    'second_mask':   list[bool],     # second-stage boolean mask (ANOVA/within-fold)
    'class_names':   list[str],
    'model_config':  {'n_classes': int, 'input_dim': int, 'model_type': str},
    'metrics':       dict,
    'timestamp':     str,
    'experiment':    str,
    'git_commit':    str,            # git commit hash that produced this checkpoint
    'dataset_fingerprint': str,      # MD5 of sorted subject IDs used in training
    'training_timestamp': str,       # ISO 8601 UTC timestamp when training completed
  }
"""

import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FCMLP(nn.Module):
    """
    MLP for functional connectivity-based classification
    Input: 6670 FC features (116 ROIs upper triangular) or reduced feature set
    Output: 2 classes (schizophrenia, healthy) - binary classification
    """
    
    def __init__(self, 
                 input_dim: int = 6670,
                 hidden_dims: list = [512, 256],
                 n_classes: int = 3,
                 dropout: float = 0.5):
        """
        Initialize FC-MLP
        
        Args:
            input_dim: Number of FC features (default 6670 for 116 ROIs)
            hidden_dims: Hidden layer dimensions
            n_classes: Number of output classes
            dropout: Dropout probability
        """
        super(FCMLP, self).__init__()
        
        self.input_dim = input_dim
        self.n_classes = n_classes
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, n_classes))
        
        self.network = nn.Sequential(*layers)
        
        logger.info(f"FC-MLP initialized: {input_dim} -> {hidden_dims} -> {n_classes}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, 6670)
        Returns:
            Logits (batch_size, 3)
        """
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities (softmax)"""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predicted class labels"""
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=1)


class FCMLPInference:
    """
    Inference wrapper for deployed models.

    Supports two backends:
      - 'pytorch': original FCMLP neural network (default / legacy)
      - 'sklearn':  SVM / Logistic Regression (v2.1 schiz, v1.1 parkinson)

    The predict() output format is identical for both backends:
      {'predicted_class', 'predicted_label', 'probabilities', 'confidence'}
    """

    def __init__(self,
                 model_path: str,
                 device: str = 'cpu',
                 n_classes: int = None,
                 hidden_dims: list = None,
                 input_dim: int = 6670,
                 class_names: list = None):
        self.device = device

        # ------------------------------------------------------------------
        # Load checkpoint (works for both torch .pth and sklearn payloads
        # stored inside a torch-saved dict)
        # ------------------------------------------------------------------
        checkpoint = torch.load(model_path, map_location=device)

        self.model_backend = checkpoint.get('model_backend', 'pytorch') \
            if isinstance(checkpoint, dict) else 'pytorch'

        # ── SKLEARN BACKEND ────────────────────────────────────────────────
        if self.model_backend == 'sklearn':
            self.model = None  # no PyTorch model
            self.sklearn_model = pickle.loads(checkpoint['sklearn_model'])
            self.scaler = pickle.loads(checkpoint['scaler']) \
                if checkpoint.get('scaler') else None
            self.pca = pickle.loads(checkpoint['pca']) \
                if checkpoint.get('pca') else None

            # Two-stage feature masks
            raw_mask = checkpoint.get('feature_mask')
            self.feature_mask = np.array(raw_mask, dtype=bool) \
                if raw_mask is not None else None

            raw_mask2 = checkpoint.get('second_mask')
            self.second_mask = np.array(raw_mask2, dtype=bool) \
                if raw_mask2 is not None else None

            self.selected_features = None  # not used in sklearn path

            model_config = checkpoint.get('model_config', {})
            self.n_classes = model_config.get('n_classes', 2)

            # Youden's J threshold stored at training time; fall back to 0.5
            self.decision_threshold = float(
                checkpoint.get('decision_threshold', 0.5)
            )

            if 'class_names' in checkpoint:
                self.class_names = checkpoint['class_names']
            elif class_names is not None:
                self.class_names = class_names
            else:
                self.class_names = ['healthy', 'disease'] \
                    if self.n_classes == 2 \
                    else [f'class_{i}' for i in range(self.n_classes)]

            logger.info(
                f"Sklearn model ({model_config.get('model_type', 'unknown')}) "
                f"loaded from {model_path} "
                f"({self.n_classes} classes: {self.class_names})"
            )

        # ── PYTORCH BACKEND ───────────────────────────────────────────────
        else:
            self.sklearn_model = None
            self.decision_threshold = 0.5  # PyTorch path uses argmax, threshold unused

            if isinstance(checkpoint, dict) and 'model_config' in checkpoint:
                model_config = checkpoint['model_config']
                state_dict = checkpoint['model_state_dict']

                self.n_classes = model_config['n_classes']
                model_hidden_dims = model_config.get('hidden_dims', [512, 256])
                model_input_dim = model_config.get('input_dim', 6670)
                model_dropout = model_config.get('dropout', 0.5)

                raw_mask = checkpoint.get('feature_mask')
                self.feature_mask = np.array(raw_mask, dtype=bool) \
                    if raw_mask is not None else None
                self.selected_features = checkpoint.get('selected_features')

                # Optional sklearn pre-processing transforms stored alongside
                # a pytorch model (e.g. v2.1 shallow MLP from v4_svm_lr.py)
                raw_mask2 = checkpoint.get('second_mask')
                self.second_mask = np.array(raw_mask2, dtype=bool) \
                    if raw_mask2 is not None else None
                self.scaler = pickle.loads(checkpoint['scaler']) \
                    if checkpoint.get('scaler') else None
                self.pca = pickle.loads(checkpoint['pca']) \
                    if checkpoint.get('pca') else None

                if 'class_names' in checkpoint:
                    self.class_names = checkpoint['class_names']
                elif class_names is not None:
                    self.class_names = class_names
                else:
                    self.class_names = ['healthy', 'disease'] \
                        if self.n_classes == 2 \
                        else [f'class_{i}' for i in range(self.n_classes)]
            else:
                # Simple state_dict (legacy / testing)
                if n_classes is None:
                    raise ValueError(
                        "n_classes must be provided when loading a bare state_dict"
                    )
                state_dict = checkpoint
                self.n_classes = n_classes
                model_hidden_dims = hidden_dims or [512, 256]
                model_input_dim = input_dim
                model_dropout = 0.5
                self.feature_mask = None
                self.selected_features = None
                self.second_mask = None
                self.scaler = None
                self.pca = None
                self.class_names = class_names or (
                    ['healthy', 'disease'] if n_classes == 2
                    else [f'class_{i}' for i in range(n_classes)]
                )

            self.model = FCMLP(
                input_dim=model_input_dim,
                hidden_dims=model_hidden_dims,
                n_classes=self.n_classes,
                dropout=model_dropout,
            )
            self.model.load_state_dict(state_dict)
            self.model.to(device)
            self.model.eval()

            logger.info(
                f"PyTorch FCMLP loaded from {model_path} "
                f"({self.n_classes} classes: {self.class_names})"
            )

    # ------------------------------------------------------------------
    def predict(self, fc_features: np.ndarray) -> Dict:
        """
        Predict class for a single FC feature vector or a batch.

        Args:
            fc_features: shape (6670,) or (batch, 6670) — raw AAL FC features
        Returns:
            Dict: predicted_class, predicted_label, probabilities, confidence
        """
        if fc_features.ndim == 1:
            fc_features = fc_features[np.newaxis, :]

        # ── Stage 1: literature / explicit feature mask ──────────────────
        if self.feature_mask is not None:
            fc_features = fc_features[:, self.feature_mask]
        elif self.selected_features is not None:
            fc_features = fc_features[:, self.selected_features]

        # ── SKLEARN PATH ─────────────────────────────────────────────────
        if self.model_backend == 'sklearn':
            # Stage 2: within-fold ANOVA mask (schiz v4 only)
            if self.second_mask is not None:
                fc_features = fc_features[:, self.second_mask]

            # Stage 3: StandardScaler
            if self.scaler is not None:
                fc_features = self.scaler.transform(fc_features)

            # Stage 4: optional PCA
            if self.pca is not None:
                fc_features = self.pca.transform(fc_features)

            probs_np = self.sklearn_model.predict_proba(fc_features)[0]
            # Use Youden's J threshold if stored in checkpoint, else 0.5
            threshold = getattr(self, 'decision_threshold', 0.5)
            pred_class = 1 if probs_np[1] >= threshold else 0

        # ── PYTORCH PATH ─────────────────────────────────────────────────
        else:
            # Apply optional pre-processing transforms stored in checkpoint
            # (used by v2.1 shallow MLP from v4_svm_lr.py)
            if self.second_mask is not None:
                fc_features = fc_features[:, self.second_mask]
            if self.scaler is not None:
                fc_features = self.scaler.transform(fc_features)
            if self.pca is not None:
                fc_features = self.pca.transform(fc_features)

            fc_tensor = torch.FloatTensor(fc_features).to(self.device)
            with torch.no_grad():
                logits = self.model(fc_tensor)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
            probs_np = probs.cpu().numpy()[0]
            pred_class = int(preds.cpu().numpy()[0])

        # ── Unified output (same format for both backends) ───────────────
        prob_dict = {
            name: float(probs_np[i])
            for i, name in enumerate(self.class_names)
        }
        return {
            'predicted_class': pred_class,
            'predicted_label': self.class_names[pred_class],
            'probabilities': prob_dict,
            'confidence': float(probs_np[pred_class]),
        }
