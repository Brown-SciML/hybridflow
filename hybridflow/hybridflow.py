"""
HybridFlow: Unified aleatoric and epistemic uncertainty quantification.

This module implements the core HybridFlow architecture, which combines:
  - A Conditional Masked Autoregressive Flow (CMAF) for aleatoric uncertainty
  - Any probabilistic predictor for epistemic uncertainty and prediction

Reference:
    Van Katwyk & Bergen (2025). HybridFlow: Quantification of Aleatoric and
    Epistemic Uncertainty with a Single Hybrid Model. TMLR.
"""

import warnings
import numpy as np
import torch
import torch.nn as nn

from .nf import ConditionalNormalizingFlow
from .predictor import MCDropoutMLP


class HybridFlow(nn.Module):
    """
    HybridFlow: a modular hybrid architecture for uncertainty quantification.

    Combines a conditional normalizing flow (for aleatoric uncertainty) with a
    probabilistic predictor (for epistemic uncertainty). The flow's latent
    representation z is concatenated with the original inputs x and fed into
    the predictor, enriching its inputs with distributional structure.

    Args:
        input_size (int): Dimensionality of input features x.
        normalizing_flow (ConditionalNormalizingFlow, optional): Pre-built NF
            module. If None, a default CMAF is constructed.
        predictor (nn.Module, optional): A probabilistic predictor that accepts
            (input_size + latent_dim) features and returns (mean, variance).
            If None, a default MCDropoutMLP is constructed.
        flow_kwargs (dict, optional): Keyword arguments forwarded to
            ConditionalNormalizingFlow when `normalizing_flow` is None.
        predictor_kwargs (dict, optional): Keyword arguments forwarded to
            MCDropoutMLP when `predictor` is None.
        n_aleatoric_samples (int): Number of samples drawn from the flow to
            estimate aleatoric uncertainty at inference time. Default: 100.
    """

    def __init__(
        self,
        input_size: int,
        normalizing_flow: "ConditionalNormalizingFlow | None" = None,
        predictor: "nn.Module | None" = None,
        flow_kwargs: dict | None = None,
        predictor_kwargs: dict | None = None,
        n_aleatoric_samples: int = 100,
    ):
        super().__init__()
        self.input_size = input_size
        self.n_aleatoric_samples = n_aleatoric_samples
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # --- Normalizing flow (aleatoric uncertainty) ---
        flow_kwargs = flow_kwargs or {}
        if normalizing_flow is not None:
            self.normalizing_flow = normalizing_flow
        else:
            self.normalizing_flow = ConditionalNormalizingFlow(
                input_size=input_size, **flow_kwargs
            )

        latent_dim = self.normalizing_flow.output_size  # usually 1

        # --- Probabilistic predictor (epistemic uncertainty + prediction) ---
        predictor_kwargs = predictor_kwargs or {}
        if predictor is not None:
            self.predictor = predictor
        else:
            self.predictor = MCDropoutMLP(
                input_size=input_size + latent_dim, **predictor_kwargs
            )

        self.to(self.device)
        self._flow_trained = False
        self._predictor_trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: "np.ndarray | None" = None,
        y_val: "np.ndarray | None" = None,
        flow_epochs: int = 100,
        predictor_epochs: int = 100,
        batch_size: int = 64,
        flow_lr: float = 1e-3,
        predictor_lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 10,
        verbose: bool = True,
    ):
        """
        Train HybridFlow in two sequential stages.

        Stage 1 — Normalizing Flow:
            Optimises NLL of p(y | x). Produces a latent variable z = f⁻¹(y | x).

        Stage 2 — Probabilistic Predictor:
            Trained on [x, z] → y with MSE loss (plus MC Dropout for epistemic UQ).

        Args:
            X: Training inputs, shape (N, input_size).
            y: Training targets, shape (N,) or (N, 1).
            X_val: Validation inputs (optional, enables early stopping).
            y_val: Validation targets (optional).
            flow_epochs: Maximum epochs for flow training.
            predictor_epochs: Maximum epochs for predictor training.
            batch_size: Mini-batch size for both stages.
            flow_lr: Learning rate for the normalizing flow.
            predictor_lr: Learning rate for the predictor.
            weight_decay: L2 regularisation coefficient.
            patience: Early-stopping patience (epochs without improvement).
            verbose: Print training progress.
        """
        X = self._to_tensor(X)
        y = self._to_tensor(y)
        if y.ndim == 1:
            y = y.unsqueeze(1)

        val_data = None
        if X_val is not None and y_val is not None:
            X_val_t = self._to_tensor(X_val)
            y_val_t = self._to_tensor(y_val)
            if y_val_t.ndim == 1:
                y_val_t = y_val_t.unsqueeze(1)
            val_data = (X_val_t, y_val_t)

        # ---- Stage 1: train the normalizing flow -------------------------
        if not self._flow_trained:
            if verbose:
                print(f"\n[Stage 1] Training normalizing flow ({flow_epochs} epochs max)…")
            self.normalizing_flow.fit(
                X, y,
                X_val=val_data[0] if val_data else None,
                y_val=val_data[1] if val_data else None,
                epochs=flow_epochs,
                batch_size=batch_size,
                lr=flow_lr,
                weight_decay=weight_decay,
                patience=patience,
                verbose=verbose,
            )
            self._flow_trained = True

        # ---- Stage 2: build augmented inputs and train predictor ----------
        if not self._predictor_trained:
            if verbose:
                print(f"\n[Stage 2] Training predictor ({predictor_epochs} epochs max)…")

            with torch.no_grad():
                z = self.normalizing_flow.get_latent(X)
            X_aug = torch.cat([X, z], dim=1)

            X_val_aug = None
            if val_data is not None:
                with torch.no_grad():
                    z_val = self.normalizing_flow.get_latent(val_data[0])
                X_val_aug = torch.cat([val_data[0], z_val], dim=1)

            self.predictor.fit(
                X_aug, y,
                X_val=X_val_aug,
                y_val=val_data[1] if val_data else None,
                epochs=predictor_epochs,
                batch_size=batch_size,
                lr=predictor_lr,
                weight_decay=weight_decay,
                patience=patience,
                verbose=verbose,
            )
            self._predictor_trained = True

        if verbose:
            print("\nHybridFlow training complete.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, X: torch.Tensor):
        """
        Forward pass returning prediction and decomposed uncertainties.

        Args:
            X: Input tensor, shape (N, input_size).

        Returns:
            prediction (np.ndarray): Shape (N,).
            uncertainties (dict): Keys 'aleatoric', 'epistemic', 'total',
                each an np.ndarray of shape (N,).
        """
        X = self._to_tensor(X)

        # Latent representation from the flow
        z = self.normalizing_flow.get_latent(X)
        X_aug = torch.cat([X, z], dim=1)

        # Prediction + epistemic uncertainty from the predictor
        prediction, epistemic = self.predictor.predict_with_uncertainty(X_aug)

        # Aleatoric uncertainty: variance of samples from p(y | x)
        aleatoric = self.normalizing_flow.aleatoric_uncertainty(
            X, n_samples=self.n_aleatoric_samples
        )

        prediction = prediction.cpu().numpy().squeeze()
        epistemic = epistemic.cpu().numpy().squeeze()
        aleatoric = aleatoric.squeeze()

        return prediction, {
            "aleatoric": aleatoric,
            "epistemic": epistemic,
            "total": aleatoric + epistemic,
        }

    def predict(self, X: np.ndarray):
        """Convenience wrapper — identical to forward() but accepts numpy."""
        self.eval()
        return self.forward(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        """
        Save model weights and hyperparameters to `path`.

        Args:
            path: File path (e.g. 'model.pt').
        """
        torch.save(
            {
                "flow_state": self.normalizing_flow.state_dict(),
                "predictor_state": self.predictor.state_dict(),
                "flow_trained": self._flow_trained,
                "predictor_trained": self._predictor_trained,
                "input_size": self.input_size,
                "n_aleatoric_samples": self.n_aleatoric_samples,
                "flow_config": self.normalizing_flow.config,
                "predictor_config": self.predictor.config,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "HybridFlow":
        """
        Load a saved HybridFlow model.

        Args:
            path: File path written by :meth:`save`.

        Returns:
            Loaded HybridFlow instance in eval mode.
        """
        ckpt = torch.load(path, map_location="cpu")
        flow = ConditionalNormalizingFlow(**ckpt["flow_config"])
        predictor = MCDropoutMLP(**ckpt["predictor_config"])
        model = cls(
            input_size=ckpt["input_size"],
            normalizing_flow=flow,
            predictor=predictor,
            n_aleatoric_samples=ckpt["n_aleatoric_samples"],
        )
        model.normalizing_flow.load_state_dict(ckpt["flow_state"])
        model.predictor.load_state_dict(ckpt["predictor_state"])
        model._flow_trained = ckpt["flow_trained"]
        model._predictor_trained = ckpt["predictor_trained"]
        model.eval()
        return model

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, x) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.float().to(self.device)
        return torch.tensor(np.array(x), dtype=torch.float32).to(self.device)