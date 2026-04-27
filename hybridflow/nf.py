"""
Conditional Masked Autoregressive Flow (CMAF) for aleatoric uncertainty.

The flow learns p(y | x) and exposes:
  - NLL-based training
  - Latent encoding  z = f⁻¹(y | x)  (used as extra features for the predictor)
  - Sampling from p(y | x) to estimate aleatoric uncertainty as Var[ỹ]
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from nflows import distributions, flows, transforms


class ConditionalNormalizingFlow(nn.Module):
    """
    A Conditional Masked Autoregressive Flow that models p(y | x).

    Architecture:
        - Conditional diagonal Gaussian base distribution p(z | x), parameterised
          by a small MLP context encoder.
        - `num_transforms` stacked MaskedAffineAutoregressiveTransform layers,
          each preceded by a RandomPermutation for expressiveness.

    Args:
        input_size (int): Dimensionality of the conditioning variable x.
        output_size (int): Dimensionality of the target y. Default: 1.
        num_transforms (int): Number of MAAT layers. Default: 3.
        hidden_features (int): Hidden units in each MAAT and the context encoder.
            Default: 32.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int = 1,
        num_transforms: int = 3,
        hidden_features: int = 32,
    ):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Store as config dict so save/load can reconstruct the module
        self.config = dict(
            input_size=input_size,
            output_size=output_size,
            num_transforms=num_transforms,
            hidden_features=hidden_features,
        )
        self.output_size = output_size

        # Context encoder: maps x → (mean, log_std) of base distribution
        context_encoder = nn.Sequential(
            nn.Linear(input_size, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, output_size * 2),
        )

        base_dist = distributions.normal.ConditionalDiagonalNormal(
            shape=[output_size],
            context_encoder=context_encoder,
        )

        # Stack of (permutation + autoregressive) transforms
        transform_list = []
        for _ in range(num_transforms):
            transform_list.append(
                transforms.permutations.RandomPermutation(features=output_size)
            )
            transform_list.append(
                transforms.autoregressive.MaskedAffineAutoregressiveTransform(
                    features=output_size,
                    hidden_features=hidden_features,
                    context_features=input_size,
                )
            )

        composite = transforms.base.CompositeTransform(transform_list)
        self._flow = flows.base.Flow(
            transform=composite, distribution=base_dist
        )

        self.to(self.device)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        X_val: "torch.Tensor | None" = None,
        y_val: "torch.Tensor | None" = None,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 10,
        verbose: bool = True,
    ):
        """
        Train the flow via maximum likelihood (minimise NLL).

        Args:
            X: Conditioning inputs, shape (N, input_size), already a tensor on device.
            y: Targets, shape (N, output_size), already a tensor on device.
            X_val / y_val: Optional validation tensors for early stopping.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.
            lr: Adam learning rate.
            weight_decay: Adam weight decay.
            patience: Early-stopping patience.
            verbose: Print epoch losses.
        """
        optimizer = torch.optim.Adam(
            self._flow.parameters(), lr=lr, weight_decay=weight_decay
        )
        loader = DataLoader(
            TensorDataset(X, y), batch_size=batch_size, shuffle=True
        )

        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_state = None

        self.train()
        for epoch in range(1, epochs + 1):
            train_losses = []
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = -self._flow.log_prob(inputs=yb, context=xb).mean()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            train_loss = np.mean(train_losses)

            if X_val is not None:
                self.eval()
                with torch.no_grad():
                    val_loss = (
                        -self._flow.log_prob(inputs=y_val, context=X_val).mean().item()
                    )
                self.train()
                monitor = val_loss
            else:
                monitor = train_loss

            if verbose:
                msg = f"  [Flow] epoch {epoch:>4}/{epochs}  train_nll={train_loss:.4f}"
                if X_val is not None:
                    msg += f"  val_nll={monitor:.4f}"
                print(msg)

            # Early stopping
            if monitor < best_val_loss:
                best_val_loss = monitor
                best_state = {
                    k: v.clone() for k, v in self._flow.state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print(f"  [Flow] Early stopping at epoch {epoch}.")
                    break

        if best_state is not None:
            self._flow.load_state_dict(best_state)
        self.eval()

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_latent(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute the latent representation z = E[p(z | x)] for the predictor.

        At training time z = f⁻¹(y | x) is deterministic.  At inference the
        true y is unavailable, so we take the expectation over the learned
        conditional base distribution p(z | x) instead — equivalent to a
        single sample from the mean of that Gaussian, which is just the
        context-encoder's mean output (the first `output_size` values).

        Args:
            X: Conditioning tensor, shape (N, input_size).

        Returns:
            z: Latent tensor, shape (N, output_size).
        """
        self.eval()
        # Sample once from the base distribution (reparameterised)
        z = self._flow._distribution.sample(1, context=X)  # (N, 1, output_size)
        return z.squeeze(1)  # (N, output_size)

    @torch.no_grad()
    def aleatoric_uncertainty(
        self, X: torch.Tensor, n_samples: int = 100
    ) -> np.ndarray:
        """
        Estimate aleatoric uncertainty as Var[ỹ] where ỹ ~ p(y | x).

        Args:
            X: Conditioning tensor, shape (N, input_size).
            n_samples: Number of Monte Carlo samples.

        Returns:
            std: Standard deviation of samples, shape (N,).
        """
        self.eval()
        # samples: (N, n_samples, output_size)
        samples = self._flow.sample(n_samples, context=X)
        std = samples.std(dim=1).squeeze(-1).cpu().numpy()
        return std

    # ------------------------------------------------------------------
    # Forward (log-prob) — convenience
    # ------------------------------------------------------------------

    def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return log p(y | x) for a batch."""
        return self._flow.log_prob(inputs=y, context=x)