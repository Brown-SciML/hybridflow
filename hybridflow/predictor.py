"""
Probabilistic predictor: an MLP with MC Dropout for epistemic uncertainty.

The predictor is intentionally kept generic and swappable — any module that
exposes `fit()` and `predict_with_uncertainty()` can be used in its place
inside HybridFlow.

The default implementation is a single-hidden-layer MLP (matching the
Seitzer et al. 2022 UCI baseline) with MC Dropout applied at inference
time to approximate the posterior predictive distribution.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MCDropoutMLP(nn.Module):
    """
    MLP predictor with Monte Carlo Dropout for epistemic uncertainty.

    At inference time the model is kept in *training mode* so dropout
    remains active, and `n_mc_samples` stochastic forward passes are
    performed. The mean of those passes is the point prediction, and
    their standard deviation is the epistemic uncertainty estimate.

    Args:
        input_size (int): Number of input features (|x| + |z|).
        hidden_size (int): Number of units in the single hidden layer. Default: 50.
        output_size (int): Output dimensionality. Default: 1.
        dropout_rate (float): Dropout probability. Default: 0.1.
        n_mc_samples (int): Stochastic forward passes at inference time. Default: 30.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 50,
        output_size: int = 1,
        dropout_rate: float = 0.1,
        n_mc_samples: int = 30,
    ):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.config = dict(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            dropout_rate=dropout_rate,
            n_mc_samples=n_mc_samples,
        )
        self.n_mc_samples = n_mc_samples
        self.output_size = output_size

        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_size),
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
        Train the MLP with MSE loss and early stopping.

        Args:
            X: Augmented inputs [x, z], shape (N, input_size), on device.
            y: Targets, shape (N, output_size), on device.
            X_val / y_val: Optional validation tensors.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.
            lr: Adam learning rate.
            weight_decay: Adam weight decay.
            patience: Early-stopping patience.
            verbose: Print epoch losses.
        """
        optimizer = torch.optim.Adam(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        criterion = nn.MSELoss()
        loader = DataLoader(
            TensorDataset(X, y), batch_size=batch_size, shuffle=True
        )

        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_state = None

        for epoch in range(1, epochs + 1):
            self.train()
            train_losses = []
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self.net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            train_loss = np.mean(train_losses)

            if X_val is not None:
                self.eval()
                with torch.no_grad():
                    val_pred = self.net(X_val)
                    val_loss = criterion(val_pred, y_val).item()
                monitor = val_loss
            else:
                monitor = train_loss

            if verbose:
                msg = f"  [Predictor] epoch {epoch:>4}/{epochs}  train_mse={train_loss:.4f}"
                if X_val is not None:
                    msg += f"  val_mse={monitor:.4f}"
                print(msg)

            if monitor < best_val_loss:
                best_val_loss = monitor
                best_state = {
                    k: v.clone() for k, v in self.state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print(f"  [Predictor] Early stopping at epoch {epoch}.")
                    break

        if best_state is not None:
            self.load_state_dict(best_state)
        self.eval()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_with_uncertainty(
        self, X: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run MC Dropout inference.

        The network is temporarily switched to *train mode* so dropout
        remains active during forward passes.

        Args:
            X: Augmented inputs, shape (N, input_size).

        Returns:
            mean: Mean prediction, shape (N, output_size).
            std:  Standard deviation (epistemic uncertainty), same shape.
        """
        self.train()  # keep dropout active
        with torch.no_grad():
            preds = torch.stack(
                [self.net(X) for _ in range(self.n_mc_samples)], dim=0
            )  # (n_mc_samples, N, output_size)
        self.eval()
        return preds.mean(dim=0), preds.std(dim=0)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)