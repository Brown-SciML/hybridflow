"""
Custom predictor example
========================
HybridFlow is agnostic to the predictor architecture.  This example shows how
to substitute the default MCDropoutMLP with a Deep Ensemble, mirroring the
ISEFlow implementation from the paper.

Run::

    python examples/custom_predictor.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridflow import HybridFlow


# ---------------------------------------------------------------------------
# A minimal deep ensemble predictor
# ---------------------------------------------------------------------------

class _SingleMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepEnsemblePredictor(nn.Module):
    """
    A simple deep ensemble predictor compatible with HybridFlow.

    Exposes the same interface as MCDropoutMLP:
      - fit(X, y, …)
      - predict_with_uncertainty(X) → (mean, std)
      - config dict for save/load

    Args:
        input_size (int): |x| + |z| dimensionality.
        hidden_size (int): Hidden units per ensemble member.
        n_members (int): Number of ensemble members. Default: 5.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 50,
        n_members: int = 5,
        **_,  # absorb extra kwargs gracefully
    ):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.config = dict(
            input_size=input_size, hidden_size=hidden_size, n_members=n_members
        )

        self.members = nn.ModuleList(
            [_SingleMLP(input_size, hidden_size) for _ in range(n_members)]
        )
        self.to(self.device)

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.float().to(self.device)
        return torch.tensor(np.array(x), dtype=torch.float32).to(self.device)

    def fit(
        self,
        X, y,
        X_val=None, y_val=None,
        epochs=100, batch_size=64,
        lr=1e-3, weight_decay=1e-5,
        patience=10, verbose=True, **_,
    ):
        X, y = self._to_tensor(X), self._to_tensor(y)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        criterion = nn.MSELoss()

        for i, member in enumerate(self.members):
            if verbose:
                print(f"  [Ensemble] training member {i+1}/{len(self.members)}")
            opt = torch.optim.Adam(member.parameters(), lr=lr, weight_decay=weight_decay)
            best_loss, no_improve, best_state = float("inf"), 0, None

            for epoch in range(1, epochs + 1):
                member.train()
                for xb, yb in loader:
                    opt.zero_grad()
                    criterion(member(xb), yb).backward()
                    opt.step()

                if X_val is not None:
                    member.eval()
                    with torch.no_grad():
                        val_loss = criterion(member(self._to_tensor(X_val)),
                                             self._to_tensor(y_val)).item()
                    monitor = val_loss
                else:
                    monitor = float("nan")  # no early stop without validation

                if monitor < best_loss:
                    best_loss, no_improve = monitor, 0
                    best_state = {k: v.clone() for k, v in member.state_dict().items()}
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            if best_state is not None:
                member.load_state_dict(best_state)
            member.eval()

    @torch.no_grad()
    def predict_with_uncertainty(self, X):
        X = self._to_tensor(X)
        preds = torch.stack([m(X) for m in self.members], dim=0)  # (M, N, 1)
        return preds.mean(0), preds.std(0)

    def forward(self, X):
        mean, _ = self.predict_with_uncertainty(X)
        return mean


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main():
    rng = np.random.RandomState(0)
    X = rng.randn(300, 4).astype(np.float32)
    y = (X[:, 0] * 2 + rng.randn(300) * (0.5 + X[:, 1] ** 2)).astype(np.float32)

    split = 240
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    ensemble = DeepEnsemblePredictor(
        input_size=4 + 1,  # input_size + flow output_size (1)
        hidden_size=32,
        n_members=3,
    )

    model = HybridFlow(
        input_size=4,
        predictor=ensemble,
        flow_kwargs=dict(num_transforms=3, hidden_features=16),
    )

    model.fit(
        X_train, y_train,
        flow_epochs=30,
        predictor_epochs=30,
        batch_size=32,
        verbose=True,
    )

    pred, unc = model.predict(X_test)
    print(f"\nPrediction range: [{pred.min():.2f}, {pred.max():.2f}]")
    print(f"Aleatoric std   : {unc['aleatoric'].mean():.4f}")
    print(f"Epistemic std   : {unc['epistemic'].mean():.4f}")
    print(f"Total std       : {unc['total'].mean():.4f}")
    print("\nCustom predictor example: OK")


if __name__ == "__main__":
    main()