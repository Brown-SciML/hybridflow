"""
Quick-start example
===================
Demonstrates HybridFlow on a small synthetic regression task.
No external data required — useful for verifying the installation.

Run::

    python examples/quickstart.py
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridflow import HybridFlow
from hybridflow.metrics import evaluate_all


def make_heteroscedastic_data(n: int = 500, seed: int = 0) -> tuple:
    """
    Synthetic 1-D regression with input-dependent (heteroscedastic) noise.

    y = sin(x) + ε,  ε ~ N(0, 0.1 + 0.4 * |x|)
    """
    rng = np.random.RandomState(seed)
    x = rng.uniform(-3, 3, size=(n, 1)).astype(np.float32)
    noise_std = 0.1 + 0.4 * np.abs(x)
    y = (np.sin(x) + rng.randn(n, 1) * noise_std).ravel().astype(np.float32)
    return x, y


def main():
    print("HybridFlow — Quick-start Example")
    print("=" * 40)

    # ---- Data ----
    X, y = make_heteroscedastic_data(n=800)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    val_split = int(0.9 * split)
    X_val, y_val = X_train[val_split:], y_train[val_split:]
    X_train, y_train = X_train[:val_split], y_train[:val_split]

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # ---- Build model ----
    model = HybridFlow(
        input_size=1,
        flow_kwargs=dict(num_transforms=3, hidden_features=16),
        predictor_kwargs=dict(hidden_size=32, dropout_rate=0.1, n_mc_samples=30),
        n_aleatoric_samples=100,
    )

    # ---- Train ----
    model.fit(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        flow_epochs=50,
        predictor_epochs=50,
        batch_size=64,
        patience=10,
        verbose=True,
    )

    # ---- Predict ----
    prediction, uncertainties = model.predict(X_test)
    print("\nUncertainty shapes:", {k: v.shape for k, v in uncertainties.items()})

    # ---- Evaluate ----
    results = evaluate_all(
        y_test,
        prediction,
        uncertainties["total"],
        aleatoric_std=uncertainties["aleatoric"],
        epistemic_std=uncertainties["epistemic"],
    )

    print("\nTest metrics:")
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv:.4f}")
        else:
            print(f"  {k}: {v:.4f}")

    # ---- Save / load round-trip ----
    model.save("/tmp/hybridflow_quickstart.pt")
    model2 = HybridFlow.load("/tmp/hybridflow_quickstart.pt")
    pred2, _ = model2.predict(X_test)

    mse1 = np.mean((y_test - prediction) ** 2)
    mse2 = np.mean((y_test - pred2) ** 2)

    rel_diff = abs(mse1 - mse2) / max(abs(mse1), 1e-12)
    assert rel_diff < 0.05, (
        f"Save/load mismatch: MSE changed too much "
        f"(before={mse1:.6f}, after={mse2:.6f}, rel_diff={rel_diff:.2%})"
    )

    print(f"\nSave/load round-trip: OK "
          f"(MSE before={mse1:.6f}, after={mse2:.6f}, rel_diff={rel_diff:.2%})")


if __name__ == "__main__":
    main()