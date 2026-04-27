"""
UCI Regression Benchmark
==================================================
Runs HybridFlow on one train/test split of a UCI regression dataset.

Features:
  - single random 80/20 split
  - input features and targets normalised to zero mean / unit variance
    (statistics computed on the training split only)
  - evaluation performed in original target units
  - verbose epoch-by-epoch training output
  - configurable random seed for the split

Usage::

    python examples/uci_benchmarks.py --dataset wine_red
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

# Make sure the package is importable when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridflow import HybridFlow
from hybridflow.metrics import evaluate_all


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Download and return (X, y) for a UCI dataset.

    Uses scikit-learn's fetch_openml for datasets that are available there.
    All targets are returned as 1-D arrays.

    Args:
        name: Dataset name.

    Returns:
        X: Feature matrix, shape (N, d).
        y: Target vector, shape (N,).
    """
    name = name.lower()

    try:
        from sklearn.datasets import fetch_openml
    except ImportError:
        raise ImportError("scikit-learn is required: pip install scikit-learn")

    openml_ids = {
        "boston":            "boston",
        "concrete":          "Concrete_Compressive_Strength",
        "energy":            "Energy_efficiency",
        "kin8nm":            "kin8nm",
        "naval":             "naval-propulsion-plant",
        "power":             "CCPP",
        "protein":           "Physicochemical_Properties_of_Protein_Tertiary_Structure",
        "superconductivity": "superconduct",
        "wine_red":          "wine-quality-red",
        "wine_white":        "wine-quality-white",
        "yacht":             "yacht_hydrodynamics",
        "carbon":            "carbon-nanotubes",
    }

    if name not in openml_ids:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {list(openml_ids)}"
        )

    print(f"Fetching {name!r} from OpenML...", flush=True)
    data = fetch_openml(openml_ids[name], as_frame=True, parser="auto")

    X = data.data.select_dtypes(include="number").values.astype(np.float64)
    y = data.target

    if hasattr(y, "values"):
        y = y.values
    if y.ndim > 1:
        y = y[:, 0]
    y = y.astype(np.float64)

    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    return X[mask], y[mask]


# ---------------------------------------------------------------------------
# Single-split runner
# ---------------------------------------------------------------------------

def run_single_split(
    dataset_name: str,
    split_seed: int = 0,
    flow_epochs: int = 100,
    predictor_epochs: int = 100,
    batch_size: int = 64,
    patience: int = 20,
    verbose_training: bool = True,
    flow_kwargs: dict | None = None,
    predictor_kwargs: dict | None = None,
) -> dict:
    """
    Run HybridFlow on one random 80/20 split of a UCI dataset.

    Args:
        dataset_name: UCI dataset identifier.
        split_seed: Random seed used for the train/test split.
        flow_epochs: Max epochs for the normalizing flow.
        predictor_epochs: Max epochs for the predictor.
        batch_size: Mini-batch size.
        patience: Early stopping patience.
        verbose_training: Show per-epoch training output.
        flow_kwargs: Extra kwargs for the flow.
        predictor_kwargs: Extra kwargs for the predictor.

    Returns:
        Dictionary of evaluation metrics for the single split.
    """
    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name.upper()}")
    print(f"Split seed: {split_seed}")
    print(f"{'=' * 60}")

    X, y = load_dataset(dataset_name)
    n = len(X)
    print(f"N={n}, d={X.shape[1]}, targets={y.shape}")

    rng = np.random.RandomState(split_seed)

    # ----- split -----
    idx = rng.permutation(n)
    train_end = int(0.8 * n)
    train_idx, test_idx = idx[:train_end], idx[train_end:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 10% of training set -> validation for early stopping
    val_end = int(0.9 * len(train_idx))
    X_val, y_val = X_train[val_end:], y_train[val_end:]
    X_train, y_train = X_train[:val_end], y_train[:val_end]

    print(
        f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
    )

    # ----- normalise (fit on training split only) -----
    sx = StandardScaler().fit(X_train)
    sy = StandardScaler().fit(y_train.reshape(-1, 1))

    X_train_s = sx.transform(X_train)
    X_val_s   = sx.transform(X_val)
    X_test_s  = sx.transform(X_test)
    y_train_s = sy.transform(y_train.reshape(-1, 1)).ravel()
    y_val_s   = sy.transform(y_val.reshape(-1, 1)).ravel()

    def denorm_mean(values: np.ndarray) -> np.ndarray:
        return sy.inverse_transform(values.reshape(-1, 1)).ravel()

    def denorm_std(std: np.ndarray) -> np.ndarray:
        return std * sy.scale_[0]

    # ----- build & train HybridFlow -----
    model = HybridFlow(
        input_size=X_train_s.shape[1],
        flow_kwargs=flow_kwargs,
        predictor_kwargs=predictor_kwargs,
    )

    print("\nStarting training...\n")
    model.fit(
        X_train_s, y_train_s,
        X_val=X_val_s, y_val=y_val_s,
        flow_epochs=flow_epochs,
        predictor_epochs=predictor_epochs,
        batch_size=batch_size,
        patience=patience,
        verbose=verbose_training,
    )

    # ----- predict in normalized space -----
    pred_s, unc_s = model.predict(X_test_s)

    # ----- denormalize -----
    pred = denorm_mean(pred_s)
    total_std = denorm_std(unc_s["total"])
    aleatoric_std = denorm_std(unc_s["aleatoric"])
    epistemic_std = denorm_std(unc_s["epistemic"])

    # ----- evaluate in original target space -----
    results = evaluate_all(
        y_test,
        pred,
        total_std,
        aleatoric_std=aleatoric_std,
        epistemic_std=epistemic_std,
    )

    print("\nTest metrics:")
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv:.4f}")
        else:
            print(f"  {k}: {v:.4f}")

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

ALL_DATASETS = [
    "boston", "concrete", "energy", "kin8nm", "naval", "power",
    "protein", "superconductivity", "wine_red", "wine_white", "yacht", "carbon",
]


def main():
    parser = argparse.ArgumentParser(
        description="Run HybridFlow on a single UCI regression split."
    )
    parser.add_argument(
        "--dataset",
        default="boston",
        help=f"Dataset name. Choices: {ALL_DATASETS}",
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=0,
        help="Random seed used for the train/test split.",
    )
    parser.add_argument("--flow_epochs", type=int, default=100)
    parser.add_argument("--predictor_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-epoch training progress.",
    )
    args = parser.parse_args()

    dataset = args.dataset.lower()
    if dataset not in ALL_DATASETS:
        raise ValueError(
            f"Unknown dataset '{args.dataset}'. Choices: {ALL_DATASETS}"
        )

    run_single_split(
        dataset_name=dataset,
        split_seed=args.split_seed,
        flow_epochs=args.flow_epochs,
        predictor_epochs=args.predictor_epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        verbose_training=args.verbose or True,
    )


if __name__ == "__main__":
    main()