# HybridFlow

**Unified aleatoric and epistemic uncertainty quantification in a single hybrid model.**

[![TMLR](https://img.shields.io/badge/TMLR-09/2025-blue)](https://openreview.net/forum?id=xRiEdSyVjY)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository provides a minimal, framework-agnostic implementation of **HybridFlow**, as introduced in:

> *Van Katwyk & Bergen (2025). HybridFlow: Quantification of Aleatoric and Epistemic Uncertainty with a Single Hybrid Model. Transactions on Machine Learning Research.*

---

## Overview

HybridFlow combines:

1. **A Conditional Masked Autoregressive Flow (CMAF)** — learns the conditional distribution *p(y | x)*, which is used to
   - estimate **aleatoric uncertainty** as Var[ỹ], ỹ ~ p(y | x)
   - produce a latent representation *z* = f⁻¹(y | x) that encodes distributional structure

2. **A probabilistic predictor** — takes [x, z] as input and outputs
   - the **point prediction** μ(x, z)
   - the **epistemic uncertainty** σ²_ep(x, z) (via MC Dropout by default, or any other Bayesian approximation)

```
                ┌──────────────────────────────────┐
                │  Conditional Normalizing Flow    │
   x ──────────►│    learns p(y | x)  →  z         ├──► aleatoric uncertainty
                └──────────────────┬───────────────┘    Var[ỹ], ỹ ~ p(y|x)
                                   │ z
   x ──────┐                       │
           ▼                       ▼
       [x ‖ z] ──────► Probabilistic Predictor ──► prediction μ(x,z)
                                                ──► epistemic uncertainty σ²_ep
```

---

## Installation

```bash
git clone https://github.com/pvankatwyk/hybridflow.git
cd hybridflow
pip install -e ".[examples]"
```

**Core dependencies:** `torch>=2.0`, `nflows>=0.14`, `numpy`, `scipy`  
**Examples:** additionally require `scikit-learn`

---

## Quick Start

```python
from hybridflow import HybridFlow

# --- Fit ---
model = HybridFlow(input_size=13)  # e.g. Boston Housing
model.fit(
    X_train, y_train,
    X_val=X_val, y_val=y_val,
    flow_epochs=100,
    predictor_epochs=100,
)

# --- Predict ---
prediction, uncertainties = model.predict(X_test)
# uncertainties: {'aleatoric': ..., 'epistemic': ..., 'total': ...}

# --- Evaluate ---
from hybridflow.metrics import evaluate_all
results = evaluate_all(y_test, prediction, uncertainties["total"],
                       aleatoric_std=uncertainties["aleatoric"],
                       epistemic_std=uncertainties["epistemic"])
# results: {'rmse', 'nll', 'ece', 'picp', 'mpiw', 'winkler', 'crps'}

# --- Save / Load ---
model.save("model.pt")
model = HybridFlow.load("model.pt")
```

Run the quick-start script (synthetic data, no downloads needed):

```bash
python examples/quickstart.py
```

---

## UCI Regression Benchmarks

Trains and tests hybridflow against UCI benchmarks:

```bash
# Single dataset, 20 splits
python examples/uci_benchmark.py --dataset carbon

# All 12 datasets, 5 splits (faster)
python examples/uci_benchmark.py --dataset all --n_splits 5

# With verbose training output
python examples/uci_benchmark.py --dataset concrete --n_splits 5 --verbose
```

Available datasets: `boston`, `concrete`, `energy`, `kin8nm`, `naval`,
`power`, `protein`, `superconductivity`, `wine_red`, `wine_white`, `yacht`, `carbon`

---

## Custom Predictors

HybridFlow is **predictor-agnostic**. Any module that exposes `fit()` and
`predict_with_uncertainty() → (mean, std)` can be used:

```python
from hybridflow import HybridFlow
from my_module import MyBayesianPredictor

predictor = MyBayesianPredictor(input_size=13 + 1)  # input_size + latent_dim

model = HybridFlow(
    input_size=13,
    predictor=predictor,
    flow_kwargs=dict(num_transforms=5, hidden_features=32),
)
```

See `examples/custom_predictor.py` for a complete deep ensemble example.

---

## Repository Layout

```
hybridflow/
├── hybridflow/
│   ├── __init__.py          # Public API
│   ├── hybrid.py            # HybridFlow — the top-level model class
│   ├── normalizing_flow.py  # ConditionalNormalizingFlow (CMAF)
│   ├── predictor.py         # MCDropoutMLP (default probabilistic predictor)
│   └── metrics.py           # UQ evaluation metrics (RMSE, NLL, ECE, PICP, …)
├── examples/
│   ├── quickstart.py        # Synthetic data demo — no downloads required
│   ├── uci_benchmark.py     # Full UCI regression benchmark
│   └── custom_predictor.py  # Swapping in a deep ensemble predictor
├── tests/
│   └── test_hybridflow.py   # Unit tests
├── setup.py
└── README.md
```

---

## Training Protocol

HybridFlow uses a **two-stage** training procedure:

| Stage | Module | Objective | Notes |
|-------|--------|-----------|-------|
| 1 | Normalizing Flow | NLL of p(y \| x) | Fit independently |
| 2 | Predictor | MSE on [x, z] → y | z is frozen from Stage 1 |

Early stopping (monitored on a validation split) is enabled by default for both stages.

---

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_transforms` | 5 | CMAF flow depth |
| `hidden_features` | 32 | Hidden units in flow & context encoder |
| `hidden_size` | 50 | Hidden units in predictor MLP |
| `dropout_rate` | 0.1 | MC Dropout rate |
| `n_mc_samples` | 30 | Stochastic forward passes for epistemic UQ |
| `n_aleatoric_samples` | 100 | Samples from p(y\|x) for aleatoric UQ |

The paper reports 4–6 flow layers as the practical sweet spot — see Appendix C for the ablation.

---

## Citation

```bibtex
@article{vankatwyk2025hybridflow,
  title   = {{HybridFlow}: Quantification of Aleatoric and Epistemic Uncertainty
             with a Single Hybrid Model},
  author  = {Van Katwyk, Peter and Bergen, Karianne J.},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  url     = {https://openreview.net/forum?id=xRiEdSyVjY}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Note

This implementation is intended to demonstrate the HybridFlow architecture in isolation. It is not an exact reproduction of the paper's experiments — the original was built within the Ganj et al. predictor framework, which added considerable complexity from a code perspective. This repository provides a simpler, standalone view of the core architecture.

*Code formatting and this README were generated with [Claude](https://claude.ai).*