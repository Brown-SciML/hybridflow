"""
HybridFlow
==========
Unified aleatoric and epistemic uncertainty quantification.

Combines a Conditional Masked Autoregressive Flow (aleatoric)
with a probabilistic predictor (epistemic + prediction).

Quick start::

    from hybridflow import HybridFlow
    model = HybridFlow(input_size=13)
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    prediction, uncertainties = model.predict(X_test)
    # uncertainties keys: 'aleatoric', 'epistemic', 'total'

Reference:
    Van Katwyk & Bergen (2025). HybridFlow: Quantification of Aleatoric and
    Epistemic Uncertainty with a Single Hybrid Model. TMLR.
"""

from .hybridflow import HybridFlow
from .nf import ConditionalNormalizingFlow
from .predictor import MCDropoutMLP
from . import metrics

__all__ = ["HybridFlow", "ConditionalNormalizingFlow", "MCDropoutMLP", "metrics"]
__version__ = "0.1.0"