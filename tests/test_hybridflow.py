"""
Unit tests for HybridFlow.

Run with::

    pytest tests/
"""

import numpy as np
import pytest
import torch

from hybridflow import HybridFlow, ConditionalNormalizingFlow, MCDropoutMLP
from hybridflow.metrics import (
    rmse, nll_gaussian, ece, picp, mpiw, winkler_score, crps, evaluate_all
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_data():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4).astype(np.float32)
    y = (X[:, 0] + rng.randn(200) * 0.3).astype(np.float32)
    return X, y


@pytest.fixture
def tiny_model():
    """A minimal HybridFlow for fast unit tests."""
    return HybridFlow(
        input_size=4,
        flow_kwargs=dict(num_transforms=2, hidden_features=8),
        predictor_kwargs=dict(hidden_size=16, n_mc_samples=5),
        n_aleatoric_samples=10,
    )


# ---------------------------------------------------------------------------
# ConditionalNormalizingFlow
# ---------------------------------------------------------------------------

class TestNormalizingFlow:
    def test_init(self):
        nf = ConditionalNormalizingFlow(input_size=4)
        assert nf.output_size == 1

    def test_get_latent_shape(self, synthetic_data):
        X, _ = synthetic_data
        nf = ConditionalNormalizingFlow(input_size=4, num_transforms=2, hidden_features=8)
        X_t = torch.tensor(X).to(nf.device)
        z = nf.get_latent(X_t)
        assert z.shape == (200, 1)

    def test_aleatoric_shape(self, synthetic_data):
        X, _ = synthetic_data
        nf = ConditionalNormalizingFlow(input_size=4, num_transforms=2, hidden_features=8)
        X_t = torch.tensor(X).to(nf.device)
        std = nf.aleatoric_uncertainty(X_t, n_samples=10)
        assert std.shape == (200,)
        assert (std >= 0).all()

    def test_fit_reduces_loss(self, synthetic_data):
        X, y = synthetic_data
        nf = ConditionalNormalizingFlow(input_size=4, num_transforms=2, hidden_features=8)
        X_t = torch.tensor(X).to(nf.device)
        y_t = torch.tensor(y).unsqueeze(1).to(nf.device)

        # Measure NLL before training
        with torch.no_grad():
            nll_before = -nf._flow.log_prob(y_t, context=X_t).mean().item()

        nf.fit(X_t, y_t, epochs=10, batch_size=64, verbose=False)

        with torch.no_grad():
            nll_after = -nf._flow.log_prob(y_t, context=X_t).mean().item()

        assert nll_after < nll_before, "NLL should decrease after training"


# ---------------------------------------------------------------------------
# MCDropoutMLP
# ---------------------------------------------------------------------------

class TestMCDropoutMLP:
    def test_predict_with_uncertainty_shape(self, synthetic_data):
        X, y = synthetic_data
        mlp = MCDropoutMLP(input_size=5, hidden_size=16, n_mc_samples=5)
        X_t = torch.tensor(np.hstack([X, np.ones((200, 1), dtype=np.float32)])).to(mlp.device)
        mean, std = mlp.predict_with_uncertainty(X_t)
        assert mean.shape == (200, 1)
        assert std.shape == (200, 1)
        assert (std >= 0).all()

    def test_config_stored(self):
        mlp = MCDropoutMLP(input_size=10, hidden_size=32)
        assert mlp.config["input_size"] == 10
        assert mlp.config["hidden_size"] == 32


# ---------------------------------------------------------------------------
# HybridFlow (end-to-end)
# ---------------------------------------------------------------------------

class TestHybridFlow:
    def test_fit_and_predict(self, synthetic_data, tiny_model):
        X, y = synthetic_data
        split = 160
        X_train, X_test = X[:split], X[split:]
        y_train, _ = y[:split], y[split:]

        tiny_model.fit(
            X_train, y_train,
            flow_epochs=5, predictor_epochs=5,
            batch_size=64, verbose=False,
        )
        pred, unc = tiny_model.predict(X_test)

        assert pred.shape == (40,)
        assert unc["aleatoric"].shape == (40,)
        assert unc["epistemic"].shape == (40,)
        assert unc["total"].shape == (40,)
        # Total should equal aleatoric + epistemic
        np.testing.assert_allclose(
            unc["total"], unc["aleatoric"] + unc["epistemic"], rtol=1e-5
        )

    def test_uncertainties_nonnegative(self, synthetic_data, tiny_model):
        X, y = synthetic_data
        tiny_model.fit(X[:160], y[:160], flow_epochs=3, predictor_epochs=3,
                       verbose=False)
        _, unc = tiny_model.predict(X[160:])
        assert (unc["aleatoric"] >= 0).all()
        assert (unc["epistemic"] >= 0).all()

    def test_save_load_roundtrip(self, synthetic_data, tiny_model, tmp_path):
        X, y = synthetic_data
        tiny_model.fit(X[:160], y[:160], flow_epochs=3, predictor_epochs=3,
                       verbose=False)
        torch.manual_seed(0)
        pred_before, _ = tiny_model.predict(X[160:])

        path = str(tmp_path / "model.pt")
        tiny_model.save(path)
        loaded = HybridFlow.load(path)
        torch.manual_seed(0)
        pred_after, _ = loaded.predict(X[160:])

        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)

    def test_val_split_early_stopping(self, synthetic_data, tiny_model):
        X, y = synthetic_data
        # Should not raise even when validation data provided
        tiny_model.fit(
            X[:120], y[:120],
            X_val=X[120:160], y_val=y[120:160],
            flow_epochs=5, predictor_epochs=5,
            patience=2, verbose=False,
        )
        pred, _ = tiny_model.predict(X[160:])
        assert pred.shape == (40,)

    def test_custom_predictor(self, synthetic_data):
        """HybridFlow accepts any predictor exposing the right interface."""
        X, y = synthetic_data

        class DummyPredictor(torch.nn.Module):
            config = {"input_size": 5}
            output_size = 1

            def fit(self, X, y, **kwargs):
                pass  # no-op

            def predict_with_uncertainty(self, X):
                n = X.shape[0]
                return (
                    torch.zeros(n, 1, device=X.device),
                    torch.ones(n, 1, device=X.device) * 0.1,
                )

            def forward(self, X):
                return torch.zeros(X.shape[0], 1)

        predictor = DummyPredictor()
        model = HybridFlow(
            input_size=4,
            predictor=predictor,
            flow_kwargs=dict(num_transforms=2, hidden_features=8),
        )
        model.fit(X[:160], y[:160], flow_epochs=3, predictor_epochs=3, verbose=False)
        pred, unc = model.predict(X[160:])
        # Predictor always predicts 0; epistemic should be ~0.1
        np.testing.assert_allclose(pred, 0.0, atol=1e-4)
        np.testing.assert_allclose(unc["epistemic"], 0.1, atol=1e-4)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    @pytest.fixture
    def arrays(self):
        rng = np.random.RandomState(1)
        y = rng.randn(100).astype(np.float64)
        mean = y + rng.randn(100) * 0.1
        std = np.abs(rng.randn(100)) * 0.5 + 0.1
        return y, mean, std

    def test_rmse_perfect(self):
        y = np.ones(10)
        assert rmse(y, y) == pytest.approx(0.0)

    def test_picp_wide_intervals(self, arrays):
        y, mean, _ = arrays
        # Very wide intervals should cover everything
        std_wide = np.ones_like(y) * 100
        assert picp(y, mean, std_wide) == pytest.approx(1.0)

    def test_picp_zero_intervals(self, arrays):
        y, mean, _ = arrays
        # Zero-width intervals should (almost) never cover
        std_zero = np.ones_like(y) * 1e-10
        assert picp(y, mean, std_zero) < 0.1

    def test_mpiw_scales_with_std(self, arrays):
        _, mean, std = arrays
        w1 = mpiw(mean, std)
        w2 = mpiw(mean, std * 2)
        assert w2 == pytest.approx(w1 * 2, rel=1e-3)

    def test_evaluate_all_keys(self, arrays):
        y, mean, std = arrays
        results = evaluate_all(y, mean, std, aleatoric_std=std / 2, epistemic_std=std / 2)
        assert set(results.keys()) >= {"rmse", "nll", "ece", "picp", "mpiw", "winkler", "crps"}
        assert "aleatoric" in results
        assert "epistemic" in results

    def test_crps_perfect(self):
        # For a deterministic prediction matching truth, CRPS → 0
        y = np.zeros(100)
        mean = np.zeros(100)
        std = np.ones(100) * 1e-6
        assert crps(y, mean, std) == pytest.approx(0.0, abs=1e-4)