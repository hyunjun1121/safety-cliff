"""Verification tests for the Path-Integrated Gradients engine.

These tests verify:
1. β coefficient is computed as a scalar
2. Attribution tensors have expected shapes
3. Gauss-Legendre quadrature points are correctly transformed
4. Activation caching and interpolation work correctly
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from dataclasses import dataclass

# Import the modules under test
from src.engine import (
    PathIntegrator,
    ActivationCache,
    AttributionResult,
    compute_attribution_statistics,
)


@dataclass
class MockModelConfig:
    """Mock TransformerLens model config."""
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 8
    d_head: int = 32
    dtype: torch.dtype = torch.float32


class MockHookedTransformer:
    """Mock HookedTransformer for testing without GPU/model weights."""

    def __init__(self, n_layers: int = 4, d_model: int = 256):
        self.cfg = MockModelConfig(n_layers=n_layers, d_model=d_model)

    def run_with_cache(self, tokens, names_filter=None, return_type="logits"):
        """Simulates forward pass returning logits and activation cache."""
        batch_size, seq_len = tokens.shape
        device = tokens.device

        # Generate mock logits
        logits = torch.randn(batch_size, seq_len, 50000, device=device)

        # Generate mock cache
        cache = {}
        for layer in range(self.cfg.n_layers):
            for hook_type in ["resid_pre", "resid_post", "mlp_out", "attn_out"]:
                name = f"blocks.{layer}.hook_{hook_type}"
                if names_filter is None or names_filter(name):
                    cache[name] = torch.randn(
                        batch_size, seq_len, self.cfg.d_model, device=device
                    )

        return logits, cache

    def run_with_hooks(self, tokens, fwd_hooks=None):
        """Simulates forward pass with hooks."""
        batch_size, seq_len = tokens.shape
        device = tokens.device

        # Generate mock logits
        logits = torch.randn(
            batch_size, seq_len, 50000,
            device=device, requires_grad=True
        )

        return logits


class TestActivationCache:
    """Tests for the ActivationCache class."""

    def test_cache_activations_stores_correctly(self):
        """Verify activations are stored in the correct cache dict."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        cache = ActivationCache()

        tokens = torch.randint(0, 1000, (1, 10))

        # Cache baseline
        result = cache.cache_activations(model, tokens, "baseline")

        assert len(cache.baseline_cache) > 0
        assert len(cache.target_cache) == 0

        # Cache target
        result = cache.cache_activations(model, tokens, "target")

        assert len(cache.target_cache) > 0

    def test_interpolated_activation_shape(self):
        """Verify interpolation produces correct tensor shapes."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        cache = ActivationCache()

        tokens = torch.randint(0, 1000, (1, 10))

        cache.cache_activations(model, tokens, "baseline")
        cache.cache_activations(model, tokens, "target")

        hook_name = "blocks.0.hook_mlp_out"
        interp = cache.get_interpolated_activation(hook_name, alpha=0.5)

        assert interp.shape == (1, 10, 256)

    def test_interpolation_endpoints(self):
        """Verify interpolation at α=0 and α=1 returns endpoints."""
        cache = ActivationCache()

        # Manually set cache values for controlled test
        cache.baseline_cache["test"] = torch.zeros(1, 5, 64)
        cache.target_cache["test"] = torch.ones(1, 5, 64)

        # α=0 should give baseline
        at_zero = cache.get_interpolated_activation("test", 0.0)
        assert torch.allclose(at_zero, torch.zeros(1, 5, 64))

        # α=1 should give target
        at_one = cache.get_interpolated_activation("test", 1.0)
        assert torch.allclose(at_one, torch.ones(1, 5, 64))

        # α=0.5 should give midpoint
        at_mid = cache.get_interpolated_activation("test", 0.5)
        assert torch.allclose(at_mid, torch.full((1, 5, 64), 0.5))

    def test_clear_frees_memory(self):
        """Verify clear() empties the caches."""
        cache = ActivationCache()
        cache.baseline_cache["test"] = torch.randn(1, 10, 256)
        cache.target_cache["test"] = torch.randn(1, 10, 256)

        cache.clear()

        assert len(cache.baseline_cache) == 0
        assert len(cache.target_cache) == 0


class TestPathIntegrator:
    """Tests for the PathIntegrator class."""

    def test_gauss_legendre_points_range(self):
        """Verify GL points are in [0, 1] after transformation."""
        model = MockHookedTransformer()
        integrator = PathIntegrator(model)

        points, weights = integrator._get_gauss_legendre_points(20, torch.device("cpu"))

        assert points.min() >= 0.0
        assert points.max() <= 1.0
        assert len(points) == 20
        assert len(weights) == 20

    def test_gauss_legendre_weights_sum(self):
        """Verify GL weights sum to 1 (for [0,1] interval)."""
        model = MockHookedTransformer()
        integrator = PathIntegrator(model)

        _, weights = integrator._get_gauss_legendre_points(20, torch.device("cpu"))

        # Weights should sum to 1 for the [0,1] interval
        assert torch.isclose(weights.sum(), torch.tensor(1.0), atol=1e-6)

    def test_beta_coefficient_is_scalar(self):
        """Verify β coefficient is computed as a scalar float."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        integrator = PathIntegrator(model)

        # Create mock attributions
        mlp_attr = [torch.randn(256) for _ in range(4)]
        resid_attr = [torch.randn(256) for _ in range(4)]

        beta = integrator.compute_beta_coefficient(mlp_attr, resid_attr)

        assert isinstance(beta, float)
        assert beta >= 0  # β should be non-negative (ratio of absolute values)

    def test_beta_coefficient_empty_input(self):
        """Verify β returns 0 for empty input."""
        model = MockHookedTransformer()
        integrator = PathIntegrator(model)

        beta = integrator.compute_beta_coefficient([], [])

        assert beta == 0.0

    def test_layer_betas_shape(self):
        """Verify per-layer β has correct shape."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        integrator = PathIntegrator(model)

        mlp_attr = torch.randn(4, 256)
        resid_attr = torch.randn(4, 256)

        layer_betas = integrator._compute_layer_betas(mlp_attr, resid_attr)

        assert layer_betas.shape == (4,)

    def test_target_layers_subset(self):
        """Verify PathIntegrator can target specific layers."""
        model = MockHookedTransformer(n_layers=10, d_model=256)
        target_layers = [2, 5, 8]

        integrator = PathIntegrator(model, target_layers=target_layers)

        assert integrator.target_layers == [2, 5, 8]
        assert integrator.n_layers == 10  # Full model layers


class TestAttributionResult:
    """Tests for AttributionResult dataclass."""

    def test_attribution_result_shapes(self):
        """Verify AttributionResult stores tensors with expected shapes."""
        n_layers = 4
        d_model = 256

        result = AttributionResult(
            mlp_attributions=torch.randn(n_layers, d_model),
            resid_attributions=torch.randn(n_layers, d_model),
            attn_attributions=torch.randn(n_layers, d_model),
            beta_coefficient=0.5,
            layer_betas=torch.randn(n_layers),
        )

        assert result.mlp_attributions.shape == (n_layers, d_model)
        assert result.resid_attributions.shape == (n_layers, d_model)
        assert result.attn_attributions.shape == (n_layers, d_model)
        assert isinstance(result.beta_coefficient, float)
        assert result.layer_betas.shape == (n_layers,)


class TestComputeAttributionStatistics:
    """Tests for the compute_attribution_statistics helper."""

    def test_statistics_keys(self):
        """Verify all expected statistics are computed."""
        result = AttributionResult(
            mlp_attributions=torch.randn(4, 256),
            resid_attributions=torch.randn(4, 256),
            attn_attributions=torch.randn(4, 256),
            beta_coefficient=0.75,
            layer_betas=torch.rand(4),
        )

        stats = compute_attribution_statistics(result)

        expected_keys = [
            "beta_coefficient",
            "mean_layer_beta",
            "std_layer_beta",
            "min_layer_beta",
            "max_layer_beta",
            "mlp_total_attribution",
            "attn_total_attribution",
            "resid_total_attribution",
        ]

        for key in expected_keys:
            assert key in stats, f"Missing key: {key}"
            assert isinstance(stats[key], float), f"{key} should be float"

    def test_statistics_values_reasonable(self):
        """Verify statistics have reasonable values."""
        layer_betas = torch.tensor([0.1, 0.2, 0.3, 0.4])

        result = AttributionResult(
            mlp_attributions=torch.ones(4, 256),
            resid_attributions=torch.ones(4, 256) * 2,
            attn_attributions=torch.ones(4, 256) * 0.5,
            beta_coefficient=0.5,
            layer_betas=layer_betas,
        )

        stats = compute_attribution_statistics(result)

        assert stats["beta_coefficient"] == 0.5
        assert np.isclose(stats["mean_layer_beta"], 0.25, atol=1e-6)
        assert np.isclose(stats["min_layer_beta"], 0.1, atol=1e-6)
        assert np.isclose(stats["max_layer_beta"], 0.4, atol=1e-6)


class TestIdentifyBypassLayers:
    """Tests for bypass layer identification."""

    def test_identify_bypass_layers_threshold(self):
        """Verify layers below threshold are identified."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        integrator = PathIntegrator(model)

        # Create result with known layer betas
        result = AttributionResult(
            mlp_attributions=torch.randn(4, 256),
            resid_attributions=torch.randn(4, 256),
            attn_attributions=torch.randn(4, 256),
            beta_coefficient=0.5,
            layer_betas=torch.tensor([0.05, 0.15, 0.08, 0.25]),
        )

        bypass_layers = integrator.identify_bypass_layers(result, threshold=0.1)

        # Layers 0 and 2 have β < 0.1
        assert 0 in bypass_layers
        assert 2 in bypass_layers
        assert 1 not in bypass_layers
        assert 3 not in bypass_layers


class TestNumericalStability:
    """Tests for numerical stability edge cases."""

    def test_beta_with_zero_resid(self):
        """Verify β handles near-zero residual gracefully."""
        model = MockHookedTransformer()
        integrator = PathIntegrator(model)

        mlp_attr = [torch.randn(256)]
        resid_attr = [torch.zeros(256)]  # Zero residual

        beta = integrator.compute_beta_coefficient(mlp_attr, resid_attr)

        # Should not be inf/nan due to epsilon
        assert not np.isnan(beta)
        assert not np.isinf(beta)

    def test_layer_betas_with_zeros(self):
        """Verify layer β handles zero attributions."""
        model = MockHookedTransformer(n_layers=4, d_model=256)
        integrator = PathIntegrator(model)

        mlp_attr = torch.randn(4, 256)
        resid_attr = torch.zeros(4, 256)  # All zeros

        layer_betas = integrator._compute_layer_betas(mlp_attr, resid_attr)

        # Should not contain nan/inf
        assert not torch.any(torch.isnan(layer_betas))
        assert not torch.any(torch.isinf(layer_betas))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
