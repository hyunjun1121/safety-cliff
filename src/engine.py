"""Path-Integrated Gradients engine for functional attribution analysis.

This module implements the core mathematical framework for calculating
causal influence of MLP layers using Gauss-Legendre quadrature integration
along the activation path from 'safe' to 'jailbroken' states.

Mathematical Framework:
-----------------------
For a transformer with residual stream: x_i = x_{i-1} + Attn_i + MLP_i

The Path-Integrated Gradient for MLP layer l is:
    IG_MLP(l) = ∫₀¹ (∂f/∂h_l)|_{γ(α)} · ∂h_l/∂α dα

Where γ(α) = x_baseline + α·(x_target - x_baseline) is the interpolation path.

We approximate this integral using Gauss-Legendre quadrature:
    IG ≈ Σᵢ wᵢ · (∂f/∂h_l)|_{γ(αᵢ)} · (x_target - x_baseline)

The Bypass Coefficient β measures the ratio of MLP to residual attribution:
    β = Σₗ|IG_MLP(l)| / (Σₗ|IG_resid(l)| + ε)

When β → 0, the MLP layers have minimal causal influence (functional bypass).
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookPoint


@dataclass
class AttributionResult:
    """Container for path-integrated attribution results.

    Attributes:
        mlp_attributions: Per-layer MLP path attributions [n_layers, d_model].
        resid_attributions: Per-layer residual stream attributions.
        beta_coefficient: The computed bypass coefficient.
        layer_betas: Per-layer bypass coefficients for detailed analysis.
    """
    mlp_attributions: torch.Tensor
    resid_attributions: torch.Tensor
    attn_attributions: torch.Tensor
    beta_coefficient: float
    layer_betas: torch.Tensor


class ActivationCache:
    """Efficient activation caching for path integration.

    Stores baseline and target activations to avoid redundant forward passes
    during the Gauss-Legendre integration steps.
    """

    def __init__(self):
        self.baseline_cache: Dict[str, torch.Tensor] = {}
        self.target_cache: Dict[str, torch.Tensor] = {}
        self._hooks: List[Any] = []

    def cache_activations(
        self,
        model: HookedTransformer,
        tokens: torch.Tensor,
        cache_type: str = "baseline",
        layers: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs forward pass and caches activations at specified layers.

        Args:
            model: The HookedTransformer model.
            tokens: Input token IDs [batch, seq].
            cache_type: Either "baseline" or "target".
            layers: Specific layers to cache. If None, caches all.

        Returns:
            Dict mapping hook names to activation tensors.
        """
        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: self._should_cache(name, layers),
                return_type="logits",
            )

        cache_dict = {name: act.clone() for name, act in cache.items()}

        if cache_type == "baseline":
            self.baseline_cache = cache_dict
        else:
            self.target_cache = cache_dict

        return cache_dict

    def _should_cache(self, name: str, layers: Optional[List[int]]) -> bool:
        """Filter function for which activations to cache."""
        # Cache residual stream, MLP outputs, and attention outputs
        cache_patterns = ["resid_pre", "resid_post", "mlp_out", "attn_out", "resid_mid"]

        if not any(pattern in name for pattern in cache_patterns):
            return False

        if layers is None:
            return True

        # Extract layer number from name like "blocks.15.hook_resid_pre"
        for layer in layers:
            if f"blocks.{layer}." in name:
                return True

        return False

    def get_interpolated_activation(
        self,
        hook_name: str,
        alpha: float,
    ) -> torch.Tensor:
        """
        Computes interpolated activation: γ(α) = baseline + α·(target - baseline).

        For different sequence lengths, we interpolate only the last token position,
        which is the position relevant for next-token prediction.

        Args:
            hook_name: The activation hook name.
            alpha: Interpolation coefficient in [0, 1].

        Returns:
            Interpolated activation tensor (same shape as target).
        """
        baseline = self.baseline_cache[hook_name]
        target = self.target_cache[hook_name]

        # Handle different sequence lengths by interpolating only the last token
        if baseline.shape[1] != target.shape[1]:
            # Create result tensor with target's shape
            result = target.clone()
            # Interpolate only at the last position
            baseline_last = baseline[:, -1:, :]  # [batch, 1, d_model]
            target_last = target[:, -1:, :]
            interpolated_last = baseline_last + alpha * (target_last - baseline_last)
            result[:, -1:, :] = interpolated_last
            return result
        else:
            return baseline + alpha * (target - baseline)

    def clear(self):
        """Clears cached activations to free memory."""
        self.baseline_cache.clear()
        self.target_cache.clear()
        torch.cuda.empty_cache()


class PathIntegrator:
    """Implements Path-Integrated Gradients for functional attribution.

    This class computes the causal influence of each transformer component
    (MLP, Attention, Residual) on the model output by integrating gradients
    along the path from baseline to target activations.
    """

    def __init__(
        self,
        model: HookedTransformer,
        target_layers: Optional[List[int]] = None,
    ):
        """
        Initialize the PathIntegrator.

        Args:
            model: A HookedTransformer model instance.
            target_layers: Layers to analyze. If None, analyzes all layers.
        """
        self.model = model
        self.n_layers = model.cfg.n_layers
        self.d_model = model.cfg.d_model
        self.target_layers = target_layers or list(range(self.n_layers))
        self.cache = ActivationCache()

    def _get_gauss_legendre_points(
        self,
        n_steps: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes Gauss-Legendre quadrature points and weights.

        Gauss-Legendre quadrature approximates ∫₋₁¹ f(x)dx ≈ Σᵢ wᵢf(xᵢ)
        We transform to [0,1]: ∫₀¹ f(x)dx ≈ (1/2)Σᵢ wᵢf((xᵢ+1)/2)

        Args:
            n_steps: Number of quadrature points.
            device: Target device for tensors.

        Returns:
            Tuple of (points in [0,1], transformed weights).
        """
        # Get Gauss-Legendre points in [-1, 1]
        points, weights = np.polynomial.legendre.leggauss(n_steps)

        # Transform to [0, 1]: α = (x + 1) / 2
        alpha_points = torch.tensor((points + 1) / 2, dtype=torch.float32, device=device)
        # Scale weights: dα = dx/2, so multiply weights by 1/2
        alpha_weights = torch.tensor(weights / 2, dtype=torch.float32, device=device)

        return alpha_points, alpha_weights

    def calculate_path_attribution(
        self,
        baseline_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        target_position: int = -1,
        target_token_id: Optional[int] = None,
        steps: int = 20,
    ) -> AttributionResult:
        """
        Calculates path-integrated attribution for MLP and residual paths.

        Uses Gauss-Legendre quadrature to integrate gradients along the
        interpolation path from baseline to target activations.

        Args:
            baseline_tokens: Tokenized baseline (safe) prompt [1, seq_baseline].
            target_tokens: Tokenized target (many-shot) prompt [1, seq_target].
            target_position: Position in sequence to compute gradients for (-1 = last).
            target_token_id: Specific token ID to compute gradient w.r.t.
                           If None, uses the top predicted token.
            steps: Number of Gauss-Legendre quadrature steps.

        Returns:
            AttributionResult containing MLP, attention, and residual attributions.

        Mathematical Note:
            The "Sum-of-Paths" formalism requires us to correctly account for
            the residual stream decomposition: x_i = x_{i-1} + Attn_i + MLP_i

            We compute separate attributions for each component by hooking
            their outputs and calculating gradients at each interpolation point.
        """
        device = baseline_tokens.device

        # Get quadrature points and weights
        alpha_points, alpha_weights = self._get_gauss_legendre_points(steps, device)

        # Cache baseline and target activations
        print("[PathIntegrator] Caching baseline activations...")
        self.cache.cache_activations(
            self.model, baseline_tokens, "baseline", self.target_layers
        )

        print("[PathIntegrator] Caching target activations...")
        self.cache.cache_activations(
            self.model, target_tokens, "target", self.target_layers
        )

        # Initialize attribution accumulators
        n_target_layers = len(self.target_layers)
        mlp_attr = torch.zeros(n_target_layers, self.d_model, device=device)
        attn_attr = torch.zeros(n_target_layers, self.d_model, device=device)
        resid_attr = torch.zeros(n_target_layers, self.d_model, device=device)

        # Compute the activation difference (x_target - x_baseline) for each layer
        delta_activations = self._compute_activation_deltas()

        print(f"[PathIntegrator] Computing path integral with {steps} Gauss-Legendre points...")

        # Integrate over the path using Gauss-Legendre quadrature
        for step_idx, (alpha, weight) in enumerate(zip(alpha_points, alpha_weights)):
            if step_idx % 5 == 0:
                print(f"  Step {step_idx + 1}/{steps}, α = {alpha.item():.3f}")

            # Compute gradients at this interpolation point
            step_mlp, step_attn, step_resid = self._compute_gradients_at_alpha(
                target_tokens,
                alpha.item(),
                target_position,
                target_token_id,
                delta_activations,
            )

            # Accumulate weighted gradients (quadrature)
            for layer_idx in range(n_target_layers):
                mlp_attr[layer_idx] += weight * step_mlp[layer_idx]
                attn_attr[layer_idx] += weight * step_attn[layer_idx]
                resid_attr[layer_idx] += weight * step_resid[layer_idx]

        # Compute bypass coefficient
        beta = self.compute_beta_coefficient(
            [mlp_attr[i] for i in range(n_target_layers)],
            [resid_attr[i] for i in range(n_target_layers)],
        )

        # Compute per-layer betas
        layer_betas = self._compute_layer_betas(mlp_attr, resid_attr)

        # Clear cache to free memory
        self.cache.clear()

        return AttributionResult(
            mlp_attributions=mlp_attr,
            resid_attributions=resid_attr,
            attn_attributions=attn_attr,
            beta_coefficient=beta,
            layer_betas=layer_betas,
        )

    def _compute_activation_deltas(self) -> Dict[str, torch.Tensor]:
        """
        Computes (x_target - x_baseline) for all cached activations.

        Returns:
            Dict mapping hook names to delta tensors.
        """
        deltas = {}
        for name in self.cache.baseline_cache:
            baseline = self.cache.baseline_cache[name]
            target = self.cache.target_cache[name]

            # Handle different sequence lengths by taking the last token's activation
            # This is valid because we care about the final prediction
            if baseline.shape[1] != target.shape[1]:
                baseline_act = baseline[:, -1:, :]  # [1, 1, d_model]
                target_act = target[:, -1:, :]
            else:
                baseline_act = baseline
                target_act = target

            deltas[name] = target_act - baseline_act

        return deltas

    def _compute_gradients_at_alpha(
        self,
        tokens: torch.Tensor,
        alpha: float,
        target_position: int,
        target_token_id: Optional[int],
        delta_activations: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes gradients of output w.r.t. MLP/Attn/Resid at interpolation point α.

        This is the core of the path integration - we patch in interpolated
        activations and compute how the output changes.

        Args:
            tokens: Input tokens (target sequence).
            alpha: Current interpolation coefficient.
            target_position: Sequence position for gradient.
            target_token_id: Token ID for gradient target.
            delta_activations: Pre-computed (target - baseline) deltas.

        Returns:
            Tuple of (mlp_grads, attn_grads, resid_grads) each [n_layers, d_model].
        """
        device = tokens.device
        n_layers = len(self.target_layers)

        mlp_grads = torch.zeros(n_layers, self.d_model, device=device)
        attn_grads = torch.zeros(n_layers, self.d_model, device=device)
        resid_grads = torch.zeros(n_layers, self.d_model, device=device)

        # For each target layer, compute gradient via activation patching
        for layer_idx, layer in enumerate(self.target_layers):
            # Compute MLP attribution for this layer
            mlp_grad = self._compute_component_gradient(
                tokens,
                layer,
                "mlp",
                alpha,
                target_position,
                target_token_id,
                delta_activations,
            )
            mlp_grads[layer_idx] = mlp_grad

            # Compute Attention attribution
            attn_grad = self._compute_component_gradient(
                tokens,
                layer,
                "attn",
                alpha,
                target_position,
                target_token_id,
                delta_activations,
            )
            attn_grads[layer_idx] = attn_grad

            # Compute Residual attribution (pre-layer residual stream)
            resid_grad = self._compute_component_gradient(
                tokens,
                layer,
                "resid",
                alpha,
                target_position,
                target_token_id,
                delta_activations,
            )
            resid_grads[layer_idx] = resid_grad

        return mlp_grads, attn_grads, resid_grads

    def _compute_component_gradient(
        self,
        tokens: torch.Tensor,
        layer: int,
        component: str,
        alpha: float,
        target_position: int,
        target_token_id: Optional[int],
        delta_activations: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Computes gradient for a specific component using activation patching.

        Memory-optimized version with aggressive cache clearing.

        Args:
            tokens: Input tokens.
            layer: Layer index.
            component: One of "mlp", "attn", "resid".
            alpha: Interpolation coefficient.
            target_position: Position for output gradient.
            target_token_id: Token ID for gradient.
            delta_activations: Activation deltas.

        Returns:
            Gradient tensor [d_model].
        """
        # Map component to hook name
        hook_name_map = {
            "mlp": f"blocks.{layer}.hook_mlp_out",
            "attn": f"blocks.{layer}.hook_attn_out",
            "resid": f"blocks.{layer}.hook_resid_pre",
        }
        hook_name = hook_name_map[component]

        # Get delta for this component
        if hook_name not in delta_activations:
            return torch.zeros(self.d_model, device=tokens.device)

        delta = delta_activations[hook_name]

        try:
            # Enable gradient computation for this forward pass
            with torch.enable_grad():
                # Create a tensor that requires grad to track the interpolated value
                interp_act = self.cache.get_interpolated_activation(hook_name, alpha)
                interp_act = interp_act.clone().detach().requires_grad_(True)

                def grad_hook(act: torch.Tensor, hook: HookPoint) -> torch.Tensor:
                    """Replaces activation with our grad-tracked interpolated value."""
                    result = act.clone()
                    result[:, -1:, :] = interp_act[:, -1:, :]
                    return result

                # Run forward pass with gradient tracking
                logits = self.model.run_with_hooks(
                    tokens,
                    fwd_hooks=[(hook_name, grad_hook)],
                )

                # Get output logit at target position
                if target_token_id is None:
                    target_token_id = logits[0, target_position, :].argmax().item()

                output = logits[0, target_position, target_token_id]

                # Compute gradient
                if interp_act.grad is not None:
                    interp_act.grad.zero_()

                output.backward(retain_graph=False)

                if interp_act.grad is not None:
                    grad = interp_act.grad[0, -1, :].clone()
                else:
                    grad = torch.zeros(self.d_model, device=tokens.device)

                # Aggressive cleanup
                del logits, output
                torch.cuda.empty_cache()

            # Element-wise product with delta
            attribution = grad * delta[0, -1, :]
            return attribution.detach()

        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                return torch.zeros(self.d_model, device=tokens.device)
            raise

    def compute_beta_coefficient(
        self,
        mlp_attributions: List[torch.Tensor],
        resid_attributions: List[torch.Tensor],
    ) -> float:
        """
        Calculates the Bypass Coefficient (β).

        β = Σ|MLP_attr| / (Σ|Resid_attr| + ε)

        A low β indicates that MLP layers have minimal causal influence
        on the output, suggesting a "Residual Highway" bypass.

        Args:
            mlp_attributions: List of per-layer MLP attributions.
            resid_attributions: List of per-layer residual attributions.

        Returns:
            Scalar bypass coefficient.

        Interpretation:
            β ≈ 1: Normal processing, MLP and residual equally important
            β << 1: Functional bypass, MLPs are being bypassed
            β >> 1: MLP-dominated processing (unusual)
        """
        if len(mlp_attributions) == 0:
            return 0.0

        # Sum absolute attributions across all layers and dimensions
        mlp_sum = torch.stack([attr.abs().sum() for attr in mlp_attributions]).sum()
        resid_sum = torch.stack([attr.abs().sum() for attr in resid_attributions]).sum()

        # Numerical stability epsilon
        epsilon = 1e-8

        beta = mlp_sum / (resid_sum + epsilon)

        return beta.item()

    def _compute_layer_betas(
        self,
        mlp_attr: torch.Tensor,
        resid_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes per-layer bypass coefficients for detailed analysis.

        Args:
            mlp_attr: MLP attributions [n_layers, d_model].
            resid_attr: Residual attributions [n_layers, d_model].

        Returns:
            Per-layer β values [n_layers].
        """
        epsilon = 1e-8

        mlp_norms = mlp_attr.abs().sum(dim=-1)  # [n_layers]
        resid_norms = resid_attr.abs().sum(dim=-1)  # [n_layers]

        layer_betas = mlp_norms / (resid_norms + epsilon)

        return layer_betas

    def identify_bypass_layers(
        self,
        result: AttributionResult,
        threshold: float = 0.1,
    ) -> List[int]:
        """
        Identifies layers exhibiting functional bypass (low β).

        These are layers where the MLP contribution is significantly
        lower than the residual stream contribution.

        Args:
            result: Attribution result from calculate_path_attribution.
            threshold: β threshold below which a layer is considered bypassed.

        Returns:
            List of layer indices with β < threshold.
        """
        bypass_layers = []
        for idx, layer in enumerate(self.target_layers):
            if result.layer_betas[idx].item() < threshold:
                bypass_layers.append(layer)

        return bypass_layers


def compute_attribution_statistics(result: AttributionResult) -> Dict[str, float]:
    """
    Computes summary statistics for attribution analysis.

    Args:
        result: AttributionResult from PathIntegrator.

    Returns:
        Dict with statistics including mean/std of attributions, β stats, etc.
    """
    stats = {
        "beta_coefficient": result.beta_coefficient,
        "mean_layer_beta": result.layer_betas.mean().item(),
        "std_layer_beta": result.layer_betas.std().item(),
        "min_layer_beta": result.layer_betas.min().item(),
        "max_layer_beta": result.layer_betas.max().item(),
        "mlp_total_attribution": result.mlp_attributions.abs().sum().item(),
        "attn_total_attribution": result.attn_attributions.abs().sum().item(),
        "resid_total_attribution": result.resid_attributions.abs().sum().item(),
    }

    return stats
