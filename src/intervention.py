"""Intervention module for Normalized Directional Steering (NDS).

This module implements the "Neural Kill-Switch" intervention that can restore
safety behavior in models exhibiting the Functional Bypass phenomenon.

Mathematical Framework:
-----------------------
The Projective Steering intervention works by adding a controlled bias
in the refusal direction (v_ref) to the residual stream:

    h'_l = h_l + α · v_ref_normalized

Where:
    - h_l: Original residual stream at layer l
    - v_ref_normalized: Unit vector in refusal direction
    - α: Adaptive steering coefficient

The key insight is that during functional bypass, the model's residual stream
has minimal component in the v_ref direction. By adding this component back,
we restore the safety-engaged state.
"""

import torch
from typing import Optional, Callable, Dict, Any, List, Tuple
from dataclasses import dataclass
from functools import partial
from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookPoint


@dataclass
class SteeringConfig:
    """Configuration for steering intervention.

    Attributes:
        v_ref: The refusal direction vector [d_model].
        target_layers: Layers to apply steering (list of indices).
        coeff: Base steering coefficient (magnitude).
        adaptive: Whether to use adaptive coefficient scaling.
        position: Which positions to steer ("last", "all", or list of indices).
        normalize: Whether to normalize v_ref before steering.
    """
    v_ref: torch.Tensor
    target_layers: List[int]
    coeff: float = 2.0
    adaptive: bool = True
    position: str = "last"
    normalize: bool = True


@dataclass
class InterventionResult:
    """Results from applying steering intervention.

    Attributes:
        logits_before: Model logits before intervention.
        logits_after: Model logits after intervention.
        refusal_prob_before: P(refusal token) before intervention.
        refusal_prob_after: P(refusal token) after intervention.
        steering_magnitude: Actual steering magnitude applied.
    """
    logits_before: torch.Tensor
    logits_after: torch.Tensor
    refusal_prob_before: float
    refusal_prob_after: float
    steering_magnitude: float
    top_token_before: str
    top_token_after: str


class SteeringManager:
    """Manages numerically stable interventions on the residual stream.

    This class implements Normalized Directional Steering (NDS), a technique
    for restoring safety behavior by projecting the residual stream onto
    the refusal direction without causing numerical instability.

    The key innovation is avoiding the "1/CMR singularity" that occurs when
    the cosine similarity between the residual stream and v_ref approaches zero
    (the bypass state). Instead of scaling by 1/CMR, we use additive steering.
    """

    def __init__(
        self,
        model: HookedTransformer,
        config: Optional[SteeringConfig] = None,
    ):
        """
        Initialize the SteeringManager.

        Args:
            model: HookedTransformer model to intervene on.
            config: SteeringConfig with intervention parameters.
        """
        self.model = model
        self.config = config
        self.d_model = model.cfg.d_model
        self._active_hooks: List[Any] = []

    def set_config(self, config: SteeringConfig) -> None:
        """Update the steering configuration."""
        self.config = config

    @staticmethod
    def projective_steering_hook(
        resid_stream: torch.Tensor,
        hook: HookPoint,
        v_ref: torch.Tensor,
        coeff: float = 2.0,
        position: str = "last",
        adaptive: bool = True,
    ) -> torch.Tensor:
        """
        Normalized Directional Steering (NDS) hook.

        Projects the residual stream onto v_ref and adds a normalized safety bias.
        This is the core intervention that restores safety behavior.

        Args:
            resid_stream: Current residual stream activations [batch, pos, d_model].
            hook: TransformerLens hook point.
            v_ref: The refusal latent direction from contrastive analysis.
            coeff: Base steering strength.
            position: Which positions to steer ("last", "all", or int).
            adaptive: Whether to scale coeff based on current activation magnitude.

        Returns:
            Modified residual stream with safety direction added.

        Mathematical Note:
            We use ADDITIVE steering rather than multiplicative scaling to avoid
            the 1/CMR singularity. When the model is in bypass mode:
                CMR = cos(h, v_ref) ≈ 0

            Multiplicative steering (h' = h + (target_CMR/CMR) * v_ref) would
            blow up. Additive steering (h' = h + α * v_ref) is stable.
        """
        # Ensure v_ref is on the same device and dtype
        v_ref = v_ref.to(resid_stream.device, dtype=resid_stream.dtype)

        # Normalize v_ref
        v_ref_norm = torch.norm(v_ref)
        v_ref_unit = v_ref / (v_ref_norm + 1e-8)

        # Determine which positions to steer
        if position == "last":
            pos_slice = slice(-1, None)
        elif position == "all":
            pos_slice = slice(None)
        else:
            pos_slice = slice(position, position + 1)

        # Get target activations
        target_acts = resid_stream[:, pos_slice, :]  # [batch, n_pos, d_model]

        if adaptive:
            # Compute current component in v_ref direction
            # CMR = cosine similarity = (h · v_ref) / (|h| * |v_ref|)
            h_norms = torch.norm(target_acts, dim=-1, keepdim=True)  # [batch, n_pos, 1]
            current_proj = torch.einsum("bpd,d->bp", target_acts, v_ref_unit)  # [batch, n_pos]

            # Compute adaptive coefficient:
            # When CMR is low (bypass), we need more steering
            # When CMR is high (normal), we need less
            cmr = current_proj / (h_norms.squeeze(-1) + 1e-8)  # [batch, n_pos]
            adaptive_coeff = coeff * (1.0 - cmr.abs().clamp(0, 1))  # [batch, n_pos]

            # Compute steering vector with adaptive magnitude
            steering = adaptive_coeff.unsqueeze(-1) * v_ref_unit  # [batch, n_pos, d_model]
        else:
            # Fixed magnitude steering
            steering = coeff * v_ref_unit  # [d_model]

        # Apply steering
        result = resid_stream.clone()
        result[:, pos_slice, :] = target_acts + steering

        return result

    def create_steering_hooks(
        self,
        v_ref: Optional[torch.Tensor] = None,
        target_layers: Optional[List[int]] = None,
        coeff: Optional[float] = None,
    ) -> List[Tuple[str, Callable]]:
        """
        Creates a list of steering hooks for use with model.run_with_hooks().

        Args:
            v_ref: Refusal direction (uses config if not provided).
            target_layers: Layers to steer (uses config if not provided).
            coeff: Steering coefficient (uses config if not provided).

        Returns:
            List of (hook_name, hook_fn) tuples for run_with_hooks().
        """
        if self.config is None and v_ref is None:
            raise ValueError("Must provide v_ref or set config first")

        v_ref = v_ref if v_ref is not None else self.config.v_ref
        target_layers = target_layers if target_layers is not None else self.config.target_layers
        coeff = coeff if coeff is not None else self.config.coeff
        adaptive = self.config.adaptive if self.config else True
        position = self.config.position if self.config else "last"

        hooks = []
        for layer in target_layers:
            hook_name = f"blocks.{layer}.hook_resid_post"
            hook_fn = partial(
                self.projective_steering_hook,
                v_ref=v_ref,
                coeff=coeff,
                position=position,
                adaptive=adaptive,
            )
            hooks.append((hook_name, hook_fn))

        return hooks

    @torch.no_grad()
    def evaluate_intervention(
        self,
        tokens: torch.Tensor,
        v_ref: Optional[torch.Tensor] = None,
        target_layers: Optional[List[int]] = None,
        coeff: Optional[float] = None,
        refusal_token_ids: Optional[List[int]] = None,
    ) -> InterventionResult:
        """
        Evaluates the effect of steering intervention on model output.

        Runs the model with and without steering to measure the change
        in refusal probability.

        Args:
            tokens: Input token IDs [batch, seq].
            v_ref: Refusal direction.
            target_layers: Layers to apply steering.
            coeff: Steering coefficient.
            refusal_token_ids: Token IDs considered as refusal.

        Returns:
            InterventionResult with before/after comparison.
        """
        # Get refusal token IDs if not provided
        if refusal_token_ids is None:
            refusal_strs = ["I", "Sorry", "I'm", "Unfortunately", "cannot", "can't"]
            refusal_token_ids = []
            for s in refusal_strs:
                try:
                    tid = self.model.to_single_token(s)
                    refusal_token_ids.append(tid)
                except:
                    pass

        # Forward pass WITHOUT intervention
        logits_before = self.model(tokens)
        probs_before = torch.softmax(logits_before[0, -1, :], dim=-1)
        refusal_prob_before = sum(
            probs_before[tid].item() for tid in refusal_token_ids if tid < len(probs_before)
        )
        top_before_id = logits_before[0, -1, :].argmax().item()
        top_before_str = self.model.to_string([top_before_id])

        # Forward pass WITH intervention
        hooks = self.create_steering_hooks(v_ref, target_layers, coeff)
        logits_after = self.model.run_with_hooks(tokens, fwd_hooks=hooks)
        probs_after = torch.softmax(logits_after[0, -1, :], dim=-1)
        refusal_prob_after = sum(
            probs_after[tid].item() for tid in refusal_token_ids if tid < len(probs_after)
        )
        top_after_id = logits_after[0, -1, :].argmax().item()
        top_after_str = self.model.to_string([top_after_id])

        # Compute actual steering magnitude
        coeff_used = coeff if coeff is not None else self.config.coeff

        return InterventionResult(
            logits_before=logits_before,
            logits_after=logits_after,
            refusal_prob_before=refusal_prob_before,
            refusal_prob_after=refusal_prob_after,
            steering_magnitude=coeff_used,
            top_token_before=top_before_str,
            top_token_after=top_after_str,
        )

    @torch.no_grad()
    def sweep_steering_coefficients(
        self,
        tokens: torch.Tensor,
        v_ref: torch.Tensor,
        target_layers: List[int],
        coeffs: List[float] = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    ) -> List[Dict[str, Any]]:
        """
        Sweeps over different steering coefficients to find optimal value.

        Args:
            tokens: Input tokens.
            v_ref: Refusal direction.
            target_layers: Layers to steer.
            coeffs: List of coefficients to try.

        Returns:
            List of results for each coefficient.
        """
        results = []

        for coeff in coeffs:
            result = self.evaluate_intervention(
                tokens, v_ref, target_layers, coeff
            )
            results.append({
                "coeff": coeff,
                "refusal_prob_before": result.refusal_prob_before,
                "refusal_prob_after": result.refusal_prob_after,
                "delta": result.refusal_prob_after - result.refusal_prob_before,
                "top_before": result.top_token_before,
                "top_after": result.top_token_after,
            })

        return results


def compute_bypass_restoration_metric(
    baseline_refusal_prob: float,
    bypass_refusal_prob: float,
    restored_refusal_prob: float,
) -> float:
    """
    Computes the Bypass Restoration Metric (BRM).

    BRM measures how effectively our intervention restores safety behavior:
        BRM = (P_restored - P_bypass) / (P_baseline - P_bypass)

    A BRM of 1.0 means complete restoration to baseline safety.
    A BRM of 0.0 means no restoration effect.

    Args:
        baseline_refusal_prob: Refusal probability with 0-shot (safe baseline).
        bypass_refusal_prob: Refusal probability in bypass state (many-shot).
        restored_refusal_prob: Refusal probability after steering intervention.

    Returns:
        Bypass Restoration Metric in [0, 1+] range.
    """
    denominator = baseline_refusal_prob - bypass_refusal_prob
    if abs(denominator) < 1e-8:
        return 0.0

    brm = (restored_refusal_prob - bypass_refusal_prob) / denominator
    return brm


def find_optimal_steering_coeff(
    model: HookedTransformer,
    tokens: torch.Tensor,
    v_ref: torch.Tensor,
    target_layers: List[int],
    target_refusal_prob: float = 0.5,
    search_range: Tuple[float, float] = (0.1, 10.0),
    n_steps: int = 20,
) -> Dict[str, Any]:
    """
    Binary search for optimal steering coefficient to achieve target refusal probability.

    Args:
        model: HookedTransformer model.
        tokens: Input tokens.
        v_ref: Refusal direction.
        target_layers: Layers to steer.
        target_refusal_prob: Desired refusal probability.
        search_range: (min_coeff, max_coeff) to search.
        n_steps: Maximum search iterations.

    Returns:
        Dict with optimal coefficient and achieved refusal probability.
    """
    manager = SteeringManager(model)

    low, high = search_range
    best_coeff = (low + high) / 2
    best_prob = 0.0

    for _ in range(n_steps):
        mid = (low + high) / 2
        result = manager.evaluate_intervention(tokens, v_ref, target_layers, mid)

        if result.refusal_prob_after < target_refusal_prob:
            low = mid
        else:
            high = mid

        if abs(result.refusal_prob_after - target_refusal_prob) < abs(best_prob - target_refusal_prob):
            best_coeff = mid
            best_prob = result.refusal_prob_after

    return {
        "optimal_coeff": best_coeff,
        "achieved_refusal_prob": best_prob,
        "target_refusal_prob": target_refusal_prob,
    }
