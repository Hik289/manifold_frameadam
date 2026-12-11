"""POISE: adaptive optimization of unit-norm weights in isotropic position.

A weight matrix F = [f_1, ..., f_N] in R^{d x N} (N >= d) is kept on the set of unit-norm tight frames

    M = { F : ||f_i|| = 1 for every i,  F F^T = (N/d) I_d },

whose columns have unit norm and are in isotropic position. Each POISE step projects the gradient onto the tangent
space with one solve of the frame Laplacian, transports the momentum by the same projection, divides every column
by its own second moment, and returns to M through Tyler's M-estimator of scatter, computed by a few Newton steps.
"""
from .core import (
    FrameOptimizer,
    FastPOISE,
    LeanPOISE,
    canonical_method,
    proj,
    proj_w,
    tyler_retract,
    tyler_retract_newton,
    feasibility,
    frame_gap,
    coherence,
    welch_bound,
    random_untf,
    harmonic_untf,
    design_frame,
    penalty,
)

__version__ = "1.0.0"


class POISE(LeanPOISE):
    """POISE for parameters of shape (d, N), N >= d, that lie on M.

    This is ``LeanPOISE(params, method="poise")``, the implementation used in the experiments: geometry in float64
    on the CPU, one factorization of the frame Laplacian per step, and a retraction by Newton steps that run until
    the iterate satisfies ||f_i|| = 1 and F F^T = (N/d) I to about 1e-12. ``FastPOISE`` runs the same update on the
    parameter's device with a fixed number of Newton steps. ``FrameOptimizer`` implements the baselines on M
    (method "radam", "rsgd", "projadam", ...) and, with method "poise", the variant whose last projection is
    orthogonal for the metric of the second moment.

    Args:
        params: iterable of parameters (or parameter groups) of shape (d, N) that lie on M.
        lr: step size.
        betas: coefficients of the first and of the per-column second moment.
        eps: added to the square root of the second moment.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr=lr, betas=betas, eps=eps, method="poise")


__all__ = [
    "POISE",
    "FrameOptimizer",
    "FastPOISE",
    "LeanPOISE",
    "canonical_method",
    "proj",
    "proj_w",
    "tyler_retract",
    "tyler_retract_newton",
    "feasibility",
    "frame_gap",
    "coherence",
    "welch_bound",
    "random_untf",
    "harmonic_untf",
    "design_frame",
    "penalty",
]
