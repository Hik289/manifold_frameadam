"""Numerical checks of the geometry of the set M of unit-norm tight frames."""
import math

import pytest
import torch

from isotropyadam import feasibility, frame_gap, harmonic_untf, proj, proj_w, random_untf, tyler_retract, tyler_retract_newton
from isotropyadam.core import col_dots, sym

SIZES = [(3, 5), (6, 13), (16, 37)]


def _gen(k):
    return torch.Generator().manual_seed(k)


@pytest.mark.parametrize("d,N", SIZES)
def test_random_frame_is_feasible(d, N):
    F = random_untf(d, N, generator=_gen(0))
    tight, norms = feasibility(F)
    assert tight < 1e-8 and norms < 1e-10
    assert frame_gap(F) > 0


@pytest.mark.parametrize("d,N", SIZES)
def test_projection_is_tangent_idempotent_and_orthogonal(d, N):
    F = random_untf(d, N, generator=_gen(1))
    Z = torch.randn(d, N, dtype=torch.float64, generator=_gen(2))
    X = proj(F, Z)[0]
    # tangent: <f_i, x_i> = 0 for every column and X F^T is skew-symmetric
    assert col_dots(F, X).abs().max() < 1e-8
    assert sym(X @ F.T).abs().max() < 1e-8
    # idempotent
    assert (proj(F, X)[0] - X).abs().max() < 1e-8
    # the residual is orthogonal to every tangent vector
    T = proj(F, torch.randn(d, N, dtype=torch.float64, generator=_gen(3)))[0]
    assert abs(((Z - X) * T).sum().item()) < 1e-8


@pytest.mark.parametrize("d,N", SIZES)
def test_weighted_projection_is_tangent(d, N):
    F = random_untf(d, N, generator=_gen(4))
    Z = torch.randn(d, N, dtype=torch.float64, generator=_gen(5))
    w = torch.rand(N, dtype=torch.float64, generator=_gen(6)) + 0.2
    X = proj_w(F, Z, w)[0]
    assert col_dots(F, X).abs().max() < 1e-8
    assert sym(X @ F.T).abs().max() < 1e-8


@pytest.mark.parametrize("d,N", SIZES)
def test_retraction_returns_to_the_set_and_is_first_order(d, N):
    F = random_untf(d, N, generator=_gen(7))
    T = proj(F, torch.randn(d, N, dtype=torch.float64, generator=_gen(8)))[0]
    T = T / T.norm()
    for h in (1e-2, 1e-3):
        Fh = tyler_retract(F + h * T)[0]
        tight, norms = feasibility(Fh)
        assert tight < 1e-8 and norms < 1e-10
        assert (Fh - F - h * T).norm() < 10 * h ** 2


@pytest.mark.parametrize("d,N", SIZES)
def test_newton_retraction_matches_fixed_point(d, N):
    F = random_untf(d, N, generator=_gen(9))
    G = F + 0.05 * torch.randn(d, N, dtype=torch.float64, generator=_gen(10))
    A = tyler_retract(G, tol=1e-13)[0]
    B, _, k = tyler_retract_newton(G, tol=1e-13)
    assert (A - B).abs().max() < 1e-8
    assert k <= 10


def test_harmonic_frame_gap_and_angle():
    # harmonic frames are unit-norm tight frames; sin^2 of the Friedrichs angle equals gamma/alpha in (0, 1]
    F = harmonic_untf(4, 9)
    tight, norms = feasibility(F)
    assert tight < 1e-10 and norms < 1e-12
    gamma, alpha = frame_gap(F), 9 / 4
    assert 0 < gamma / alpha <= 1 + 1e-12


def test_projected_direction_is_a_descent_direction():
    d, N = 6, 13
    F = random_untf(d, N, generator=_gen(11))
    E = torch.randn(d, N, dtype=torch.float64, generator=_gen(12))
    g = proj(F, E)[0]
    w = torch.rand(N, dtype=torch.float64, generator=_gen(13)) + 0.2
    u = proj_w(F, g / w, w)[0]
    assert (E * u).sum() > 0
    assert math.isfinite(u.norm().item())
