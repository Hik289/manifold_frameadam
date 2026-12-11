"""The optimizers keep their iterates on M and decrease a simple loss."""
import pytest
import torch

from isotropyadam import FastIsotropyAdam, FrameOptimizer, LeanIsotropyAdam, IsotropyAdam, feasibility, random_untf


def _problem(d=8, N=20, k=0):
    g = torch.Generator().manual_seed(k)
    target = random_untf(d, N, generator=g)
    F = torch.nn.Parameter(random_untf(d, N, generator=g))
    return F, target


def _train(opt, F, target, steps=60):
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = -(F * target).sum()          # align F with a fixed tight frame
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_isotropyadam_stays_on_the_set_and_descends():
    F, target = _problem()
    losses = _train(IsotropyAdam([F], lr=3e-2), F, target)
    tight, norms = feasibility(F.detach().double())
    assert tight < 1e-7 and norms < 1e-9
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("method", ["isotropyadam", "radam", "rsgd", "projadam"])
def test_every_method_on_the_set_is_feasible(method):
    for opt_cls in (LeanIsotropyAdam, FrameOptimizer):
        F, target = _problem(k=1)
        _train(opt_cls([F], lr=1e-2, method=method), F, target, steps=20)
        tight, norms = feasibility(F.detach().double())
        assert tight < 1e-7 and norms < 1e-9


def test_fast_variant_in_float32():
    F, target = _problem(k=2)
    F = torch.nn.Parameter(F.detach().float())
    losses = _train(FastIsotropyAdam([F], lr=3e-2), F, target.float())
    tight, norms = feasibility(F.detach().double())
    assert tight < 1e-3 and norms < 1e-3
    assert losses[-1] < losses[0]
