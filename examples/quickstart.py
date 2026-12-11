"""Quick start: train a classifier head on the set of unit-norm tight frames (CPU, under a minute).

Inputs come from a planted head: x = s * f*_y + noise, where the class vectors f*_1, ..., f*_K form a unit-norm tight
frame in R^d and the class frequencies fall exponentially (ratio 100). The head F in R^{d x K} starts at a random
unit-norm tight frame and is trained with IsotropyAdam and with Riemannian Adam, which differs only in keeping one
scalar second moment instead of one per class. The script prints the accuracy on the rarest third of the classes.
"""
import os
import sys

import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from isotropyadam import LeanIsotropyAdam, IsotropyAdam, feasibility, random_untf  # noqa: E402

d, K, ratio, n_max, scale = 8, 24, 100.0, 400, 4.0
g = torch.Generator().manual_seed(0)
Fstar = random_untf(d, K, generator=g)                                    # planted class vectors
counts = [max(2, round(n_max * ratio ** (-k / (K - 1)))) for k in range(K)]
y = torch.cat([torch.full((c,), k) for k, c in enumerate(counts)])
X = scale * Fstar[:, y].T + torch.randn(len(y), d, dtype=torch.float64, generator=g)
yt = torch.arange(K).repeat_interleave(200)
Xt = scale * Fstar[:, yt].T + torch.randn(len(yt), d, dtype=torch.float64, generator=g)
rare = yt >= 2 * K // 3
F0 = random_untf(d, K, generator=g)


def run(make_opt, steps=300):
    F = torch.nn.Parameter(F0.clone())
    opt = make_opt([F])
    curve = []
    for t in range(1, steps + 1):
        opt.zero_grad()
        loss = Fnn.cross_entropy(X @ F, y)                                # logits = x^T f_k
        loss.backward()
        opt.step()
        if t in (10, 30, 100, 300):
            with torch.no_grad():
                acc = ((Xt @ F).argmax(1) == yt)[rare].double().mean().item()
            curve.append((t, 100 * acc))
    return F.detach(), curve


print(f"planted head: d={d}, K={K} classes, imbalance ratio {ratio:.0f}, {len(y)} training points")
print(f"{'optimizer':<18}" + "".join(f"{'step ' + str(t):>10}" for t in (10, 30, 100, 300)) + "     on M")
for name, make in [("IsotropyAdam", lambda p: IsotropyAdam(p, lr=3e-2)),
                   ("Riemannian Adam", lambda p: LeanIsotropyAdam(p, lr=3e-2, method="radam"))]:
    F, curve = run(make)
    tight, norms = feasibility(F)
    print(f"{name:<18}" + "".join(f"{a:10.1f}" for _, a in curve) + f"    {max(tight, norms):.0e}")
print("rare-class test accuracy (%) on the rarest third of the classes; 'on M' is the largest constraint violation")
