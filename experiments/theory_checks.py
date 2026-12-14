"""Numerical checks of the geometry: rates of the retraction iterations versus the frame gap, Friedrichs
angles, Newton-Tyler and conjugate-gradient iteration counts, second-order retraction, cluster bound."""
import sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
from poise.core import *

dt = torch.float64
torch.set_num_threads(2)


def near_orthodecomposable(d, N, eps, g):
    """Orthodecomposable UNTF (two blocks with the same redundancy) plus a perturbation of size eps, retracted."""
    k = math.gcd(d, N)
    if k == 1:
        return None
    d1, N1 = d // k * (k // 2 if k % 2 == 0 else 1), N // k * (k // 2 if k % 2 == 0 else 1)
    if d1 == 0 or d1 == d:
        d1, N1 = d // k, N // k
    F = torch.zeros(d, N, dtype=dt)
    F[:d1, :N1] = random_untf(d1, N1, generator=g) if N1 > d1 else torch.linalg.qr(torch.randn(d1, d1, generator=g, dtype=dt))[0]
    d2, N2 = d - d1, N - N1
    F[d1:, N1:] = random_untf(d2, N2, generator=g) if N2 > d2 else torch.linalg.qr(torch.randn(d2, d2, generator=g, dtype=dt))[0]
    G = F + eps * torch.randn(d, N, generator=g, dtype=dt)
    return tyler_retract(G)[0]


def alt_rate(F, g):
    d, N = F.shape
    alpha = N / d
    G = F + 1e-5 * torch.randn(d, N, generator=g, dtype=dt)
    errs = []
    for _ in range(400):
        G = alt_scale(G, 1)
        errs.append((G @ G.T - alpha * torch.eye(d, dtype=dt)).norm().item())
        if errs[-1] < 1e-13:
            break
    e = np.array(errs)
    ok = np.where((e > 1e-12) & (e < 1e-6))[0]
    if len(ok) < 6:
        ok = np.arange(max(0, len(e) - 8), len(e) - 1)
    r = np.exp(np.polyfit(ok, np.log(e[ok]), 1)[0])
    return float(r)


def tyler_rate(F, g):
    d, N = F.shape
    alpha = N / d
    G = F + 1e-5 * torch.randn(d, N, generator=g, dtype=dt)
    Q = torch.eye(d, dtype=dt)
    Qs = []

    def step(Q):
        q = quad(G, Q); M = (G / q) @ G.T
        Q = sym(torch.linalg.inv(M)) * alpha
        return Q * (d / torch.trace(Q))
    for _ in range(600):
        Q = step(Q)
        Qs.append(Q)
    Qstar = Qs[-1]
    e = np.array([(Qk - Qstar).norm().item() for Qk in Qs[:-1]])
    ok = np.where((e > 1e-12) & (e < 1e-7))[0]
    if len(ok) >= 6:
        return float(np.exp(np.polyfit(ok, np.log(e[ok]), 1)[0]))
    # nearly singular frames contract too slowly for 600 steps: iterate until the fixed point is reached to
    # rounding error, then fit the contraction on the same window of errors
    while len(Qs) < 400000:
        Q = step(Q)
        Qs.append(Q)
        if (Qs[-1] - Qs[-2]).norm() < 1e-15:
            break
    Qstar = Qs[-1]
    e = np.array([(Qk - Qstar).norm().item() for Qk in Qs[:-1]])
    ok = np.where((e > 1e-12) & (e < 1e-7))[0]
    return float(np.exp(np.polyfit(ok, np.log(e[ok]), 1)[0])) if len(ok) >= 6 else float('nan')


def friedrichs_cos2(F):
    d, N = F.shape
    Fn = F.numpy()
    def null(A):
        U, s, Vt = np.linalg.svd(A)
        r = (s > 1e-10 * s.max()).sum()
        return Vt[r:].T
    rows_ob = []
    for i in range(N):
        E = np.zeros((d, N)); E[:, i] = Fn[:, i]; rows_ob.append(E.ravel())
    rows_pa = []
    for a in range(d):
        for b in range(a, d):
            E = np.zeros((d, N)); E[a, :] += Fn[b, :]; E[b, :] += Fn[a, :]; rows_pa.append(E.ravel())
    s = np.sort(np.linalg.svd(null(np.array(rows_ob)).T @ null(np.array(rows_pa)), compute_uv=False))[::-1]
    dimM = d * N - N - d * (d + 1) // 2 + 1
    return float(s[dimM] ** 2)


def newton_iters(F, h, g):
    d, N = F.shape
    X = proj(F, torch.randn(d, N, generator=g, dtype=dt))[0]
    X = h * X / X.norm()
    _, _, k = tyler_retract_newton(F + X, tol=1e-12)
    _, _, k2 = tyler_retract(F + X, tol=1e-12, maxiter=400000)
    return k, k2


def second_order(F, g):
    d, N = F.shape
    X = proj(F, torch.randn(d, N, generator=g, dtype=dt))[0]
    X = X / X.norm()
    out = []
    for h in [1e-1, 3e-2, 1e-2, 3e-3]:
        cp, cm = tyler_retract_newton(F + h * X)[0], tyler_retract_newton(F - h * X)[0]
        sec = (cp - 2 * F + cm) / h ** 2
        out.append((h, proj(F, sec)[0].norm().item(), (sec - proj(F, sec)[0]).norm().item(), (cp - F - h * X).norm().item()))
    return out


def main(out):
    g = torch.Generator().manual_seed(7)
    rows = []
    cases = []
    for (d, N) in [(3, 5), (3, 7), (4, 7), (4, 9), (5, 8), (5, 11), (6, 10), (6, 13), (8, 13), (8, 20)]:
        cases.append(('random', d, N, random_untf(d, N, generator=g)))
    for (d, N) in [(2, 5), (3, 7), (4, 9), (6, 13), (8, 17), (4, 11), (6, 15)]:
        cases.append(('harmonic', d, N, harmonic_untf(d, N)))
    for (d, N) in [(4, 6), (4, 8), (6, 9), (6, 10), (8, 12)]:
        for eps in [0.3, 0.1, 0.03]:
            F = near_orthodecomposable(d, N, eps, g)
            if F is not None:
                cases.append((f'near-singular {eps}', d, N, F))
    for kind, d, N, F in cases:
        t0 = time.time()
        gam = frame_gap(F)
        alpha = N / d
        rec = dict(kind=kind, d=d, N=N, alpha=alpha, gamma=gam, pred_rate=1 - gam / alpha)
        rec['cos2_friedrichs'] = friedrichs_cos2(F) if d * N <= 200 else None
        rec['alt_rate'] = alt_rate(F, g)
        rec['tyler_rate'] = tyler_rate(F, g)
        rec['newton_iters'], rec['fixed_iters'] = newton_iters(F, 0.1, g)
        Z = torch.randn(d, N, generator=g, dtype=dt)
        S, it = cg_sym(lambda X: frame_op(F, X, alpha), tangent_rhs(F, Z), None, 1e-10)
        rec['cg_iters'] = it
        rec['second_order'] = second_order(F, g)
        rec['coh'] = coherence(F)
        rec['time'] = time.time() - t0
        rows.append(rec)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items() if k != 'second_order'}), flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'theory_checks.json')
