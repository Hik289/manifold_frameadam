"""Frame design: unit-norm tight frames with minimal coherence (Grassmannian frames).

Every method starts from the same random unit-norm tight frame, minimizes the smoothed maximum
of the squared inner products for 2000 iterations (annealed log-sum-exp), and must return a unit-norm
tight frame; infeasible methods are mapped to the manifold by the Tyler map at the end.
"""
import sys, os, math, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import torch
from isotropyadam.core import *


def lse_coh(F, p):
    G = F.T @ F
    N = G.shape[0]
    iu = torch.triu_indices(N, N, 1)
    x = G[iu[0], iu[1]] ** 2
    return torch.logsumexp(p * x, 0) / p


def pschedule(t, T, p0=20.0, p1=2000.0):
    return p0 * (p1 / p0) ** (t / max(1, T - 1))


def run_manifold(F0, method, lr, T):
    F = torch.nn.Parameter(F0.clone())
    opt = FrameOptimizer([F], lr=lr, method=method)
    for t in range(T):
        opt.zero_grad()
        lse_coh(F, pschedule(t, T)).backward()
        opt.step()
    return F.data


def run_penalty(F0, lr, T, lam):
    F = torch.nn.Parameter(F0.clone())
    opt = torch.optim.Adam([F], lr=lr)
    for t in range(T):
        opt.zero_grad()
        Fn = F / F.norm(dim=0, keepdim=True)
        (lse_coh(Fn, pschedule(t, T)) + lam * penalty(F)).backward()
        opt.step()
    return F.data


def run_apm(F0, T, d):
    """Alternating projection of Tropp, Dhillon, Heath and Strohmer (2005) for structured tight frames."""
    N = F0.shape[1]; alpha = N / d
    G = F0.T @ F0
    mu0 = coherence(F0)
    mu_w = welch_bound(d, N)
    best, bestc = F0.clone(), mu0
    for t in range(T):
        mu_t = mu_w + (mu0 - mu_w) * (1 - t / T) ** 2
        H = G.clamp(-mu_t, mu_t)
        H.fill_diagonal_(1.0)
        w, V = torch.linalg.eigh(H)
        U = V[:, -d:]
        G = alpha * U @ U.T
        if t % 10 == 9 or t == T - 1:
            Fu = tyler_retract_newton(math.sqrt(alpha) * U.T)[0]
            c = coherence(Fu)
            if c < bestc:
                bestc, best = c, Fu
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='3x6')
    ap.add_argument('--T', type=int, default=2000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    res = []
    for pr in a.pairs.split(','):
        d, N = map(int, pr.split('x'))
        g = torch.Generator().manual_seed(1000 * d + N)
        F0 = random_untf(d, N, generator=g)
        rec = {'d': d, 'N': N, 'welch': welch_bound(d, N), 'init': coherence(F0), 'gap_init': frame_gap(F0)}
        lrs = [1e-3, 3e-3, 1e-2, 3e-2]
        for method in ['isotropyadam', 'isotropyadam_naive', 'radam', 'radam_notransport', 'rsgd', 'projadam', 'altadam', 'oblique']:
            best = None
            for lr in lrs:
                t0 = time.time()
                try:
                    F = run_manifold(F0, method, lr if method != 'rsgd' else 3 * lr, a.T)
                except Exception as e:
                    print('fail', d, N, method, lr, e, flush=True)
                    continue
                raw = coherence(F)
                feas = feasibility(F)
                Fu = tyler_retract_newton(F)[0] if method in ('oblique', 'altadam') else F
                c = coherence(Fu)
                r = dict(lr=lr, coh=c, coh_raw=raw, feas=feas, time=time.time() - t0, gap=frame_gap(Fu))
                if best is None or c < best['coh']:
                    best = r
            rec[method] = best
            print(d, N, method, best, flush=True)
        best = None
        for lr in [1e-3, 3e-3, 1e-2]:
            for lam in [1.0, 10.0, 100.0]:
                t0 = time.time()
                F = run_penalty(F0, lr, a.T, lam)
                Fu = tyler_retract_newton(F)[0]
                c = coherence(Fu)
                r = dict(lr=lr, lam=lam, coh=c, coh_raw=coherence(F), feas=feasibility(F), time=time.time() - t0)
                if best is None or c < best['coh']:
                    best = r
        rec['penalty'] = best
        print(d, N, 'penalty', best, flush=True)
        t0 = time.time()
        Fu = run_apm(F0, a.T, d)
        rec['apm'] = dict(coh=coherence(Fu), time=time.time() - t0, gap=frame_gap(Fu))
        print(d, N, 'apm', rec['apm'], flush=True)
        res.append(rec)
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
