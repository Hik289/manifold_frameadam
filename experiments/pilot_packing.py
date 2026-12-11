"""Pilot: design unit-norm tight frames with low coherence (Grassmannian frames) by different optimizers."""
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

def run_manifold(F0, method, lr, T, p):
    F = torch.nn.Parameter(F0.clone())
    opt = FrameOptimizer([F], lr=lr, method=method)
    for t in range(T):
        opt.zero_grad()
        lse_coh(F, p).backward()
        opt.step()
    return F.data

def run_penalty(F0, lr, T, p, lam):
    F = torch.nn.Parameter(F0.clone())
    opt = torch.optim.Adam([F], lr=lr)
    for t in range(T):
        opt.zero_grad()
        Fn = F / F.norm(dim=0, keepdim=True)
        (lse_coh(Fn, p) + lam * penalty(F)).backward()
        opt.step()
    return tyler_retract(F.data)[0]

def run_apm(F0, T, d):
    # Tropp, Dhillon, Heath, Strohmer (2005): alternate structural (unit diagonal, |offdiag|<=mu) and spectral projections
    N = F0.shape[1]; alpha = N / d
    G = F0.T @ F0
    mu = coherence(F0)
    mu_w = welch_bound(d, N)
    best = F0.clone(); bestc = coherence(F0)
    for t in range(T):
        mu_t = mu_w + (mu - mu_w) * (1 - t / T) ** 2
        H = G.clamp(-mu_t, mu_t)
        H.fill_diagonal_(1.0)
        w, V = torch.linalg.eigh(H)
        U = V[:, -d:]
        G = alpha * U @ U.T
        F = math.sqrt(alpha) * U.T
        Fu = tyler_retract(F)[0]
        c = coherence(Fu)
        if c < bestc:
            bestc, best = c, Fu
    return best

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=4)
    ap.add_argument('--N', type=int, default=10)
    ap.add_argument('--T', type=int, default=2000)
    ap.add_argument('--p', type=float, default=200.0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    d, N, T, p = a.d, a.N, a.T, a.p
    F0 = random_untf(d, N)
    res = {'d': d, 'N': N, 'welch': welch_bound(d, N), 'init': coherence(F0)}
    for method in ['isotropyadam', 'isotropyadam_naive', 'radam', 'rsgd', 'projadam', 'altadam', 'oblique']:
        best = None
        for lr in [1e-3, 3e-3, 1e-2, 3e-2]:
            t0 = time.time()
            F = run_manifold(F0, method, lr if method != 'rsgd' else lr * 3, T, p)
            if method in ('oblique', 'altadam'):
                Fu = tyler_retract(F)[0]
            else:
                Fu = F
            c = coherence(Fu)
            rec = dict(lr=lr, coh=c, coh_raw=coherence(F), feas=feasibility(F), time=time.time() - t0)
            if best is None or c < best['coh']:
                best = rec
        res[method] = best
        print(d, N, method, best, flush=True)
    best = None
    for lr in [1e-3, 3e-3, 1e-2]:
        for lam in [1.0, 10.0]:
            Fu = run_penalty(F0, lr, T, p, lam)
            c = coherence(Fu)
            if best is None or c < best['coh']:
                best = dict(lr=lr, lam=lam, coh=c)
    res['penalty'] = best; print(d, N, 'penalty', best, flush=True)
    Fu = run_apm(F0, T, d)
    res['apm'] = dict(coh=coherence(Fu)); print(d, N, 'apm', res['apm'], flush=True)
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
