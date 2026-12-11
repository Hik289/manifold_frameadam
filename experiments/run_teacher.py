"""Imbalanced teacher: classes with means at the vectors of a planted unit-norm tight frame F*, long-tailed
class sizes. A unit-norm tight frame head is fitted by softmax cross-entropy with different optimizers on
the same manifold. We track the test accuracy of the rarest classes and the alignment of each learned class
vector with its teacher vector.

With --drift w > 0 the input space rotates during training: at time t (in epochs) every training and test
input is x(t) = R(t) x(0) with R(t) = exp(w t A), A a fixed skew-symmetric matrix of unit spectral norm, so the
teacher frame R(t) F* stays on the manifold and the head has to track it.

With --drift_tail 1 only the inputs of the rarest quarter of the classes rotate, x(t) = R(t) x(0) for those
classes, while the frequent classes stay fixed: the rare class vectors must move on their own, from their
few examples."""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn.functional as Fnn
from isotropyadam.core import FrameOptimizer, FastIsotropyAdam, LeanIsotropyAdam, random_untf, feasibility, penalty, coherence, tyler_retract_newton


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--K', type=int, default=48)
    ap.add_argument('--imb', type=float, default=100)
    ap.add_argument('--nmax', type=int, default=500)
    ap.add_argument('--noise', type=float, default=0.6)
    ap.add_argument('--method', default='isotropyadam')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--scale', type=float, default=8.0)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu')            # accepted for the job queue; the run is on the CPU
    ap.add_argument('--drift', type=float, default=0.0)   # rotation angle per epoch (radians, unit spectral norm)
    ap.add_argument('--drift_tail', type=int, default=0)  # 1: rotate only the inputs of the rarest K//4 classes
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(0)
    d, K = a.d, a.K
    Fstar = random_untf(d, K, generator=g)
    counts = [max(2, int(a.nmax * (1.0 / a.imb) ** (k / (K - 1)))) for k in range(K)]
    def sample(cnts):
        X, Y = [], []
        for k, c in enumerate(cnts):
            X.append(Fstar[:, k][None, :] + a.noise * torch.randn(c, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            Y += [k] * c
        X = torch.cat(X); X = X / X.norm(dim=1, keepdim=True)
        return X.float(), torch.tensor(Y)
    Xtr, Ytr = sample(counts)
    Xte, Yte = sample([200] * K)
    F0 = random_untf(d, K, generator=g)
    if a.drift > 0:
        ga = torch.Generator().manual_seed(3)
        B = torch.randn(d, d, generator=ga, dtype=torch.float64)
        A = (B - B.T) / 2
        A = A / torch.linalg.matrix_norm(A, ord=2)
    rot = lambda t: torch.linalg.matrix_exp(a.drift * t * A) if a.drift > 0 else None
    Fp = torch.nn.Parameter(F0.float().clone())
    if a.method in ('penalty', 'adam'):
        opt = torch.optim.Adam([Fp], lr=a.lr)
    elif a.method in ('isotropyadam', 'radam', 'rsgd', 'projadam'):
        opt = LeanIsotropyAdam([Fp], lr=a.lr, method=a.method)
    elif a.method == 'isotropyadam_w':   # metric-consistent variant: weighted projection of the scaled momentum
        opt = FrameOptimizer([Fp], lr=a.lr, method='isotropyadam')
    else:
        opt = FrameOptimizer([Fp], lr=a.lr, method=a.method)
    n = len(Ytr)
    steps = math.ceil(n / a.bs)
    log = []
    t0 = time.time()
    gg = torch.Generator().manual_seed(1)
    tail = list(range(K - K // 4, K))
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, generator=gg)
        for i in range(steps):
            j = perm[i * a.bs:(i + 1) * a.bs]
            Xb = Xtr[j]
            if a.drift > 0:
                Rb = rot(ep - 1 + i / steps).T.float()
                if a.drift_tail:
                    Xb = Xb.clone()
                    mb = Ytr[j] >= K - K // 4
                    Xb[mb] = Xb[mb] @ Rb
                else:
                    Xb = Xb @ Rb
            loss = Fnn.cross_entropy(a.scale * Xb @ Fp, Ytr[j])
            if a.method == 'penalty':
                loss = loss + a.lam * penalty(Fp)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % a.eval_every == 0 or ep == a.epochs or ep in (1, 2, 5, 10):
            with torch.no_grad():
                F = Fp.detach().double()
                Fe = tyler_retract_newton(F)[0] if a.method == 'penalty' else F
                Rt = rot(ep) if a.drift > 0 else torch.eye(d, dtype=torch.float64)
                if a.drift_tail:
                    Xt = Xte.double().clone()
                    mt = Yte >= K - K // 4
                    Xt[mt] = Xt[mt] @ Rt.T
                    pred = (Xt @ Fe).argmax(1)
                else:
                    pred = (Xte.double() @ Rt.T @ Fe).argmax(1)
                acc = (pred == Yte).double()
                per = torch.stack([acc[Yte == k].mean() for k in range(K)])
                if a.drift_tail:
                    Ft = Fstar.clone()
                    Ft[:, tail] = Rt @ Fstar[:, tail]
                else:
                    Ft = Rt @ Fstar
                cosk = (Fe * Ft).sum(0) / (Fe.norm(dim=0) * Ft.norm(dim=0))
            rec = dict(epoch=ep, acc=acc.mean().item(), tail_acc=per[tail].mean().item(), head_acc=per[:K // 4].mean().item(),
                       align=cosk.mean().item(), tail_align=cosk[tail].mean().item(), loss=loss.item(), feas=feasibility(F), time=time.time() - t0)
            log.append(rec)
    json.dump(dict(args=vars(a), counts=counts, log=log), open(a.out, 'w'), indent=1)
    print(json.dumps(log[-1]))


if __name__ == '__main__':
    main()
