"""Geometry of the set of unit-norm tight frames and the POISE optimizers on it.

A frame F in R^{d x N} (columns f_1..f_N, N >= d) is a unit-norm tight frame (UNTF) if
    ||f_i|| = 1 for every i   and   F F^T = (N/d) I_d.
All manifold computations are done in float64.
"""
import math
import torch

# ----------------------------------------------------------------------------------------------
# basic operations
# ----------------------------------------------------------------------------------------------

def sym(A):
    return 0.5 * (A + A.transpose(-1, -2))


def col_dots(A, B):
    return (A * B).sum(0)


def quad(F, S):
    """q_i = f_i^T S f_i for every column of F."""
    return (F * (S @ F)).sum(0)


def frame_op(F, S, alpha):
    """A_F(S) = alpha S - sum_i (f_i^T S f_i) f_i f_i^T  (self-adjoint, PSD on Sym(d), kernel contains I)."""
    return alpha * S - (F * quad(F, S)) @ F.T


def frame_op_w(F, S, winv, B):
    """Weighted operator for the metric sum_i w_i <x_i,y_i>: sym(S B) - sum_i (f_i^T S f_i / w_i) f_i f_i^T."""
    return sym(S @ B) - (F * (quad(F, S) * winv)) @ F.T


def tangent_rhs(F, Z):
    return sym(Z @ F.T) - (F * col_dots(F, Z)) @ F.T


def _tf(X):
    d = X.shape[0]
    return X - (torch.trace(X) / d) * torch.eye(d, dtype=X.dtype, device=X.device)


def cg_sym(apply, R, S0=None, tol=1e-11, maxiter=2000):
    """Conjugate gradients for apply(S)=R on trace-free symmetric matrices (apply is SPD there)."""
    R = _tf(R)
    S = torch.zeros_like(R) if S0 is None else _tf(S0)
    r = R - _tf(apply(S))
    p = r.clone()
    rr = (r * r).sum()
    nR = (R * R).sum().sqrt()
    if nR == 0:
        return S, 0
    it = 0
    while it < maxiter and rr.sqrt() > tol * nR:
        Ap = _tf(apply(p))
        a = rr / (p * Ap).sum()
        S = S + a * p
        r = r - a * Ap
        rr_new = (r * r).sum()
        p = r + (rr_new / rr) * p
        rr = rr_new
        it += 1
    return S, it


# ----------------------------------------------------------------------------------------------
# the UNTF manifold
# ----------------------------------------------------------------------------------------------

def alpha_of(F):
    d, N = F.shape
    return N / d


DENSE_MAX_N = 300


def solve_frame_op(F, R, S0=None, tol=1e-11):
    """Solve A_F(S) = R on trace-free symmetric matrices.

    For N <= DENSE_MAX_N use the frame Laplacian: L_F lam = Phi_F(R), S = (R + Phi_F^*(lam))/alpha (exact, dense);
    otherwise conjugate gradients on Sym_d."""
    d, N = F.shape
    alpha = N / d
    if N <= DENSE_MAX_N:
        G = F.T @ F
        L = alpha * torch.eye(N, dtype=F.dtype, device=F.device) - G * G
        b = quad(F, R)
        lam = torch.linalg.solve(L + torch.ones_like(L) / N, b)
        S = (R + (F * lam) @ F.T) / alpha
        return _tf(S), 0
    return cg_sym(lambda X: frame_op(F, X, alpha), R, S0, tol)


def proj(F, Z, S0=None, tol=1e-11):
    """Orthogonal (Frobenius) projection of Z onto T_F M. Returns (P_F Z, S, cg iterations)."""
    R = tangent_rhs(F, Z)
    S, it = solve_frame_op(F, R, S0, tol)
    lam = col_dots(F, Z) - quad(F, S)
    return Z - F * lam - S @ F, S, it


def proj_w(F, Z, w, S0=None, tol=1e-11):
    """Projection onto T_F M that is orthogonal for the metric sum_i w_i <x_i, y_i> (w > 0)."""
    winv = 1.0 / w
    B = (F * winv) @ F.T
    R = tangent_rhs(F, Z)
    S, it = cg_sym(lambda X: frame_op_w(F, X, winv, B), R, S0, tol)
    lam = w * col_dots(F, Z) - quad(F, S)
    return Z - (F * lam + S @ F) * winv, S, it


def tyler_retract(G, Q0=None, tol=1e-12, maxiter=5000):
    """Radial isotropic position of the columns of G (Tyler / Forster scaling).

    Returns F = normalize(Q^{1/2} G) with Q the Tyler fixed point Q = alpha (sum g g^T / g^T Q g)^{-1};
    F is a UNTF. Also returns Q (for warm starts) and the number of iterations.
    """
    d, N = G.shape
    alpha = N / d
    Q = torch.eye(d, dtype=G.dtype, device=G.device) if Q0 is None else Q0.clone()
    k = 0
    for k in range(1, maxiter + 1):
        q = quad(G, Q)
        M = (G / q) @ G.T
        Qn = sym(torch.linalg.solve(M, torch.eye(d, dtype=G.dtype, device=G.device))) * alpha
        Qn = Qn * (d / torch.trace(Qn))
        diff = (Qn - Q).norm() / Q.norm()
        Q = Qn
        if diff < tol:
            break
    w, V = torch.linalg.eigh(Q)
    P = (V * w.clamp_min(0).sqrt()) @ V.T
    F = P @ G
    F = F / F.norm(dim=0, keepdim=True)
    return F, Q, k


def tyler_retract_newton(G, Q0=None, tol=1e-12, maxiter=50):
    """Same fixed point as tyler_retract, found by Newton steps whose Jacobian is the frame operator A_F.

    With P = Q^{1/2} and F = normalize(P G), the Tyler residual is alpha (F F^T)^{-1} - I; the correction
    E solves A_F(E) = alpha * tracefree(alpha (F F^T)^{-1} - I) and Q <- P (I + E) P."""
    d, N = G.shape
    alpha = N / d
    I = torch.eye(d, dtype=G.dtype, device=G.device)
    Q = I.clone() if Q0 is None else Q0.clone()
    k = 0
    for k in range(1, maxiter + 1):
        w, V = torch.linalg.eigh(Q)
        P = (V * w.clamp_min(0).sqrt()) @ V.T
        F = P @ G
        F = F / F.norm(dim=0, keepdim=True)
        res = sym(alpha * torch.linalg.solve(F @ F.T, I) - I)
        if res.norm() < tol:
            break
        E, _ = solve_frame_op(F, alpha * _tf(res))
        Q = sym(P @ (I + E) @ P)
        Q = Q * (d / torch.trace(Q))
    return F, Q, k


def alt_scale(G, iters=1):
    """K rounds of alternating projections: closest tight frame (polar) then column normalization."""
    d, N = G.shape
    alpha = N / d
    F = G
    for _ in range(iters):
        w, V = torch.linalg.eigh(F @ F.T)
        F = math.sqrt(alpha) * ((V * w.clamp_min(1e-300).rsqrt()) @ V.T) @ F
        F = F / F.norm(dim=0, keepdim=True)
    return F


def feasibility(F):
    d, N = F.shape
    alpha = N / d
    tight = (F @ F.T - alpha * torch.eye(d, dtype=F.dtype, device=F.device)).norm().item()
    norms = (F.norm(dim=0) - 1).abs().max().item()
    return tight, norms


def frame_gap(F):
    """gamma(F) = alpha - lambda_2(G o G): algebraic connectivity of the frame graph with weights <f_i,f_j>^2.

    Equals the smallest eigenvalue of A_F on trace-free symmetric matrices."""
    alpha = alpha_of(F)
    G = F.T @ F
    ev = torch.linalg.eigvalsh(G * G)
    return (alpha - ev[-2]).item()


def coherence(F):
    Fn = F / F.norm(dim=0, keepdim=True)
    G = (Fn.T @ Fn).abs()
    G.fill_diagonal_(0)
    return G.max().item()


def welch_bound(d, N):
    return math.sqrt((N - d) / (d * (N - 1))) if N > d else 0.0


def random_untf(d, N, generator=None, dtype=torch.float64):
    G = torch.randn(d, N, generator=generator, dtype=dtype)
    F, _, _ = tyler_retract(G)
    return F


def harmonic_untf(d, N, dtype=torch.float64):
    """Real harmonic frame (rows of the DFT, real/imag parts) -- a classical UNTF (d even or odd)."""
    rows = []
    k = 1
    if d % 2 == 1:
        rows.append(torch.ones(N, dtype=dtype))
    while len(rows) < d:
        t = torch.arange(N, dtype=dtype) * 2 * math.pi * k / N
        rows.append(math.sqrt(2) * torch.cos(t))
        rows.append(math.sqrt(2) * torch.sin(t))
        k += 1
    F = torch.stack(rows[:d]) / math.sqrt(d)
    return F


# ----------------------------------------------------------------------------------------------
# relaxations used as baselines
# ----------------------------------------------------------------------------------------------

def proj_oblique(F, Z):
    return Z - F * col_dots(F, Z)


def retract_oblique(G):
    return G / G.norm(dim=0, keepdim=True)


def proj_parseval(F, Z):
    """Scaled Stiefel {F F^T = alpha I}: tangent = {X: sym(X F^T) = 0}."""
    alpha = alpha_of(F)
    return Z - sym(Z @ F.T) @ F / alpha


def retract_parseval(G):
    d, N = G.shape
    alpha = N / d
    w, V = torch.linalg.eigh(G @ G.T)
    return math.sqrt(alpha) * ((V * w.rsqrt()) @ V.T) @ G


# The experiment scripts and job lists select POISE by its working name 'isotropyadam'; both names are accepted.
_LEGACY_METHODS = {'isotropyadam': 'poise', 'isotropyadam_naive': 'poise_naive', 'frameadam': 'poise'}


def canonical_method(method):
    """Map a method name, including the working names used in the experiments, to its canonical name."""
    return _LEGACY_METHODS.get(method, method)


# ----------------------------------------------------------------------------------------------
# optimizers for frame parameters (shape d x N); all other parameters go to a plain optimizer
# ----------------------------------------------------------------------------------------------

class FrameOptimizer(torch.optim.Optimizer):
    """Optimizer for frame-constrained matrices.

    method:
      'poise'  : Riemannian Adam on the UNTF manifold, projected momentum, per-column second moment,
                     metric-consistent projection of the preconditioned direction, Tyler retraction  (ours)
      'poise_naive' : same but Frobenius projection of the column-scaled momentum
      'radam'      : Riemannian Adam with a scalar second moment (Becigneul-Ganea style) on the UNTF manifold
      'radam_notransport' : radam without momentum transport (momentum kept in ambient space, projected at use)
      'rsgd'       : Riemannian SGD with (projected) heavy-ball momentum on the UNTF manifold
      'projadam'   : Euclidean Adam step on the entries, then Tyler retraction onto the manifold
      'altadam'    : Euclidean Adam step, then one round of alternating projections (polar + normalize)
      'oblique'    : Riemannian Adam on the product of spheres (unit columns only; per-column second moment)
      'parseval'   : Riemannian Adam on the scaled Stiefel manifold (tightness only; scalar second moment)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, method='poise', momentum=0.9,
                 weight_decay=0.0, cg_tol=1e-10, tyler_tol=1e-11):
        defaults = dict(lr=lr, betas=betas, eps=eps, method=canonical_method(method), momentum=momentum, weight_decay=weight_decay,
                        cg_tol=cg_tol, tyler_tol=tyler_tol)
        super().__init__(params, defaults)
        self.stats = {'cg_iters': 0, 'tyler_iters': 0, 'steps': 0}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps, method = group['lr'], group['betas'], group['eps'], canonical_method(group['method'])
            for p in group['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                F = p.data.detach().to('cpu', torch.float64)   # manifold computations on the CPU in float64
                E = p.grad.detach().to('cpu', torch.float64)   # Euclidean gradient
                d, N = F.shape
                if not st:
                    st['t'] = 0
                    st['m'] = torch.zeros_like(F)
                    st['v'] = torch.zeros(N, dtype=F.dtype, device=F.device) if method in ('poise', 'poise_naive', 'oblique') else (
                        torch.zeros_like(F) if method in ('projadam', 'altadam') else torch.zeros((), dtype=F.dtype, device=F.device))
                    st['S'] = None
                    st['Q'] = None
                st['t'] += 1
                t = st['t']
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                if method in ('projadam', 'altadam'):
                    m, v = st['m'], st['v']
                    m.mul_(b1).add_(E, alpha=1 - b1)
                    v.mul_(b2).addcmul_(E, E, value=1 - b2)
                    G = F - lr * (m / bc1) / ((v / bc2).sqrt() + eps)
                    if method == 'projadam':
                        Fn, st['Q'], k = tyler_retract_newton(G, None, tol=group['tyler_tol'])
                        self.stats['tyler_iters'] += k
                    else:
                        Fn = alt_scale(G, 1)
                    p.data.copy_(Fn.to(p.device, p.dtype))
                    continue
                if method == 'oblique':
                    g = proj_oblique(F, E)
                    m = proj_oblique(F, st['m'])
                    m = b1 * m + (1 - b1) * g
                    st['m'] = m
                    st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum(0) / d
                    u = proj_oblique(F, (m / bc1) / ((st['v'] / bc2).sqrt() + eps))
                    p.data.copy_(retract_oblique(F - lr * u).to(p.device, p.dtype))
                    continue
                if method == 'parseval':
                    g = proj_parseval(F, E)
                    m = proj_parseval(F, st['m'])
                    m = b1 * m + (1 - b1) * g
                    st['m'] = m
                    st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum() / (d * N)
                    u = (m / bc1) / ((st['v'] / bc2).sqrt() + eps)
                    p.data.copy_(retract_parseval(F - lr * u).to(p.device, p.dtype))
                    continue
                # ---- methods on the UNTF manifold
                g, S, it = proj(F, E, st['S'], tol=group['cg_tol'])
                st['S'] = S
                self.stats['cg_iters'] += it
                if method == 'rsgd':
                    m = proj(F, st['m'], None, tol=group['cg_tol'])[0] if t > 1 else st['m']
                    m = group['momentum'] * m + g
                    st['m'] = m
                    u = m
                else:
                    if method == 'radam_notransport':
                        m = b1 * st['m'] + (1 - b1) * g
                        st['m'] = m
                        mt = proj(F, m, None, tol=group['cg_tol'])[0]
                    else:
                        m = proj(F, st['m'], None, tol=group['cg_tol'])[0] if t > 1 else st['m']
                        m = b1 * m + (1 - b1) * g
                        st['m'] = m
                        mt = m
                    if method in ('radam', 'radam_notransport'):
                        st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum() / (d * N)
                        u = (mt / bc1) / ((st['v'] / bc2).sqrt() + eps)
                    else:
                        st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum(0) / d
                        w = (st['v'] / bc2).sqrt() + eps
                        if method == 'poise':
                            u, _, it2 = proj_w(F, (mt / bc1) / w, w, None, tol=group['cg_tol'])
                        else:
                            u, _, it2 = proj(F, (mt / bc1) / w, None, tol=group['cg_tol'])
                        self.stats['cg_iters'] += it2
                Fn, Q, k = tyler_retract_newton(F - lr * u, None, tol=group['tyler_tol'])
                st['Q'] = None  # the fixed point at the new frame is Q = I; warm start from identity
                self.stats['tyler_iters'] += k
                p.data.copy_(Fn.to(p.device, p.dtype))
            self.stats['steps'] += 1
        return loss


def penalty(F):
    """Smooth infeasibility penalty for the penalty baseline: ||F F^T - alpha I||^2 + sum (||f_i||^2-1)^2."""
    d, N = F.shape
    alpha = N / d
    T = F @ F.T - alpha * torch.eye(d, dtype=F.dtype, device=F.device)
    n = (F * F).sum(0) - 1
    return (T * T).sum() + (n * n).sum()


# ----------------------------------------------------------------------------------------------
# synchronization-free GPU path (dense frame-Laplacian solves, fixed iteration counts)
# ----------------------------------------------------------------------------------------------

def sqrt_ns(Q, iters=8):
    """Q^{1/2} by the coupled Newton-Schulz iteration (valid for ||I - Q|| < 1; Q is near I here)."""
    d = Q.shape[0]
    I = torch.eye(d, dtype=Q.dtype, device=Q.device)
    c = Q.norm()
    Y, Z = Q / c, I.clone()
    for _ in range(iters):
        T = 0.5 * (3.0 * I - Z @ Y)
        Y, Z = Y @ T, T @ Z
    return Y * c.sqrt()


def cg_fixed(F, R, iters=20):
    """Conjugate gradients for A_F(S)=R on trace-free symmetric matrices with a fixed iteration count
    (no host synchronization; used for large N)."""
    d, N = F.shape
    alpha = N / d
    R = _tf(R)
    S = torch.zeros_like(R)
    r = R.clone()
    p = r.clone()
    rr = (r * r).sum()
    floor = rr * (1e-26 if R.dtype == torch.float64 else 1e-10) + torch.finfo(R.dtype).tiny
    zero = torch.zeros((), dtype=R.dtype, device=R.device)
    for _ in range(iters):
        Ap = _tf(frame_op(F, p, alpha))
        live = rr > floor
        pAp = (p * Ap).sum()
        a = torch.where(live, rr / torch.where(live, pAp, torch.ones_like(pAp)), zero)
        S = S + a * p
        r = r - a * Ap
        rr_new = (r * r).sum()
        beta = torch.where(live, rr_new / torch.where(live, rr, torch.ones_like(rr)), zero)
        p = r + beta * p
        rr = torch.where(live, rr_new, rr)
    return S


def solve_frame_op_nosync(F, R, cg_iters=20):
    d, N = F.shape
    alpha = N / d
    if N <= DENSE_MAX_N:
        G = F.T @ F
        L = alpha * torch.eye(N, dtype=F.dtype, device=F.device) - G * G + 1.0 / N
        lam = torch.linalg.solve(L, quad(F, R))
        return _tf((R + (F * lam) @ F.T) / alpha)
    return cg_fixed(F, R, cg_iters)


def proj_dense(F, Z, cg_iters=20):
    """Frobenius projection onto T_F M without host synchronization (dense frame-Laplacian solve for small N,
    fixed-iteration conjugate gradients for large N)."""
    R = tangent_rhs(F, Z)
    S = solve_frame_op_nosync(F, R, cg_iters)
    lam = col_dots(F, Z) - quad(F, S)
    return Z - F * lam - S @ F


def tyler_newton_fixed(G, iters=3, ns_iters=8):
    """Newton-Tyler retraction with a fixed number of Newton steps and Newton-Schulz square roots."""
    d, N = G.shape
    alpha = N / d
    I = torch.eye(d, dtype=G.dtype, device=G.device)
    F = G / G.norm(dim=0, keepdim=True)
    Q = I.clone()
    for _ in range(iters):
        P = sqrt_ns(Q, ns_iters)
        F = P @ G
        F = F / F.norm(dim=0, keepdim=True)
        res = sym(alpha * torch.linalg.solve(F @ F.T, I) - I)
        res = res - (torch.trace(res) / d) * I
        E = solve_frame_op_nosync(F, alpha * res)
        Q = sym(P @ (I + E) @ P)
        Q = Q * (d / torch.trace(Q))
    P = sqrt_ns(Q, ns_iters)
    F = P @ G
    return F / F.norm(dim=0, keepdim=True)


class FastPOISE(torch.optim.Optimizer):
    """GPU-friendly POISE (naive projection of the column-scaled momentum) and its scalar / SGD variants.

    method: 'poise' (per-column second moment), 'radam' (scalar second moment), 'rsgd' (heavy ball),
            'projadam' (Euclidean Adam step, then Newton-Tyler retraction)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, method='poise', momentum=0.9,
                 newton_iters=3, dtype=torch.float64):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, method=canonical_method(method), momentum=momentum,
                                      newton_iters=newton_iters, dtype=dtype))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, method, dt = group['lr'], group['betas'], group['eps'], canonical_method(group['method']), group['dtype']
            for p in group['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                F = p.data.to(dt)
                E = p.grad.to(dt)
                d, N = F.shape
                if not st:
                    st['t'] = 0
                    st['m'] = torch.zeros_like(F)
                    st['v'] = torch.zeros(N, dtype=dt, device=F.device) if method == 'poise' else (
                        torch.zeros_like(F) if method == 'projadam' else torch.zeros((), dtype=dt, device=F.device))
                st['t'] += 1
                t = st['t']
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                if method == 'projadam':
                    st['m'].mul_(b1).add_(E, alpha=1 - b1)
                    st['v'].mul_(b2).addcmul_(E, E, value=1 - b2)
                    G = F - lr * (st['m'] / bc1) / ((st['v'] / bc2).sqrt() + eps)
                else:
                    g = proj_dense(F, E)
                    m = proj_dense(F, st['m']) if t > 1 else st['m']
                    if method == 'rsgd':
                        m = group['momentum'] * m + g
                        u = m
                    else:
                        m = b1 * m + (1 - b1) * g
                        if method == 'poise':
                            st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum(0) / d
                            u = proj_dense(F, (m / bc1) / ((st['v'] / bc2).sqrt() + eps))
                        else:
                            st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum() / (d * N)
                            u = (m / bc1) / ((st['v'] / bc2).sqrt() + eps)
                    st['m'] = m
                    G = F - lr * u
                p.data.copy_(tyler_newton_fixed(G, group['newton_iters']).to(p.dtype))


# ----------------------------------------------------------------------------------------------
# factorize-once projector and a lean POISE step (CPU, float64)
# ----------------------------------------------------------------------------------------------

class Projector:
    """All tangent projections at one frame F share the frame Laplacian; factorize it once."""

    def __init__(self, F):
        self.F = F
        d, N = F.shape
        self.d, self.N, self.alpha = d, N, N / d
        self.dense = N <= DENSE_MAX_N
        if self.dense:
            G = F.T @ F
            L = self.alpha * torch.eye(N, dtype=F.dtype, device=F.device) - G * G + 1.0 / N
            self.lu = torch.linalg.lu_factor(L)

    def __call__(self, *Zs):
        F, alpha = self.F, self.alpha
        Rs = [tangent_rhs(F, Z) for Z in Zs]
        if self.dense:
            B = torch.stack([quad(F, R) for R in Rs], 1)
            Lam = torch.linalg.lu_solve(*self.lu, B)
            Ss = [_tf((R + (F * Lam[:, k]) @ F.T) / alpha) for k, R in enumerate(Rs)]
        else:
            Ss = [cg_sym(lambda X: frame_op(F, X, alpha), R, None, 1e-11)[0] for R in Rs]
        out = [Z - F * (col_dots(F, Z) - quad(F, S)) - S @ F for Z, S in zip(Zs, Ss)]
        return out if len(out) > 1 else out[0]


def tyler_newton_lean(G, iters=2, tol=1e-12):
    """Newton-Tyler retraction (eigh square roots, factorized frame-Laplacian solves); exits early when converged."""
    d, N = G.shape
    alpha = N / d
    I = torch.eye(d, dtype=G.dtype, device=G.device)
    P = I
    F = G / G.norm(dim=0, keepdim=True)
    for k in range(iters + 3):
        S = F @ F.T
        res = sym(alpha * torch.linalg.solve(S, I) - I)
        res = res - (torch.trace(res) / d) * I
        if k >= iters and res.norm() < tol:
            break
        E = solve_frame_op(F, alpha * res)[0]
        w, V = torch.linalg.eigh(I + E)
        T = (V * w.clamp_min(1e-12).sqrt()) @ V.T
        F = T @ F
        F = F / F.norm(dim=0, keepdim=True)
    return F


class LeanPOISE(torch.optim.Optimizer):
    """CPU float64 implementation used in the experiments.

    method: 'poise' (ours: transported momentum, per-column second moment, projected column-scaled direction),
            'radam' (scalar second moment), 'rsgd' (heavy-ball momentum), 'projadam' (Euclidean Adam, then retraction)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, method='poise', momentum=0.9):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, method=canonical_method(method), momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, method = group['lr'], group['betas'], group['eps'], canonical_method(group['method'])
            for p in group['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                F = p.data.detach().to('cpu', torch.float64)
                E = p.grad.detach().to('cpu', torch.float64)
                d, N = F.shape
                if not st:
                    st['t'] = 0
                    st['m'] = torch.zeros_like(F)
                    st['v'] = torch.zeros(N, dtype=F.dtype) if method == 'poise' else (
                        torch.zeros_like(F) if method == 'projadam' else torch.zeros((), dtype=F.dtype))
                st['t'] += 1
                t = st['t']
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                if method == 'projadam':
                    st['m'].mul_(b1).add_(E, alpha=1 - b1)
                    st['v'].mul_(b2).addcmul_(E, E, value=1 - b2)
                    Gn = F - lr * (st['m'] / bc1) / ((st['v'] / bc2).sqrt() + eps)
                else:
                    Pj = Projector(F)
                    g, mt = Pj(E, st['m'])
                    if method == 'rsgd':
                        m = group['momentum'] * mt + g
                        u = m
                    else:
                        m = b1 * mt + (1 - b1) * g
                        if method == 'poise':
                            st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum(0) / d
                            u = Pj((m / bc1) / ((st['v'] / bc2).sqrt() + eps))
                        else:
                            st['v'] = b2 * st['v'] + (1 - b2) * (g * g).sum() / (d * N)
                            u = (m / bc1) / ((st['v'] / bc2).sqrt() + eps)
                    st['m'] = m
                    Gn = F - lr * u
                p.data.copy_(tyler_retract_newton(Gn, tol=1e-12)[0].to(p.device, p.dtype))


def design_frame(d, N, iters=2000, lr=3e-3, generator=None, p0=20.0, p1=2000.0):
    """A low-coherence unit-norm tight frame (Grassmannian-type) computed with POISE on the annealed
    log-sum-exp of the squared inner products."""
    F0 = random_untf(d, N, generator=generator)
    F = torch.nn.Parameter(F0.clone())
    opt = LeanPOISE([F], lr=lr, method='poise')
    iu = torch.triu_indices(N, N, 1)
    for t in range(iters):
        p = p0 * (p1 / p0) ** (t / max(1, iters - 1))
        G = F.T @ F
        loss = torch.logsumexp(p * G[iu[0], iu[1]] ** 2, 0) / p
        opt.zero_grad(); loss.backward(); opt.step()
    return F.data.clone()
