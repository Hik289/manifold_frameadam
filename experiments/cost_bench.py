"""Wall-clock time of one optimizer step on a frame parameter (CPU, one thread), for every method."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import torch
from isotropyadam.core import *
torch.set_num_threads(1)
out = []
for d, N in [(4, 10), (16, 48), (64, 100), (64, 400)]:
    F0 = random_untf(d, N, generator=torch.Generator().manual_seed(0))
    for name, make in [
        ('isotropyadam', lambda P: LeanIsotropyAdam([P], lr=1e-3, method='isotropyadam')),
        ('radam', lambda P: LeanIsotropyAdam([P], lr=1e-3, method='radam')),
        ('rsgd', lambda P: LeanIsotropyAdam([P], lr=1e-2, method='rsgd')),
        ('projadam', lambda P: LeanIsotropyAdam([P], lr=1e-3, method='projadam')),
        ('altadam', lambda P: FrameOptimizer([P], lr=1e-3, method='altadam')),
        ('oblique', lambda P: FrameOptimizer([P], lr=1e-3, method='oblique')),
        ('parseval', lambda P: FrameOptimizer([P], lr=1e-3, method='parseval')),
        ('adam', lambda P: torch.optim.Adam([P], lr=1e-3)),
    ]:
        P = torch.nn.Parameter(F0.clone())
        opt = make(P)
        g = torch.Generator().manual_seed(1)
        for _ in range(5):
            P.grad = torch.randn(d, N, generator=g, dtype=P.dtype); opt.step()
        reps = 60 if N <= 100 else 20
        t = time.perf_counter()
        for _ in range(reps):
            P.grad = torch.randn(d, N, generator=g, dtype=P.dtype); opt.step()
        ms = (time.perf_counter() - t) / reps * 1e3
        tight, nrm = feasibility(P.data.double())
        out.append(dict(d=d, N=N, method=name, ms=ms, tight=tight, norm=nrm))
        print(d, N, name, '%.2f ms' % ms, 'feas %.1e %.1e' % (tight, nrm), flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'cost_bench.json', 'w'), indent=1)
