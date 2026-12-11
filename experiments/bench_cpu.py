import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
from isotropyadam.core import *
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
for N in [100, 1682]:
    d = 64
    for cls, kw in [(FastIsotropyAdam, dict(dtype=torch.float64)), (FastIsotropyAdam, dict(dtype=torch.float32)), (FrameOptimizer, dict(method='isotropyadam_naive'))]:
        P = torch.nn.Parameter(random_untf(d, N).float())
        opt = cls([P], lr=1e-3, **kw)
        for _ in range(3):
            P.grad = torch.randn(d, N); opt.step()
        t = time.time()
        for _ in range(20):
            P.grad = torch.randn(d, N); opt.step()
        print(cls.__name__, kw, N, '%.2f ms/step' % ((time.time() - t) / 20 * 1e3), feasibility(P.data.double()), flush=True)
