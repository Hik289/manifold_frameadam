import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
from isotropyadam.core import *
dev = 'cuda'
for dt in [torch.float32, torch.float64]:
    for N in [100, 1682]:
        d = 64
        P = torch.nn.Parameter(random_untf(d, N).float().to(dev))
        opt = FastIsotropyAdam([P], lr=1e-3, method='isotropyadam', dtype=dt)
        for _ in range(5):
            P.grad = torch.randn(d, N, device=dev); opt.step()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(50):
            P.grad = torch.randn(d, N, device=dev); opt.step()
        torch.cuda.synchronize()
        print(dt, N, '%.2f ms/step' % ((time.time() - t) / 50 * 1e3), feasibility(P.data.double().cpu()), flush=True)
