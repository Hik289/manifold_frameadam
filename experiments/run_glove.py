"""Word embeddings with balanced tables (GloVe objective on text8).

score(i, j) = <w_i, c_j> + b_i + b'_j                       (free tables: AdaGrad as in GloVe, or Adam)
score(i, j) = s <f_i, g_j> + b_i + b'_j,  F, G constrained  (oblique, parseval, penalty, UNTF methods)
loss = mean over co-occurrence entries of  weight(x_ij) (score - log x_ij)^2,  weight(x) = min(1, (x/x_max)^0.75).

Word frequencies follow Zipf's law, so the gradient columns of rare words are orders of magnitude smaller than
those of frequent words. Evaluation: Spearman correlation (x100) between cosine similarities of w+c and human
scores on word-similarity benchmarks (dev sets for model selection, test sets reported), and the accuracy of
3CosAdd on the semantic and syntactic analogies (search restricted to the 30k most frequent words)."""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
from isotropyadam.core import FastIsotropyAdam, random_untf, penalty
from run_vq import ObliqueAdam, ParsevalAdam

WS = os.environ.get('WORDSIM', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'wordsim'))
DEV = ['EN-MTurk-287', 'EN-RG-65', 'EN-MC-30', 'EN-YP-130', 'EN-VERB-143']
TEST = ['EN-WS-353-ALL', 'EN-SIMLEX-999', 'EN-MEN-TR-3k', 'EN-RW-STANFORD', 'EN-MTurk-771', 'EN-SimVerb-3500']
UNTF_OPT = ('isotropyadam', 'radam', 'rsgd', 'projadam')


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64); rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))


class Bench:
    def __init__(self, vocab, dev):
        self.w2i = {w: i for i, w in enumerate(vocab)}
        self.sets = {}
        for name in DEV + TEST:
            pairs = []
            for line in open(os.path.join(WS, name + '.txt'), encoding='utf8', errors='ignore'):
                p = line.strip().split()
                if len(p) < 3:
                    continue
                a, b = p[0].lower(), p[1].lower()
                try:
                    s = float(p[2])
                except ValueError:
                    continue
                total = 1
                if a in self.w2i and b in self.w2i:
                    pairs.append((self.w2i[a], self.w2i[b], s))
                self.sets.setdefault(name + '#n', 0)
                self.sets[name + '#n'] += total
            self.sets[name] = (torch.tensor([p[0] for p in pairs], device=dev), torch.tensor([p[1] for p in pairs], device=dev),
                               np.array([p[2] for p in pairs]))
        # analogies
        qs, sec = [], None
        self.an = {'semantic': [], 'syntactic': []}
        for line in open(os.path.join(WS, 'questions-words.txt')):
            if line.startswith(':'):
                sec = 'syntactic' if line.split()[1].startswith('gram') else 'semantic'
                continue
            ws = line.lower().split()
            self.an[sec].append(ws)
        self.topk = 30000
        for sec in ('semantic', 'syntactic'):
            qq = [[self.w2i[w] for w in q] for q in self.an[sec] if all(w in self.w2i and self.w2i[w] < self.topk for w in q)]
            self.an[sec + '#n'] = len(self.an[sec])
            self.an[sec] = torch.tensor(qq, device=dev) if qq else torch.zeros(0, 4, dtype=torch.long, device=dev)

    @torch.no_grad()
    def __call__(self, E):
        E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-12)
        out = {}
        for name in DEV + TEST:
            a, b, s = self.sets[name]
            sim = (E[a] * E[b]).sum(1).cpu().numpy()
            out[name] = 100 * spearman(sim, s) if len(s) > 2 else float('nan')
            out[name + '_cov'] = len(s) / max(1, self.sets[name + '#n'])
        out['dev'] = float(np.mean([out[n] for n in DEV]))
        out['test'] = float(np.mean([out[n] for n in TEST]))
        Et = E[:self.topk]
        tot_c = tot_n = 0
        for sec in ('semantic', 'syntactic'):
            q = self.an[sec]
            c = 0
            for s0 in range(0, len(q), 1024):
                qq = q[s0:s0 + 1024]
                t = Et[qq[:, 1]] - Et[qq[:, 0]] + Et[qq[:, 2]]
                sc = t @ Et.T
                sc.scatter_(1, qq[:, :3], -1e9)
                c += (sc.argmax(1) == qq[:, 3]).sum().item()
            out['an_' + sec] = 100 * c / max(1, len(q))
            out['an_' + sec + '_cov'] = len(q) / max(1, self.an[sec + '#n'])
            tot_c += c; tot_n += len(q)
        out['analogy'] = 100 * tot_c / max(1, tot_n)
        return out


def abtt(E, D=2):
    """All-but-the-top post-processing (Mu and Viswanath, 2018): remove the mean and the top D principal directions."""
    E = E - E.mean(0, keepdim=True)
    U, S, Vh = torch.linalg.svd(E.double(), full_matrices=False)
    P = Vh[:D].to(E.dtype)
    return E - (E @ P.T) @ P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'text8', 'cooc_m10_w8.npz'))
    ap.add_argument('--method', default='isotropyadam')
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-3)       # tables
    ap.add_argument('--blr', type=float, default=1e-2)      # biases and scale (Adam; AdaGrad for 'adagrad')
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=2097152)     # entries per optimizer step
    ap.add_argument('--chunk', type=int, default=262144)   # entries per forward/backward pass (gradient accumulation)
    ap.add_argument('--xmax', type=float, default=100.0)
    ap.add_argument('--s0', type=float, default=4.0)
    ap.add_argument('--lam', type=float, default=1e-3)
    ap.add_argument('--fdtype', default='float32')
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--save_emb', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = a.device
    z = np.load(a.data)
    # entries shuffled once (int32 indices); every epoch visits chunk-sized blocks in a fresh random order
    g0 = torch.Generator().manual_seed(2)
    sh = torch.randperm(len(z['x']), generator=g0)
    I = torch.from_numpy(z['i'])[sh].to(dev); J = torch.from_numpy(z['j'])[sh].to(dev)
    X = torch.from_numpy(z['x'])[sh].to(dev)
    del sh
    vocab = list(z['vocab']); V = len(vocab); nnz = X.shape[0]
    bench = Bench(vocab, dev)
    gen = torch.Generator().manual_seed(0)
    d = a.d
    free = a.method in ('adagrad', 'adam')
    if free:
        W0 = (torch.rand(d, V, generator=gen) - 0.5) / d; C0 = (torch.rand(d, V, generator=gen) - 0.5) / d
    elif a.method == 'parseval':
        def pars():
            G = torch.randn(d, V, generator=gen, dtype=torch.float64)
            w, Q = torch.linalg.eigh(G @ G.T)
            return (math.sqrt(V / d) * ((Q * w.rsqrt()) @ Q.T) @ G).float()
        W0, C0 = pars(), pars()
    else:
        W0, C0 = random_untf(d, V, generator=gen).float(), random_untf(d, V, generator=gen).float()
    W = torch.nn.Parameter(W0.to(dev)); C = torch.nn.Parameter(C0.to(dev))
    W_init = W0.to(dev).clone()
    # frequency bins by rank (the vocabulary is sorted by count): displacement of each bin from its start
    edges = [0, 100, 1000, 5000, 20000, V]
    bins = [(edges[k], min(edges[k + 1], V)) for k in range(len(edges) - 1) if edges[k] < V]
    bw = torch.nn.Parameter(torch.zeros(V, device=dev)); bc = torch.nn.Parameter(torch.zeros(V, device=dev))
    logs = torch.nn.Parameter(torch.tensor(math.log(a.s0), device=dev))
    small = [bw, bc] + ([] if free else [logs])
    if a.method == 'adagrad':
        opt = torch.optim.Adagrad(small + [W, C], lr=a.lr)
        topt = []
    else:
        opt = torch.optim.Adam(small, lr=a.blr)
        if a.method in ('adam', 'penalty'):
            topt = [torch.optim.Adam([W, C], lr=a.lr)]
        elif a.method == 'oblique':
            topt = [ObliqueAdam(W, a.lr), ObliqueAdam(C, a.lr)]
        elif a.method == 'parseval':
            topt = [ParsevalAdam(W, a.lr), ParsevalAdam(C, a.lr)]
        else:
            topt = [FastIsotropyAdam([W, C], lr=a.lr, method=a.method, dtype=getattr(torch, a.fdtype))]
    groups = [(g, g['lr']) for o in [opt] + topt for g in o.param_groups]
    nblk = math.ceil(nnz / a.chunk); per = max(1, a.bs // a.chunk)
    spe = math.ceil(nblk / per); total = a.epochs * spe
    mult = lambda s: min(1.0, (s + 1) / spe) * 0.5 * (1 + math.cos(math.pi * s / total))
    g2 = torch.Generator(); g2.manual_seed(1)
    log, best, step, t0 = [], None, 0, time.time()
    print(json.dumps(dict(V=V, nnz=nnz, steps_per_epoch=spe)), flush=True)
    for ep in range(1, a.epochs + 1):
        order = torch.randperm(nblk, generator=g2).tolist()
        tot = torch.zeros((), device=dev)
        for s0 in range(0, nblk, per):
            blks = order[s0:s0 + per]
            nb = sum(min(nnz, (k + 1) * a.chunk) - k * a.chunk for k in blks)
            m_ = mult(step)
            for g, base in groups:
                g['lr'] = base * m_
            opt.zero_grad(set_to_none=True)
            for o in topt:
                o.zero_grad()
            # row-major leaf copies: contiguous row gathers, gradients accumulated over the chunks of this step
            Wr = W.detach().t().contiguous().requires_grad_(); Cr = C.detach().t().contiguous().requires_grad_()
            for k in blks:
                sl = slice(k * a.chunk, min(nnz, (k + 1) * a.chunk))
                i, j, x = I[sl].long(), J[sl].long(), X[sl]
                dot = (Wr[i] * Cr[j]).sum(1)
                sc = (dot if free else logs.exp() * dot) + bw[i] + bc[j]
                lsum = ((x / a.xmax).pow(0.75).clamp_max(1.0) * (sc - x.log()) ** 2).sum()
                (lsum / nb).backward()
                tot += lsum.detach()
            W.grad = Wr.grad.t().contiguous(); C.grad = Cr.grad.t().contiguous()
            if a.method == 'penalty':
                (a.lam * (penalty(W) + penalty(C)) / V).backward()
            opt.step()
            for o in topt:
                o.step()
            step += 1
        if ep % a.eval_every == 0 or ep == a.epochs or ep == 1:
            with torch.no_grad():
                E = (W + C).T.detach().float()
                r = bench(E)
                ra = bench(abtt(E))
                Wd = W.detach().double()
                nr = Wd.norm(dim=0)
                fop = Wd @ Wd.T
                ev = torch.linalg.eigvalsh(fop)
            with torch.no_grad():
                disp = (W.detach() - W_init).norm(dim=0) / W_init.norm(dim=0).clamp_min(1e-12)
                bin_disp = {f'disp_{lo}_{hi}': disp[lo:hi].mean().item() for lo, hi in bins}
            rec = dict(epoch=ep, time=time.time() - t0, loss=tot.item() / nnz, **bin_disp, **r, abtt_test=ra['test'], abtt_dev=ra['dev'],
                       abtt_rw=ra['EN-RW-STANFORD'], abtt_analogy=ra['analogy'],
                       norm_ratio=(nr.max() / nr.min()).item(), cond=(ev.max() / ev.min().clamp_min(1e-30)).item(),
                       tight=(fop - (V / d) * torch.eye(d, dtype=fop.dtype, device=fop.device)).norm().item() / (V / d),
                       scale=logs.exp().item())
            if best is None or rec['dev'] > best['dev']:
                best = dict(rec)
            rec['best'] = best
            log.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                              if k != 'best' and not k.endswith('_cov')}), flush=True)
            json.dump(dict(args=vars(a), V=V, nnz=nnz, log=log), open(a.out, 'w'), indent=1)
            if a.save_emb and ep == a.epochs:
                np.save(a.out.replace('.json', '_emb.npy'), E.cpu().numpy().astype(np.float16))


if __name__ == '__main__':
    main()
