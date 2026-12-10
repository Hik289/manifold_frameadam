"""Train a ResNet-32 backbone with cross-entropy on long-tailed CIFAR, then save features for head training."""
import os, sys, json, time, math, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))  # use the package without installing it
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from cifar_lt import load_cifar, long_tail_indices, GPUData, ResNet32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cifar100')
    ap.add_argument('--imb', type=float, default=100)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--out', required=True)
    ap.add_argument('--eval_every', type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    dev = 'cuda'
    xtr, ytr, xte, yte = load_cifar(a.dataset)
    K = int(ytr.max() + 1)
    idx = long_tail_indices(ytr, a.imb, K)
    xtr, ytr = xtr[idx], ytr[idx]
    counts = np.bincount(ytr, minlength=K)
    tr = GPUData(xtr, ytr, a.dataset, dev)
    te = GPUData(xte, yte, a.dataset, dev)
    net = ResNet32().to(dev)
    head = nn.Linear(net.dim, K).to(dev)
    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=a.wd, nesterov=False)
    steps_per_epoch = math.ceil(tr.n / a.bs)
    total = a.epochs * steps_per_epoch
    warm = 5 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    log = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        net.train(); head.train()
        for xb, yb in tr.batches(a.bs, augment=True, gen=gen):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = Fnn.cross_entropy(head(net(xb)), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            acc = evaluate(net, head, te)
            log.append(dict(epoch=ep, acc=acc, loss=loss.item(), time=time.time() - t0))
            print(json.dumps(log[-1]), flush=True)
    torch.save({'net': net.state_dict(), 'head': head.state_dict()}, os.path.join(a.out, 'backbone.pt'))
    ftr = extract(net, tr)
    fte = extract(net, te)
    torch.save({'ftr': ftr, 'ytr': torch.tensor(ytr), 'fte': fte, 'yte': torch.tensor(yte), 'counts': torch.tensor(counts),
                'W': head.weight.detach().cpu(), 'b': head.bias.detach().cpu()}, os.path.join(a.out, 'features.pt'))
    json.dump(dict(args=vars(a), log=log), open(os.path.join(a.out, 'backbone_log.json'), 'w'), indent=1)


@torch.no_grad()
def evaluate(net, head, te):
    net.eval(); head.eval()
    correct = 0
    for xb, yb in te.batches(1000, augment=False, shuffle=False):
        with torch.autocast('cuda', dtype=torch.float16):
            correct += (head(net(xb)).argmax(1) == yb).sum().item()
    return correct / te.n


@torch.no_grad()
def extract(net, data):
    net.eval()
    out = []
    for xb, yb in data.batches(1000, augment=False, shuffle=False):
        out.append(net(xb).float().cpu())
    return torch.cat(out)


if __name__ == '__main__':
    main()
