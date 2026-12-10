"""Word co-occurrence counts for the embedding experiment (GloVe weighting: 1/distance, symmetric window).

Out-of-vocabulary tokens are removed before windowing. Saves i, j (int32), x (float32), the vocabulary and the
word counts to one .npz file."""
import os, sys, argparse, collections, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'text8', 'text8'))
    ap.add_argument('--min_count', type=int, default=10)
    ap.add_argument('--window', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    toks = open(a.corpus).read().split()
    cnt = collections.Counter(toks)
    vocab = [w for w, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= a.min_count]
    idx = {w: i for i, w in enumerate(vocab)}
    ids = np.fromiter((idx.get(w, -1) for w in toks), dtype=np.int64, count=len(toks))
    ids = ids[ids >= 0]
    V = len(vocab)
    print('tokens', len(toks), 'in-vocab', len(ids), 'V', V, '%.0fs' % (time.time() - t0), flush=True)
    keys, vals = [], []
    for k in range(1, a.window + 1):
        u, v = ids[:-k], ids[k:]
        keys += [u * V + v, v * V + u]
        w = np.float32(1.0 / k)
        vals += [np.full(len(u), w, np.float32), np.full(len(u), w, np.float32)]
    key = np.concatenate(keys); val = np.concatenate(vals)
    del keys, vals
    uk, inv = np.unique(key, return_inverse=True)
    x = np.bincount(inv, weights=val).astype(np.float32)
    i = (uk // V).astype(np.int32); j = (uk % V).astype(np.int32)
    counts = np.array([cnt[w] for w in vocab], dtype=np.int64)
    np.savez(a.out, i=i, j=j, x=x, vocab=np.array(vocab), counts=counts)
    print('nnz', len(x), 'saved', a.out, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
