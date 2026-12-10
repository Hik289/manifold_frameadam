# Data

`python scripts/prepare_data.py` downloads everything into this folder. The experiment scripts look for the files
below (environment variables in parentheses override the location).

| Experiment | Files | Source |
| :-- | :-- | :-- |
| Low-dimensional heads, erasures | `MNIST/raw/`, `FashionMNIST/raw/`, `cifar-10-batches-py/` (`DATA_MNIST`, `DATA_FMNIST`, `DATA_CIFAR10`) | torchvision |
| CIFAR-100-LT | `cifar-100-python/` (`CIFAR_ROOT`, the folder that contains it) | torchvision |
| Word vectors | `text8/text8`, `text8/cooc_m10_w8.npz` (built by `experiments/build_cooc.py`) | text8 corpus |
| Word similarity and analogies | `wordsim/EN-*.txt`, `wordsim/questions-words.txt` (`WORDSIM`) | eval-word-vectors collection, word2vec analogy set |
| Recommendation pilot | `ml-100k/u.data`, `ml-1m/ratings.dat` (`REC_DATA`) | MovieLens |

The long-tailed training sets are subsampled from the standard training sets inside the experiment scripts, so no
separate long-tailed copy is stored.
