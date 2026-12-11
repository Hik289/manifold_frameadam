<div align="center">
  <h1>IsotropyAdam: Adaptive Optimization of Unit-Norm Weights in Isotropic Position</h1>
  <p>
    <a href="#-installation"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
    <a href="#-installation"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
    <a href="https://github.com/Hik289/manifold_frameadam/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_frameadam/actions/workflows/ci.yml/badge.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="#-reproducing-the-experiments"><img alt="Runs: 2000 epochs" src="https://img.shields.io/badge/Runs-2000%20epochs-6f42c1.svg"></a>
  </p>
  <p>Official code for <b>IsotropyAdam</b>, an Adam-type optimizer for weight matrices whose columns have unit norm<br>and whose scatter matrix is isotropic.</p>
  <p>
    <a href="#-method"><img alt="Method" src="https://img.shields.io/badge/Method-7d4cc6?style=for-the-badge"></a>
    <a href="#-theory-at-a-glance"><img alt="Theory" src="https://img.shields.io/badge/Theory-e5862b?style=for-the-badge"></a>
    <a href="#-results"><img alt="Results" src="https://img.shields.io/badge/Results-2f76d2?style=for-the-badge"></a>
    <a href="#-quick-start"><img alt="Quick start" src="https://img.shields.io/badge/Quick%20start-2f9a58?style=for-the-badge"></a>
    <a href="#-reproducing-the-experiments"><img alt="Reproduce" src="https://img.shields.io/badge/Reproduce-3d4450?style=for-the-badge"></a>
    <a href="#-citation"><img alt="Citation" src="https://img.shields.io/badge/Citation-8a8f98?style=for-the-badge"></a>
  </p>
</div>

> A classifier head trained on long-tailed data gives large norms to frequent classes and lets rare classes drift
> together. Weights with **unit-norm columns** and an **isotropic scatter matrix** $`FF^\top=\alpha I`$, the unit-norm
> tight frames of harmonic analysis, rule out both failures. IsotropyAdam trains such weights with Adam's adaptive
> steps and keeps them exactly on the constraint set.

<p align="center">
  <img src="assets/isotropyadam_overview.png" width="100%" alt="One IsotropyAdam update: balanced frame, Euclidean gradient, tangent projection by one Laplacian solve, one moment per column, and a retraction by Tyler's M-estimator; below, the frame graph and its gap, the speed of rare classes, and the angle between the two constraints">
</p>
<p align="center"><i><b>Figure 1.</b> One IsotropyAdam update of a weight matrix F. Top: the five steps of the update. Bottom: the three properties of the constraint set that the analysis uses; each green arrow points to the step that the property governs.</i></p>

## 📌 At a Glance

| | |
| :-- | :-- |
| **Problem** | Train a weight matrix $`F=[f_1,\dots,f_N]\in\mathbb R^{d\times N}`$ with $`\lVert f_i\rVert=1`$ and $`FF^\top=(N/d)\,I_d`$ as fast as Adam trains an unconstrained one. |
| **Method** | `IsotropyAdam`: tangent projection by one frame-Laplacian solve, transported momentum, one second moment per column, and a retraction by Tyler's M-estimator of scatter in 3 to 5 Newton steps. |
| **Key quantity** | The frame gap $`\gamma(F)`$, the spectral gap of the graph on the columns with edge weights $`\langle f_i,f_j\rangle^2`$. It decides smoothness, conditioning, curvature and the speed of every solver. |
| **What is included** | The installable package, 18 experiment scripts with the job list of every run, the logged results of all runs, the scripts that turn them into the figures and tables of the paper, and tests. |
| **Fast check** | `python -m pytest tests -q` and `python examples/quickstart.py` (CPU, under a minute). |
| **Full reproduction** | `bash scripts/reproduce.sh <family>`, then `bash analysis/run_all.sh`. |

## 🧩 Method

**The constraint set.** For $`N\ge d`$ and $`\alpha=N/d`$, IsotropyAdam keeps every weight matrix on

```math
\mathcal M=\bigl\{F\in\mathbb R^{d\times N}:\ \lVert f_i\rVert=1\ \ (i=1,\dots,N),\ \ FF^\top=\alpha I_d\bigr\}.
```

Unit norms stop frequent classes from growing long vectors, and the isotropic scatter matrix $`FF^\top=\sum_if_if_i^\top`$
spreads the columns over every feature direction. On $`\mathcal M`$ no large group of class vectors can collapse onto one
direction: if $`\langle f_i,f_j\rangle\ge c`$ for all $`i\ne j`$ in a set $`C`$, then $`\lvert C\rvert\le1+(\alpha-1)/c`$.

**The frame graph.** Give the columns the edge weights $`\langle f_i,f_j\rangle^2`$. With the Gram matrix $`G_F=F^\top F`$,
the graph has Laplacian and spectral gap

```math
L_F=\alpha I_N-G_F\circ G_F,\qquad \gamma(F)=\lambda_2(L_F).
```

$`F`$ is a smooth point of $`\mathcal M`$ exactly when the graph is connected, $`\gamma(F)>0`$, and every constant below is
polynomial in $`1/\gamma(F)`$.

**One update.** For a stochastic loss $`\ell`$, step sizes $`\eta_t`$ and bias-corrected moments $`\hat m_t,\hat v_t`$:

```math
\begin{aligned}
g_t&=\Pi_{F_t}\bigl(\nabla\ell(F_t;\zeta_t)\bigr) &&\text{tangent projection: one solve with }L_{F_t}\\
m_t&=\beta_1\,\Pi_{F_t}(m_{t-1})+(1-\beta_1)\,g_t &&\text{momentum transported by the same projection}\\
v_{t,i}&=\beta_2\,v_{t-1,i}+(1-\beta_2)\,\lVert g_{t,i}\rVert^2/d &&\text{one second moment per column}\\
u_t&=\Pi_{F_t}\bigl(\hat m_t\,\mathrm{Diag}(\sqrt{\hat v_t}+\epsilon)^{-1}\bigr) &&\text{adaptive direction}\\
F_{t+1}&=\mathcal T(F_t-\eta_t u_t) &&\text{retraction by Tyler's M-estimator}
\end{aligned}
```

**The retraction.** For $`X`$ with nonzero columns $`x_i`$, let $`Q\succ0`$ with $`\mathrm{tr}\,Q=d`$ solve Tyler's
fixed-point equation and let $`\mathcal T(X)`$ be $`Q^{1/2}X`$ with every column normalized:

```math
Q=\alpha\Bigl(\sum_{i=1}^N\frac{x_ix_i^\top}{x_i^\top Qx_i}\Bigr)^{-1},\qquad \mathcal T(X)\in\mathcal M .
```

The fixed-point iteration contracts only at the rate $`1-\gamma(F)/\alpha`$, as slowly as alternating projections.
IsotropyAdam applies Newton's method instead; its linear system uses the same operator as the tangent projection, and 3 to 5
steps reach machine precision.

| | Projected Adam (Adam on the entries, then retraction) | Riemannian Adam on $`\mathcal M`$ | **IsotropyAdam** |
| :-- | :-- | :-- | :-- |
| Second moment | one per entry | one scalar | **one per column** |
| Step is a descent direction on $`\mathcal M`$ | not always | yes | **yes** |
| Speed of rare classes independent of their gradient norms | not analysed | no | **yes** |
| Optimizer state | $`2dN`$ | $`dN+1`$ | $`dN+N`$ |

## 📐 Theory at a Glance

The results are stated precisely and proved in the paper; `experiments/theory_checks.py` checks the identities
numerically. Here $`\gamma=\gamma(F)`$ is the frame gap and $`\alpha=N/d`$.

| Result | Statement (informal) | What it means for the optimizer |
| :-- | :-- | :-- |
| **Smooth points** | $`F`$ is a smooth point of $`\mathcal M`$ if and only if $`\gamma(F)>0`$ | the frame graph tells where Riemannian methods apply |
| **Projection** | one solve whose condition number is at most $`\alpha/\gamma`$ | the tangent projection is cheap and stable |
| **Angle** | the two constraint sets meet at $`\sin^2\theta_F=\gamma/\alpha`$ | alternating projections need about $`\alpha/\gamma`$ rounds |
| **Curvature** | $`\lVert\mathrm{II}_F\rVert\le\sqrt{1+2/\gamma}`$ | the set bends slowly wherever the frame graph is well connected |
| **Retraction** | $`\mathcal T(F+X)`$ is a second-order retraction | rates proved for exponential maps carry over |
| **Newton steps** | $`\delta_{k+1}\le(11\alpha/\gamma)\,\delta_k^2`$ | 3 to 5 steps reach machine precision |
| **Equivariance** | rotations of $`\mathbb R^d`$ and signed permutations of the columns map iterates to iterates | no coordinate system of the features is preferred |
| **Stationarity** | $`\frac1T\sum_{t\le T}\mathbb E\lVert\mathrm{grad}\,f(F_t)\rVert^2=O(T^{-1/2})`$ | the usual nonconvex rate of Adam, now on $`\mathcal M`$ |
| **Rare classes** | the speed of a group of classes does not depend on the norms of their gradients | rare classes are not slowed down by small gradients |
| **Anti-collapse** | $`\lvert C\rvert\le1+(\alpha-1)/c`$ when all cosines in $`C`$ exceed $`c`$ | no minority collapse on $`\mathcal M`$ |
| **Erasures** | among tight frames, the error after one erasure is at most $`\lVert x\rVert/\alpha`$ for every column if and only if $`F\in\mathcal M`$ | every column carries the same share of the information |

## 📊 Results

Every run lasts 2000 epochs, and all optimizers on $`\mathcal M`$ share the model, the data order and the budget.
IsotropyAdam is compared with the methods that keep the weights on $`\mathcal M`$ or near it: Riemannian Adam (one scalar
second moment), Riemannian SGD with momentum, Adam with a penalty on the constraints, and Adam on the entries followed by
the retraction (projected Adam).

<p align="center"><b>Table 1.</b> Five optimizers for weights on M. Bold: best in the column; the last row compares IsotropyAdam with Riemannian Adam.</p>

| Optimizer on $`\mathcal M`$ | Planted head: rare classes at epoch 20 ↑ | epochs to 90% ↓ | final ↑ | Rare classes drift, $`\omega=0.03`$ ↑ | $`\omega=0.1`$ ↑ | Word vectors: epoch 20 ↑ | final ↑ | CIFAR-100-LT: all ↑ | few ↑ | On $`\mathcal M`$ |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **IsotropyAdam (ours)** | **47.6** | **40** | 76.2 | **55.8** | **62.9** | **20.4** | 30.9 | 40.88 | 10.07 | ✅ |
| Riemannian Adam | 11.0 | 60 | 76.1 | 54.6 | 62.0 | 17.1 | 31.0 | 40.85 | 10.07 | ✅ |
| Riemannian SGD | 1.1 | 480 | **77.8** | 51.8 | 57.8 | 18.7 | 31.6 | **41.26** | 9.67 | ✅ |
| Adam with a penalty | 7.4 | 80 | 77.3 | 47.5 | 24.2 | 18.0 | 30.4 | 40.42 | 9.53 | ❌ |
| Projected Adam | 20.8 | >2000 | 56.2 | 43.3 | 47.6 | 14.9 | **31.7** | 41.16 | **10.70** | ✅ |
| *IsotropyAdam vs. Riemannian Adam* | *4.3×* | *1.5×* | *+0.1%* | *+2.2%* | *+1.5%* | *+19.3%* | *−0.3%* | *+0.1%* | *0.0%* | |

*Columns.* **Planted head**: $`K=48`$ classes in $`d=16`$ dimensions with imbalance ratio 1000; test accuracy (%) on
the twelve rarest classes. **Rare classes drift**: the inputs of the twelve rarest classes rotate by $`\omega`$ radians per
epoch; rare-class accuracy over the last 100 epochs. **Word vectors**: GloVe on text8, mean Spearman correlation
($`\times100`$) on six word-similarity test sets. **CIFAR-100-LT**: imbalance ratio 100, ResNet-32 features, test
accuracy on all classes and on the few-shot classes.

**Where the gain is.** One second moment per column makes the early steps of rare classes as long as those of frequent
classes. IsotropyAdam reaches 47.6% rare-class accuracy after 20 epochs, 4.3 times the accuracy of Riemannian Adam, which
differs from it only in the second moment, and in the first 20 epochs rare word vectors move almost as far as frequent
ones, while with one scalar second moment they move about four times less.
After 2000 epochs all methods that stay on $`\mathcal M`$ reach about the same accuracy; projected Adam never reaches
90% of the best value on the planted head, and the penalty method leaves $`\mathcal M`$.

<p align="center">
  <img src="assets/results/rare_class_speed.png" width="100%" alt="Rare-class accuracy over epochs, epochs to 90 percent of the best value against redundancy, accuracy under drifting inputs, and distance moved by word vectors of each frequency">
</p>
<p align="center"><i><b>Figure 2.</b> (a) Rare-class accuracy of the planted head over training. (b) Epochs to 90% of the best final accuracy against the redundancy N/d. (c) Rare-class accuracy when the input space rotates. (d) Distance moved by word vectors after 20 epochs against their frequency rank.</i></p>

**Long-tailed classification.** On CIFAR-100-LT and on long-tailed Fashion-MNIST, a head on $`\mathcal M`$ trained with
IsotropyAdam raises the accuracy of the rarest classes over a linear head by 5 to 6 points and stays within 1.5 points of
a cosine head, which keeps only the unit norms ([`analysis/out/lt_table.tex`](analysis) after `run_all.sh`).

<p align="center">
  <img src="assets/results/long_tail.png" width="100%" alt="Few-shot accuracy on CIFAR-100-LT and rare-class accuracy on Fashion-MNIST over training">
</p>
<p align="center"><i><b>Figure 3.</b> (a) Few-shot accuracy on CIFAR-100-LT. (b) Rare-class accuracy on long-tailed Fashion-MNIST.</i></p>

## 💻 Installation

IsotropyAdam needs Python 3.10 or newer and PyTorch 2.1 or newer.

```bash
git clone https://github.com/Hik289/manifold_frameadam.git
cd manifold_frameadam

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The experiments and the analysis scripts need a few more packages:

```bash
python -m pip install -e ".[experiments]"
```

## 🚀 Quick Start

`IsotropyAdam` is a `torch.optim.Optimizer` for parameters of shape `(d, N)` with `N >= d` that start on
$`\mathcal M`$; `random_untf` and `design_frame` give such starting points. Give the other parameters to any optimizer.

```python
import torch
from isotropyadam import IsotropyAdam, random_untf, feasibility

d, K = 64, 100                                             # feature dimension and number of classes
backbone = torch.nn.Sequential(torch.nn.Linear(512, d), torch.nn.ReLU())
head = torch.nn.Parameter(random_untf(d, K).float())       # unit-norm columns, head @ head.T = (K/d) I

opt_backbone = torch.optim.SGD(backbone.parameters(), lr=0.1, momentum=0.9)
opt_head = IsotropyAdam([head], lr=1e-3)

x, y = torch.randn(256, 512), torch.randint(0, K, (256,))
for step in range(100):
    opt_backbone.zero_grad(); opt_head.zero_grad()
    logits = backbone(x) @ head                            # one logit per column
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    opt_backbone.step(); opt_head.step()

print(feasibility(head.detach().double()))                # (||F F^T - alpha I||, max | ||f_i|| - 1 |), both ~1e-7
```

A small CPU demo compares IsotropyAdam with Riemannian Adam on a planted long-tailed head:

```bash
python examples/quickstart.py
```

<details>
<summary><b>Optimizers and geometry in the package</b> (click to expand)</summary>
<br>

| Name | What it is |
| :-- | :-- |
| `IsotropyAdam(params, lr, betas, eps)` | IsotropyAdam as used in the experiments: float64 on the CPU, one factorization of $`L_F`$ per step, Newton retraction to about $`10^{-12}`$ |
| `FastIsotropyAdam(params, ..., newton_iters=3)` | the same update on the parameter's device with a fixed number of Newton steps (used on GPUs) |
| `LeanIsotropyAdam(params, ..., method=...)` | the implementation behind `IsotropyAdam`; `method` is `"isotropyadam"`, `"radam"`, `"rsgd"` or `"projadam"` |
| `FrameOptimizer(params, ..., method=...)` | all baselines on and near $`\mathcal M`$: `"radam"`, `"radam_notransport"`, `"rsgd"`, `"projadam"`, `"altadam"`, `"oblique"`, `"parseval"`, and the weighted-projection variant `"isotropyadam"` |
| `proj(F, Z)`, `proj_w(F, Z, w)` | orthogonal projection onto the tangent space, and its version for the metric weighted by `w` |
| `tyler_retract(G)`, `tyler_retract_newton(G)` | the retraction by Tyler's M-estimator, by fixed-point and by Newton steps |
| `frame_gap(F)`, `feasibility(F)`, `coherence(F)` | the frame gap $`\gamma(F)`$, the constraint violations, and the largest $`\lvert\langle f_i,f_j\rangle\rvert`$ |
| `random_untf(d, N)`, `harmonic_untf(d, N)`, `design_frame(d, N)` | a random, a harmonic, and a low-coherence frame on $`\mathcal M`$ |

</details>

## 🧪 Reproducing the Experiments

**Data.** MNIST, Fashion-MNIST and CIFAR are downloaded by torchvision; text8 and its word co-occurrence counts, the
word-similarity benchmarks and the analogy questions are fetched from their public sources:

```bash
python scripts/prepare_data.py                     # writes data/; see data/README.md for the layout
```

**Runs.** Every run of the paper is one line of a job list in `experiments/jobs/`. `scripts/reproduce.sh` runs one family,
several jobs at a time, and writes one JSON record per run to `runs/`:

```bash
bash scripts/reproduce.sh theory                          # numerical checks of the theory and the cost of one update
bash scripts/reproduce.sh frame_design --workers 4        # frames of low coherence, 28 pairs (d, N)
bash scripts/reproduce.sh planted_head --workers 16       # planted head: speed, redundancy, imbalance, ablations
bash scripts/reproduce.sh drifting_inputs --workers 16    # the input space rotates
bash scripts/reproduce.sh drifting_rare_classes --workers 16
bash scripts/reproduce.sh low_dim_heads --workers 16      # long-tailed MNIST and Fashion-MNIST with d = 4 features
bash scripts/reproduce.sh word_embeddings --gpus 0,1      # GloVe on text8
bash scripts/reproduce.sh cifar100_lt --gpus 0,1          # ResNet-32 on CIFAR-100-LT
```

**Figures and tables.** The logged results of all runs of the paper are in `analysis/results/`.
`analysis/run_all.sh` turns them into the figures and tables of the paper (in `analysis/out/`) and checks every number
quoted in the text; copy your own `runs/` into `analysis/results/raw/` to analyse new runs.

```bash
bash analysis/run_all.sh
```

| Family | Job list | Runs | Hardware | Paper |
| :-- | :-- | --: | :-- | :-- |
| Theory checks | `theory` | 2 | CPU | frame gap, angle, curvature, Newton steps, cost |
| Frame design | `frame_design.txt` | 4 | CPU | low-coherence frames |
| Planted head | `planted_head.txt` | 96 | CPU | main table, speed, ablations |
| Drifting inputs | `drifting_inputs.txt` | 75 | CPU | robustness to drift |
| Drifting rare classes | `drifting_rare_classes.txt` | 81 | CPU | main table |
| Low-dimensional heads | `low_dim_heads.txt` | 120 | CPU | long-tailed MNIST and Fashion-MNIST |
| Word embeddings | `word_embeddings.txt` | 17 | GPU | main table, word vectors |
| CIFAR-100-LT | `cifar100_lt.txt` | 15 | GPU | main table, long-tailed classification |

Job lists of exploratory runs that the paper does not report are in `experiments/jobs/pilots/`.

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check that random and harmonic frames lie on $`\mathcal M`$; that the projection is tangent, idempotent and
orthogonal; that the retraction returns to $`\mathcal M`$ and agrees with the tangent step to first order; that the
Newton retraction reaches the same fixed point; that the IsotropyAdam direction is a descent direction; and that every
optimizer keeps its iterates on $`\mathcal M`$ while the loss decreases.

## 📁 Repository Structure

```text
.
├── src/isotropyadam/            # the package: geometry of M and the optimizers
│   ├── __init__.py             #   IsotropyAdam and the public API
│   └── core.py                 #   projections, Tyler retraction, frame gap, all optimizers on M
├── experiments/                # one script per experiment family
│   ├── run_teacher.py          #   planted head, drifting inputs, drifting rare classes
│   ├── run_lt_mlp.py           #   low-dimensional heads on long-tailed MNIST and Fashion-MNIST
│   ├── train_e2e.py            #   ResNet-32 with a frame head on CIFAR-100-LT (with cifar_lt.py)
│   ├── run_glove.py            #   word vectors on text8 (with build_cooc.py)
│   ├── run_packing.py          #   frames of low coherence
│   ├── theory_checks.py        #   numerical checks of the theory
│   ├── cost_bench.py           #   cost of one update
│   ├── ...                     #   further heads, erasures, recommendation and codebook pilots
│   └── jobs/                   #   the job list of every run, one file per family
├── analysis/                   # figures and tables from the logged results
│   ├── results/                #   logged results of every run of the paper
│   └── run_all.sh
├── scripts/                    # run_jobs.py, reproduce.sh, prepare_data.py
├── examples/quickstart.py
├── tests/
├── assets/                     # README figures and the script that draws Figure 1
├── data/README.md              # expected layout of the datasets
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Protocol.** Every training run lasts 2000 epochs (2000 iterations for frame design). All methods of one experiment
  start from the same weights and see the data in the same order. Step sizes are chosen on validation data disjoint
  from the test data or fixed in advance for all methods, and accuracies are measured at the final epoch (averaged over
  the last 100 epochs for the drifting heads).
- **Records.** Each run writes its arguments and its full training history to one JSON file; the files in
  `analysis/results/` are the records of the runs reported in the paper.
- **Determinism.** The job lists fix every argument of every run. CPU runs repeat exactly; GPU runs can differ in the
  last digits because of nondeterministic kernels.
- **Not tracked.** Datasets, model checkpoints and logs are not part of the repository.

## 📝 Citation

```bibtex
@misc{isotropyadam2027,
  title  = {IsotropyAdam: Adaptive Optimization of Unit-Norm Weights in Isotropic Position},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
