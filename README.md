<div align="center">

# POISE: Adaptive Optimization of Unit-Norm Weights in Isotropic Position

**Official code for POISE, an adaptive optimizer that keeps every weight matrix on the unit-norm tight frames.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#-installation)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](#-installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Method](#-method) · [Theory](#-theory-at-a-glance) · [Results](#-results) · [Installation](#-installation) ·
[Quick Start](#-quick-start) · [Reproducing](#-reproducing-the-experiments) · [Citation](#-citation)

</div>

> A classifier head trained on long-tailed data gives frequent classes long vectors and lets rare classes collapse
> together. POISE keeps every column at **unit norm** and the columns in **isotropic position**, $`FF^\top=(N/d)\,I_d`$,
> and gives every column **its own second moment**, so rare classes learn as fast as frequent ones.

<p align="center">
  <img src="assets/poise_overview.png" width="100%" alt="Overview of POISE: (a) balanced weights, (b) one step on the manifold of unit-norm tight frames, (c) the frame gap, (d) step lengths of rare and frequent classes">
</p>
<p align="center"><sub><b>Figure 1.</b> (a) Unit norms and isotropic position keep rare classes from collapsing. (b) One POISE step:
project with one solve of the frame Laplacian, divide every column by its own second moment, and return to the set
with Tyler's M-estimator in a few Newton steps. (c) The frame gap γ(F) governs the geometry. (d) One scalar second
moment shrinks the steps of rare classes; one second moment per column does not.</sub></p>

## 📌 At a Glance

| | |
| :-- | :-- |
| **Problem** | Train $`F=[f_1,\dots,f_N]\in\mathbb R^{d\times N}`$ with $`\lVert f_i\rVert=1`$ and $`FF^\top=(N/d)\,I_d`$ as fast as Adam trains an unconstrained matrix. |
| **Method** | `POISE`: tangent projection by one frame-Laplacian solve, transported momentum, one second moment per column, and a retraction by Tyler's M-estimator of scatter in 3 to 5 Newton steps. |
| **Key quantity** | The frame gap $`\gamma(F)`$, the spectral gap of the graph on the columns with edge weights $`\langle f_i,f_j\rangle^2`$. It decides smoothness, conditioning, curvature and the speed of every solver. |
| **Included** | The installable package, the experiment scripts with the job list of every run, the logged results, the scripts that turn them into the figures and tables of the paper, and tests. |
| **Fast check** | `python -m pytest tests -q` and `python examples/quickstart.py` (CPU, under a minute). |
| **Full reproduction** | `bash scripts/reproduce.sh <family>`, then `bash analysis/run_all.sh`. |

## 🧩 Method

**The constraint set.** For $`N\ge d`$ and $`\alpha=N/d`$, POISE keeps every weight matrix on

```math
\mathcal M=\bigl\{F\in\mathbb R^{d\times N}:\ \lVert f_i\rVert=1\ \ (i=1,\dots,N),\ \ FF^\top=\alpha I_d\bigr\}.
```

Unit norms stop frequent classes from growing long vectors, and isotropic position spreads the columns over every
feature direction. On $`\mathcal M`$ no large group of class vectors can collapse onto one direction.

**The frame graph.** Give the columns the edge weights $`\langle f_i,f_j\rangle^2`$. With the Gram matrix
$`G_F=F^\top F`$, the graph has the Laplacian and the spectral gap

```math
L_F=\alpha I_N-G_F\circ G_F,\qquad \gamma(F)=\lambda_2(L_F).
```

$`F`$ is a smooth point of $`\mathcal M`$ exactly when the graph is connected, $`\gamma(F)>0`$.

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

**The retraction.** For $`Z`$ with nonzero columns $`z_i`$, let $`Q\succ0`$ with $`\mathrm{tr}\,Q=d`$ solve Tyler's
fixed-point equation, and let $`\mathcal T(Z)`$ be $`Q^{1/2}Z`$ with every column normalized:

```math
Q=\alpha\Bigl(\sum_{i=1}^N\frac{z_iz_i^\top}{z_i^\top Qz_i}\Bigr)^{-1},\qquad \mathcal T(Z)\in\mathcal M .
```

The fixed-point iteration contracts only at the rate $`1-\gamma(F)/\alpha`$, as slowly as alternating projections.
POISE applies Newton's method instead; its linear system uses the same operator as the tangent projection, and 3 to 5
steps reach machine precision.

| | Projected Adam | Riemannian Adam on $`\mathcal M`$ | **POISE** |
| :-- | :-- | :-- | :-- |
| Second moment | one per entry | one scalar | **one per column** |
| Step is a descent direction on $`\mathcal M`$ | not always | yes | **yes** |
| Speed of rare classes free of their gradient norms | no | no | **yes** |
| Optimizer state | $`2dN`$ | $`dN+1`$ | $`dN+N`$ |

## 📐 Theory at a Glance

The results are stated precisely and proved in the paper; `experiments/theory_checks.py` checks the identities
numerically. Here $`\gamma=\gamma(F)`$ is the frame gap and $`\alpha=N/d`$.

| Result | Statement | Consequence |
| :-- | :-- | :-- |
| **Smooth points** | $`F`$ is a smooth point of $`\mathcal M`$ if and only if $`\gamma(F)>0`$ | the frame graph tells where Riemannian methods apply |
| **Projection** | one solve with condition number at most $`\alpha/\gamma`$ | the tangent projection is cheap and stable |
| **Angle** | the two constraints meet at $`\sin^2\theta_F=\gamma/\alpha`$ | alternating projections need about $`\alpha/\gamma`$ rounds |
| **Curvature** | $`\lVert\mathrm{II}_F(X,Y)\rVert\le\sqrt{1+2/\gamma}\,\lVert X\rVert\lVert Y\rVert`$ | the set bends slowly where the frame graph is well connected |
| **Retraction** | $`\mathcal T(F+X)`$ is a second-order retraction | rates proved for the exponential map carry over |
| **Newton steps** | $`\varsigma_{k+1}\le(15\alpha/\gamma)\,\varsigma_k^2`$ | 3 to 5 steps reach machine precision |
| **Equivariance** | rotations and signed permutations map iterates to iterates | no coordinate system of the features is preferred |
| **Stationarity** | $`\frac1T\sum_{t\le T}\mathbb E\lVert\mathrm{grad}\,f(F_t)\rVert^2=O(T^{-1/2})`$ | the nonconvex rate of Adam, now on $`\mathcal M`$ |
| **Rare classes** | the speed of a group of classes does not depend on its gradient norms | rare classes are not slowed down by small gradients |
| **Anti-collapse** | $`\lvert J\rvert\le1+(\alpha-1)/c`$ if all cosines in $`J`$ are at least $`c`$ | no minority collapse on $`\mathcal M`$ |
| **Erasures** | the worst error of one erasure is $`1/\alpha`$ among tight frames if and only if $`F\in\mathcal M`$ | every column carries the same share of the information |

## 📊 Results

All optimizers on $`\mathcal M`$ share the model, the data order and the budget of 2000 epochs. POISE is compared with
Riemannian Adam (one scalar second moment), Riemannian SGD with momentum, Adam with a penalty on the constraints, and
Adam on the entries followed by the retraction (projected Adam).

<p align="center"><b>Table 1.</b> Five optimizers for weights on M. Bold: best in the column.</p>

| Optimizer on $`\mathcal M`$ | Planted head, ep. 20 ↑ | to 90% ↓ | ep. 2000 ↑ | Drift $`\omega=0.03`$ ↑ | Drift $`\omega=0.1`$ ↑ | Word vectors, ep. 20 ↑ | ep. 2000 ↑ | CIFAR-100-LT, all ↑ | few ↑ |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **POISE (ours)** | **47.6** | **40** | 76.2 | **55.8** | **62.9** | **20.4** | 30.9 | 40.9 | 10.1 |
| Riemannian Adam | 11.0 | 60 | 76.1 | 54.6 | 62.0 | 17.1 | 31.0 | 40.9 | 10.1 |
| Riemannian SGD | 1.1 | 480 | **77.8** | 51.8 | 57.8 | 18.7 | 31.6 | **41.3** | 9.7 |
| Adam with a penalty | 7.4 | 80 | 77.3 | 47.5 | 24.2 | 18.0 | 30.4 | 40.4 | 9.5 |
| Projected Adam | 20.8 | >2000 | 56.2 | 43.3 | 47.6 | 14.9 | **31.7** | 41.2 | **10.7** |

*Planted head*: 48 classes in 16 dimensions, imbalance ratio 1000, accuracy (%) on the twelve rarest classes.
*Drift*: the inputs of the rare classes rotate by $`\omega`$ radians per epoch. *Word vectors*: GloVe on text8, Spearman
correlation (×100) on six word-similarity sets. *CIFAR-100-LT*: imbalance ratio 100, ResNet-32 features. The penalty
method is the only one whose iterates leave $`\mathcal M`$.

**Where the gain is.** One second moment per column makes the early steps of rare classes as long as those of frequent
classes. After 20 epochs POISE reaches 4.3 times the rare-class accuracy of Riemannian Adam, which differs from it only
in the second moment, and rare word vectors move about as far as frequent ones. After 2000 epochs the methods that stay
on $`\mathcal M`$ end close together: the gain is one of speed.

<p align="center">
  <img src="assets/results/rare_class_speed.png" width="100%" alt="Rare-class accuracy over epochs, epochs to 90 percent of the best value against redundancy, accuracy under drifting inputs, and distance moved by word vectors of each frequency">
</p>
<p align="center"><sub><b>Figure 2.</b> (a) Rare-class accuracy on the planted head. (b) Epochs to 90% of the best accuracy.
(c) Accuracy when the input space rotates. (d) Distance moved by word vectors in the first 20 epochs.</sub></p>

**Long-tailed classification.** On CIFAR-100-LT a head on $`\mathcal M`$ trained with POISE improves the linear head by
8.2% and doubles its few-shot accuracy, and on long-tailed Fashion-MNIST it raises the rare-class accuracy by 6 points.

<p align="center">
  <img src="assets/results/long_tail.png" width="100%" alt="Few-shot accuracy on CIFAR-100-LT and rare-class accuracy on Fashion-MNIST over training">
</p>
<p align="center"><sub><b>Figure 3.</b> (a) Few-shot accuracy on CIFAR-100-LT. (b) Rare-class accuracy on long-tailed Fashion-MNIST.</sub></p>

## 💻 Installation

POISE needs Python 3.10 or newer and PyTorch 2.1 or newer.

```bash
git clone https://github.com/Hik289/manifold_frameadam.git
cd manifold_frameadam

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .                    # the package
python -m pip install -e ".[experiments]"     # the experiments and the analysis scripts
```

## 🚀 Quick Start

`POISE` is a `torch.optim.Optimizer` for parameters of shape `(d, N)` with `N >= d` that start on $`\mathcal M`$;
`random_untf` and `design_frame` give such starting points. Give the other parameters to any optimizer.

```python
import torch
from poise import POISE, feasibility, random_untf

d, K = 64, 100                                             # feature dimension and number of classes
backbone = torch.nn.Sequential(torch.nn.Linear(512, d), torch.nn.ReLU())
head = torch.nn.Parameter(random_untf(d, K).float())       # unit-norm columns, head @ head.T = (K/d) I

opt_backbone = torch.optim.SGD(backbone.parameters(), lr=0.1, momentum=0.9)
opt_head = POISE([head], lr=1e-3)

x, y = torch.randn(256, 512), torch.randint(0, K, (256,))
for step in range(100):
    opt_backbone.zero_grad(); opt_head.zero_grad()
    logits = backbone(x) @ head                            # one logit per column
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    opt_backbone.step(); opt_head.step()

print(feasibility(head.detach().double()))                # (||F F^T - alpha I||, max | ||f_i|| - 1 |), both ~1e-7
```

A small CPU demo compares POISE with Riemannian Adam on a planted long-tailed head:

```bash
python examples/quickstart.py
```

<details>
<summary><b>Optimizers and geometry in the package</b></summary>
<br>

| Name | What it is |
| :-- | :-- |
| `POISE(params, lr, betas, eps)` | POISE as used in the experiments: float64 on the CPU, one factorization of $`L_F`$ per step, Newton retraction to about $`10^{-12}`$ |
| `FastPOISE(params, ..., newton_iters=3)` | the same update on the parameter's device with a fixed number of Newton steps (used on GPUs) |
| `LeanPOISE(params, ..., method=...)` | the implementation behind `POISE`; `method` is `"poise"`, `"radam"`, `"rsgd"` or `"projadam"` |
| `FrameOptimizer(params, ..., method=...)` | the baselines on and near $`\mathcal M`$: `"radam"`, `"radam_notransport"`, `"rsgd"`, `"projadam"`, `"altadam"`, `"oblique"`, `"parseval"`, and the weighted-projection variant `"poise"` |
| `proj(F, Z)`, `proj_w(F, Z, w)` | orthogonal projection onto the tangent space, and its version for the metric weighted by `w` |
| `tyler_retract(G)`, `tyler_retract_newton(G)` | the retraction by Tyler's M-estimator, by fixed-point and by Newton steps |
| `frame_gap(F)`, `feasibility(F)`, `coherence(F)` | the frame gap $`\gamma(F)`$, the constraint violations, and the largest $`\lvert\langle f_i,f_j\rangle\rvert`$ |
| `random_untf(d, N)`, `harmonic_untf(d, N)`, `design_frame(d, N)` | a random, a harmonic, and a low-coherence frame on $`\mathcal M`$ |

</details>

## 🧪 Reproducing the Experiments

**Data.** MNIST, Fashion-MNIST and CIFAR are downloaded by torchvision; text8, its co-occurrence counts and the
word-similarity benchmarks are fetched from their public sources:

```bash
python scripts/prepare_data.py                            # writes data/; see data/README.md
```

**Runs.** Every run of the paper is one line of a job list in `experiments/jobs/`, and `scripts/reproduce.sh` runs one
family, several jobs at a time, writing one JSON record per run to `runs/`:

```bash
bash scripts/reproduce.sh theory                          # numerical checks of the theory, cost of one update
bash scripts/reproduce.sh frame_design --workers 4        # low-coherence frames, 28 pairs (d, N)
bash scripts/reproduce.sh planted_head --workers 16       # speed, redundancy, imbalance, ablations
bash scripts/reproduce.sh drifting_inputs --workers 16
bash scripts/reproduce.sh drifting_rare_classes --workers 16
bash scripts/reproduce.sh low_dim_heads --workers 16      # long-tailed MNIST and Fashion-MNIST
bash scripts/reproduce.sh word_embeddings --gpus 0,1      # GloVe on text8
bash scripts/reproduce.sh cifar100_lt --gpus 0,1          # ResNet-32 on CIFAR-100-LT
```

The job lists select POISE with `--method isotropyadam`, its working name during the experiments; the package accepts
both names.

**Figures and tables.** The logged results of all runs are in `analysis/results/`. `analysis/run_all.sh` turns them into
the figures and tables of the paper (in `analysis/out/`) and checks every number quoted in the text.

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

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check that random and harmonic frames lie on $`\mathcal M`$; that the projection is tangent, idempotent and
orthogonal; that the retraction returns to $`\mathcal M`$ and agrees with the tangent step to first order; that the
Newton retraction reaches the same fixed point; and that every optimizer keeps its iterates on $`\mathcal M`$ while the
loss decreases.

## 📁 Repository Structure

```text
.
├── src/poise/                  # the package
│   ├── __init__.py             #   POISE and the public API
│   └── core.py                 #   projections, Tyler retraction, frame gap, all optimizers on M
├── experiments/                # one script per experiment family, and jobs/ with the job list of every run
├── analysis/                   # results/ (logged runs), the figure and table scripts, run_all.sh
├── scripts/                    # prepare_data.py, run_jobs.py, reproduce.sh
├── examples/quickstart.py
├── tests/
├── assets/                     # README figures
└── data/README.md              # expected layout of the datasets
```

## 🔁 Reproducibility Notes

- **Protocol.** All methods of one experiment start from the same weights, see the data in the same order and run for
  2000 epochs (2000 iterations for frame design).
- **Records.** Each run writes its arguments and its full training history to one JSON file; the files in
  `analysis/results/` are the records of the runs reported in the paper.
- **Determinism.** The job lists fix every argument of every run. CPU runs repeat exactly; GPU runs can differ in the
  last digits because of nondeterministic kernels.

## 📝 Citation

```bibtex
@misc{poise2027,
  title  = {{POISE}: Adaptive Optimization of Unit-Norm Weights in Isotropic Position},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```

## 📜 License

Released under the MIT License. See [`LICENSE`](LICENSE).
