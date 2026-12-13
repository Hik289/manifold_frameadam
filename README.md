<div align="center">

# POISE

### Adaptive Optimization of Unit-Norm Weights in Isotropic Position

*An Adam-type optimizer whose iterates stay exactly on the set of unit-norm tight frames*

[![Tests](https://img.shields.io/github/actions/workflow/status/Hik289/manifold_frameadam/ci.yml?branch=main&style=flat-square&label=Tests)](https://github.com/Hik289/manifold_frameadam/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803D?style=flat-square)](LICENSE)

[Overview](#overview) &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Installation](#installation) &nbsp;·&nbsp; [Quick Start](#quick-start) &nbsp;·&nbsp; [Reproduction](#reproducing-the-experiments)

<br>

<img src="assets/poise_overview.png" width="100%" alt="One iteration of POISE: a step in the tangent space, the Tyler map back to the set of unit-norm tight frames, and the four parts of an update (tangent projection, momentum transport, column scaling, Newton–Tyler steps)">

</div>

<sub><b>One iteration of POISE.</b> Top: the step is taken in the tangent space at the current frame, and the Tyler
map brings it back to the set; while the frame gap is positive, this is a second-order retraction. Bottom: (a) the
stochastic gradient is projected onto the tangent space; (b) the same projection carries the momentum over from the
previous frame; (c) each column is divided by its own root mean square; (d) three to five Newton steps compute the
Tyler map.</sub>

## Overview

Classifier heads, embedding tables and the codebooks of quantizers each store a collection of vectors that should
stay balanced. Long-tailed data upsets this balance: frequent classes grow long vectors, and rare classes collapse
into a few directions. POISE trains such a matrix $`F=[f_1,\dots,f_N]\in\mathbb R^{d\times N}`$ on the set of
unit-norm tight frames

```math
\mathcal M=\bigl\{F:\ \lVert f_i\rVert=1\ \ (i=1,\dots,N),\ \ FF^\top=\alpha I_d\bigr\},\qquad \alpha=N/d\ge1,
```

whose columns have unit length and lie in isotropic position, so that no column dominates by its length and every
direction of the feature space is used.

- **Exact feasibility.** Every iterate lies on $`\mathcal M`$. Each step returns to the set through Tyler's
  M-estimator of scatter, computed by three to five Newton steps.
- **One second moment per column.** Each column is divided by its own root mean square, so the steps of rare classes
  do not shrink with their small gradients.
- **One quantity behind the geometry.** The frame gap $`\gamma(F)`$ determines where $`\mathcal M`$ is smooth, bounds
  the conditioning of the projection and the curvature of $`\mathcal M`$, and sets the angle between the two
  constraints.
- **A standard PyTorch optimizer.** `POISE` is a `torch.optim.Optimizer`. Give it the constrained weights and train
  the rest of the network as usual.

On an imbalanced planted head, POISE classifies 47.6% of the rare test points correctly after 20 epochs, compared
with 11.0% for Riemannian Adam.

## Method

**Frame gap.** The frame graph of $`F`$ has the columns as vertices and the squared inner products
$`\langle f_i,f_j\rangle^2`$ as edge weights. With the Gram matrix $`G_F=F^\top F`$, its Laplacian and spectral gap
are

```math
L_F=\alpha I_N-G_F\circ G_F,\qquad \gamma(F)=\lambda_2(L_F).
```

A frame is a smooth point of $`\mathcal M`$ exactly when $`\gamma(F)>0`$; there the unit-norm and tightness
constraints meet at the Friedrichs angle $`\theta_F`$ with $`\sin^2\theta_F=\gamma(F)/\alpha`$. The tangent
projection and each Newton step solve one linear system with $`L_F`$, and $`\gamma(F)`$ bounds its conditioning.

**Update.** Let $`\Pi_t`$ be the orthogonal projection onto the tangent space at $`F_t`$. With step sizes $`\eta_t`$
and bias-corrected moments $`\hat m_t,\hat v_t`$, one step of POISE is

```math
\begin{aligned}
g_t&=\Pi_t\bigl(\nabla\ell(F_t;\zeta_t)\bigr) &&\text{(a) tangent projection}\\
m_t&=\beta_1\,\Pi_t(m_{t-1})+(1-\beta_1)\,g_t &&\text{(b) momentum transport}\\
v_{t,i}&=\beta_2\,v_{t-1,i}+(1-\beta_2)\,\lVert g_{t,i}\rVert^2/d &&\text{(c) column scaling}\\
u_t&=\Pi_t\bigl(\hat m_t\,W_t^{-1}\bigr),\qquad W_t=\mathrm{Diag}\bigl(\sqrt{\hat v_t}+\epsilon\bigr)\\
F_{t+1}&=\mathcal T\bigl(F_t-\eta_tu_t\bigr) &&\text{(d) Newton–Tyler steps}
\end{aligned}
```

The labels match the panels of the figure above.

**Tyler map.** For $`Z`$ with nonzero columns $`z_i`$, let $`Q\succ0`$ with $`\operatorname{tr}Q=d`$ solve Tyler's
fixed-point equation

```math
Q=\alpha\left(\sum_{i=1}^N\frac{z_iz_i^\top}{z_i^\top Q\,z_i}\right)^{-1},
```

and let $`\mathcal T(Z)`$ be $`Q^{1/2}Z`$ with each column normalized, which lies on $`\mathcal M`$. While $`\gamma>0`$,
$`\mathcal T`$ is a second-order retraction. The classical fixed-point iteration for $`Q`$ contracts only at the rate
$`1-\gamma/\alpha`$, as slowly as alternating projections. POISE applies Newton's method instead, which converges
quadratically; three to five steps reach a residual of $`10^{-12}`$ in every run.

## Results

**Compared optimizers.** Riemannian Adam differs from POISE only in its second moment, so comparing the two isolates
the effect of one second moment per column.

<div align="center">

| Optimizer | Second moment | Momentum transport | Iterates | State |
| :-- | :-- | :-- | :-- | :-- |
| **POISE** | **one per column** | projection | on $`\mathcal M`$ | $`dN+N`$ |
| Riemannian Adam | one scalar | projection | on $`\mathcal M`$ | $`dN+1`$ |
| Riemannian SGD | none | projection | on $`\mathcal M`$ | $`dN`$ |
| Projected Adam | one per entry | none | on $`\mathcal M`$ | $`2dN`$ |
| Adam with a penalty | one per entry | none | off $`\mathcal M`$ | $`2dN`$ |

</div>

**Main results.** In each experiment all optimizers start from the same weights, see the data in the same order and
train for 2000 epochs. Entries are test accuracies (%), except for word embeddings, which report Spearman
correlations (×100). Bold marks the best value in each column.

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Optimizer</th>
      <th colspan="2">Planted&nbsp;head</th>
      <th colspan="2">Word&nbsp;embeddings</th>
      <th colspan="2">CIFAR-100-LT</th>
    </tr>
    <tr>
      <th>ep.&nbsp;20</th><th>ep.&nbsp;2000</th>
      <th>ep.&nbsp;20</th><th>ep.&nbsp;2000</th>
      <th>all</th><th>few</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>POISE</b></td>
      <td align="center"><b>47.6</b></td><td align="center">76.2</td>
      <td align="center"><b>20.4</b></td><td align="center">30.9</td>
      <td align="center">40.9</td><td align="center">10.1</td>
    </tr>
    <tr>
      <td>Riemannian&nbsp;Adam</td>
      <td align="center">11.0</td><td align="center">76.1</td>
      <td align="center">17.1</td><td align="center">31.0</td>
      <td align="center">40.9</td><td align="center">10.1</td>
    </tr>
    <tr>
      <td>Riemannian&nbsp;SGD</td>
      <td align="center">1.1</td><td align="center"><b>77.8</b></td>
      <td align="center">18.7</td><td align="center">31.6</td>
      <td align="center"><b>41.3</b></td><td align="center">9.7</td>
    </tr>
    <tr>
      <td>Adam&nbsp;with&nbsp;a&nbsp;penalty</td>
      <td align="center">7.4</td><td align="center">77.3</td>
      <td align="center">18.0</td><td align="center">30.4</td>
      <td align="center">40.4</td><td align="center">9.5</td>
    </tr>
    <tr>
      <td>Projected&nbsp;Adam</td>
      <td align="center">20.8</td><td align="center">56.2</td>
      <td align="center">14.9</td><td align="center"><b>31.7</b></td>
      <td align="center">41.2</td><td align="center"><b>10.7</b></td>
    </tr>
  </tbody>
</table>
</div>

<sub><i>Planted head:</i> 48 classes in 16 dimensions, imbalance ratio 1000, accuracy on the 12 rarest classes.
<i>Word embeddings:</i> GloVe loss on text8, 47,134 words in 64 dimensions, both tables on the set; mean over six
word-similarity sets. <i>CIFAR-100-LT:</i> ResNet-32, imbalance ratio 100; accuracy on all classes and on the
few-shot classes, which have 5 to 19 training images. Adam with a penalty is the only method whose iterates leave the
set.</sub>

**Where the gain comes from.** One second moment per column gives rare classes steps as long as those of frequent
classes. After 20 epochs POISE reaches 4.3 times the rare-class accuracy of Riemannian Adam, and its word vectors
also lead. After 2000 epochs the two end close together, so the gain is in speed. Projected Adam, whose entrywise
step can point uphill on $`\mathcal M`$, ends far lower on the planted head.

**Long-tailed classification.** On CIFAR-100-LT, the head that POISE learns raises the few-shot accuracy of a linear
head from 4.8% to 10.1% and the accuracy on all classes from 37.8% to 40.9%. Here the choice of head matters more
than the optimizer, and the optimizers on $`\mathcal M`$ end close together.

## Installation

POISE needs Python 3.10 or newer and PyTorch 2.1 or newer.

```bash
git clone https://github.com/Hik289/manifold_frameadam.git
cd manifold_frameadam
python -m venv .venv && source .venv/bin/activate

python -m pip install -e .                   # the optimizer (torch, numpy)
python -m pip install -e ".[experiments]"    # also the experiments (torchvision, scipy)
```

## Quick Start

`POISE` trains parameters of shape `(d, N)` with `N >= d` that start on $`\mathcal M`$, such as a classifier head
with one column per class; `random_untf` and `design_frame` give such starting points.

```python
import torch
from poise import POISE, feasibility, random_untf

d, N = 64, 100                                        # feature dimension, number of classes
backbone = torch.nn.Sequential(torch.nn.Linear(512, d), torch.nn.ReLU())
head = torch.nn.Parameter(random_untf(d, N).float())  # a random point of M

opt_backbone = torch.optim.SGD(backbone.parameters(), lr=0.1, momentum=0.9)
opt_head = POISE([head], lr=1e-3)                     # keeps the head on M

x, y = torch.randn(256, 512), torch.randint(0, N, (256,))
for step in range(100):
    logits = backbone(x) @ head                       # one logit per column
    loss = torch.nn.functional.cross_entropy(logits, y)
    opt_backbone.zero_grad()
    opt_head.zero_grad()
    loss.backward()
    opt_backbone.step()
    opt_head.step()

print(feasibility(head.detach().double()))            # both violations below 1e-6
```

A CPU demo compares POISE with Riemannian Adam on a planted long-tailed head in a few seconds:

```bash
python examples/quickstart.py
```

```text
planted head: d=8, N=24 classes, imbalance ratio 100, 2185 training points
test accuracy (%) on the 8 rarest classes; on M: largest constraint violation
optimizer            step 10   step 30  step 100  step 300     on M
POISE                    2.3       9.1      45.4      50.5    7e-15
Riemannian Adam          0.8       4.4      34.1      50.6    9e-15
```

<details>
<summary><b>Public API</b></summary>
<br>

| Name | Description |
| :-- | :-- |
| `POISE` | the optimizer of the experiments, with defaults `lr=1e-3`, `betas=(0.9, 0.999)` and `eps=1e-8`; it computes the geometry in float64 on the CPU, factorizes $`L_F`$ once per step, and takes Newton steps until both constraints hold to about $`10^{-12}`$ |
| `FastPOISE` | the same update on the parameter's device with a fixed number of Newton steps, by default `newton_iters=3`; for GPUs |
| `LeanPOISE` | the implementation behind `POISE`; `method` is `"poise"`, `"radam"`, `"rsgd"` or `"projadam"` |
| `FrameOptimizer` | further variants on and near $`\mathcal M`$: `method` is `"radam_notransport"`, `"altadam"`, `"oblique"` or `"parseval"`, or `"poise"` for a POISE whose last projection uses the metric of the second moment |
| `proj`<br>`proj_w` | the orthogonal projection onto the tangent space, and the projection for the metric weighted by `w` |
| `tyler_retract`<br>`tyler_retract_newton` | the Tyler map, by fixed-point iteration and by Newton steps |
| `frame_gap`<br>`feasibility`<br>`coherence` | the frame gap $`\gamma(F)`$, both constraint violations, and the coherence $`\max_{i\ne j}\lvert\langle f_i,f_j\rangle\rvert`$ |
| `random_untf`<br>`harmonic_untf`<br>`design_frame` | a random, a harmonic and a low-coherence frame on $`\mathcal M`$, given $`d`$ and $`N`$ |
| `penalty` | $`\lVert FF^\top-\alpha I_d\rVert_F^2+\sum_i(\lVert f_i\rVert^2-1)^2`$, the penalty of the penalty baseline |

The projections and the Tyler maps return their result first, followed by a warm start and the iteration count.

</details>

## Reproducing the Experiments

**Data.** `scripts/prepare_data.py` downloads MNIST, Fashion-MNIST and CIFAR through torchvision, fetches text8 and
the word-similarity sets from their public sources, and counts the word co-occurrences of text8.

```bash
python scripts/prepare_data.py      # see data/README.md for the layout
```

**Runs.** Each run is one line of a job list in `experiments/jobs/`. `scripts/reproduce.sh` runs one family of jobs,
several at a time, and writes one JSON record per run to `runs/`.

```bash
bash scripts/reproduce.sh theory
bash scripts/reproduce.sh frame_design --workers 4
bash scripts/reproduce.sh planted_head --workers 16
bash scripts/reproduce.sh drifting_inputs --workers 16
bash scripts/reproduce.sh drifting_rare_classes --workers 16
bash scripts/reproduce.sh low_dim_heads --workers 16
bash scripts/reproduce.sh word_embeddings --gpus 0,1
bash scripts/reproduce.sh cifar100_lt --gpus 0,1
```

| Family | Runs | Hardware | What it measures |
| :-- | --: | :-- | :-- |
| `theory` | 2 | CPU | frame gap, angle, curvature, Newton steps, timing |
| `frame_design` | 4 | CPU | coherence of designed frames for 28 pairs $`(d,N)`$ |
| `planted_head` | 96 | CPU | rare-class speed, redundancy, imbalance, ablations |
| `drifting_inputs` | 75 | CPU | accuracy when all inputs rotate |
| `drifting_rare_classes` | 81 | CPU | accuracy when the rare classes rotate |
| `low_dim_heads` | 120 | CPU | long-tailed MNIST and Fashion-MNIST |
| `word_embeddings` | 17 | GPU | word similarity, how far rare words move |
| `cifar100_lt` | 15 | GPU | balanced heads on CIFAR-100-LT with a ResNet-32 |

**Records.** Each run writes its arguments and its full training history to one JSON file. `results/raw/` holds the
record of every finished run, among them every run listed outside `experiments/jobs/pilots/`. The job lists fix every
argument of every run, so CPU runs repeat exactly; GPU runs can differ in the last digits because of nondeterministic
kernels.

## Tests

```bash
python -m pytest tests -q
```

The 23 tests check that random and harmonic frames lie on $`\mathcal M`$; that the projection is tangent, idempotent
and orthogonal, and that the column-scaled direction still descends; that the Tyler map returns to $`\mathcal M`$,
agrees with the tangent step to first order, and gives the same point by Newton and by fixed-point steps; and that
every optimizer keeps its iterates on $`\mathcal M`$ while POISE lowers the loss.

## Repository Layout

```text
.
├── src/poise/
│   ├── __init__.py              POISE and the public API
│   └── core.py                  projections, Tyler map, frame gap, all optimizers on M
├── experiments/                 one script per experiment family
│   └── jobs/                    the job list of every run
├── results/                     summaries; raw/ holds one JSON record per finished run
├── scripts/                     prepare_data.py, run_jobs.py, reproduce.sh
├── examples/quickstart.py       POISE against Riemannian Adam on a CPU
├── tests/                       the geometry and the optimizers
├── assets/poise_overview.png    the figure above
└── data/README.md               the expected layout of the datasets
```

## License

Released under the [MIT License](LICENSE).
