# Phase-5 Mathematical Proofs: GEK Block Covariance, Underflow-Safe `LogEI`/`EHVI`, Active-Learning Bounds, Nice Ticks & Marching-Squares Topology

This note documents the mathematical soundness guarantees behind the Phase-5
additions across `broomstick-interpolation::gp`, `broomstick-stats::{acquisition,viz}`,
and `broomstick-core::ticks`.

---

## 1. Gradient-Enhanced Kriging (`GEK`) Block-Covariance Positive-Definiteness & LML Gradients

### 1.1 Mean-Square Differentiability & Bochner SPD Guarantee

Let $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \, \psi(r)$ be a stationary ARD
covariance kernel with scaled radius
$$r = \sqrt{\sum_{m=1}^d u_m^2}, \qquad u_m = \frac{x_m - x'_m}{\ell_m}, \qquad \ell_m > 0, \; \sigma_f^2 > 0.$$

By Bochner's theorem, a stationary covariance function $k$ generates a
mean-square differentiable Gaussian process whose joint value-and-gradient
observations $\mathbf{z}_i = \big[f(\mathbf{x}_i), \, \nabla f(\mathbf{x}_i)\big]^\top \in \mathbb{R}^{1+d}$
possess a **symmetric positive semi-definite** $(1+d)n \times (1+d)n$ Gram
matrix $K_{\text{GEK}}$ whenever its spectral density $S(\boldsymbol{\omega})$
satisfies $\int_{\mathbb{R}^d} \omega_p^2 S(\boldsymbol{\omega})\,d\boldsymbol{\omega} < \infty$
for all $p = 1, \dots, d$:

- **ARD Squared-Exponential (RBF):** $S(\boldsymbol{\omega}) \propto \exp(-\tfrac{1}{2}\sum_m \ell_m^2 \omega_m^2)$
  decays super-exponentially ($C^\infty$ sample paths).
- **ARD Matérn-5/2:** $S(\boldsymbol{\omega}) \propto \big(5 + \sum_m \ell_m^2 \omega_m^2\big)^{-(d/2 + 5/2)}$, so
  $\omega_p^2 S(\boldsymbol{\omega}) \sim \|\boldsymbol{\omega}\|^{-(d + 3)}$ is integrable ($C^2$ sample paths).
- **ARD Matérn-3/2:** $S(\boldsymbol{\omega}) \propto \big(3 + \sum_m \ell_m^2 \omega_m^2\big)^{-(d/2 + 3/2)}$, so
  $\omega_p^2 S(\boldsymbol{\omega}) \sim \|\boldsymbol{\omega}\|^{-(d + 1)}$ is integrable ($C^1$ mean-square differentiable; gradient variance $3\sigma_f^2 / \ell_p^2 < \infty$).

Adding strictly positive observation noise variances $(\sigma_n^2, \sigma_g^2)$
to the value and gradient diagonals (or evaluating on distinct sites with
strictly positive spectral density) guarantees $K_{\text{GEK}}$ is strictly
symmetric positive definite and admits an exact Cholesky factorization $L L^\top$.

### 1.2 Singularity-Free Block Formulas as $r \to 0$

Writing $g_p = (x_p - x'_p) / \ell_p^2 = u_p / \ell_p$, the $(1+d)\times(1+d)$
cross-covariance blocks in `crates/broomstick-interpolation/src/gp.rs` eliminate
every $1/r$ cancellation analytically:

| Kernel | $K_{p,0} = \partial_{x_p} k$ | $K_{p,q} = \partial_{x_p}\partial_{x'_q} k$ | Limit at $r = 0$ |
| :--- | :--- | :--- | :--- |
| **ARD RBF** | $-g_p k$ | $(\delta_{pq}/\ell_p^2 - g_p g_q)\,k$ | $(\sigma_f^2/\ell_p^2)\,\delta_{pq}$ |
| **ARD Matérn-5/2** ($s = \sqrt{5}r$) | $-\frac{5}{3}\sigma_f^2 (1+s) e^{-s} g_p$ | $\frac{5}{3}\sigma_f^2 e^{-s}\big((1+s)\delta_{pq}/\ell_p^2 - 5 g_p g_q\big)$ | $\frac{5\sigma_f^2}{3\ell_p^2}\,\delta_{pq}$ |
| **ARD Matérn-3/2** ($s = \sqrt{3}r$) | $-3\sigma_f^2 e^{-s} g_p$ | $3\sigma_f^2 e^{-s}\big(\delta_{pq}/\ell_p^2 - \frac{\sqrt{3}}{r} g_p g_q\big)$ | $\frac{3\sigma_f^2}{\ell_p^2}\,\delta_{pq}$ |

For Matérn-3/2, $|g_p g_q / r| \le r / (\ell_p \ell_q) \to 0$ as $r \to 0$, so
setting the off-diagonal factor to `0.0` at $r = 0$ is exact by continuity.

### 1.3 Analytical Log-Marginal-Likelihood Gradients

For $K_\theta = K(\theta) + \operatorname{diag}(\sigma_n^2, \sigma_g^2, \dots)$
and $\boldsymbol{\alpha} = K_\theta^{-1}\tilde{\mathbf{y}}$, Rasmussen & Williams
Eq. 5.9 yields:
$$\frac{\partial \log p(\mathbf{y} \mid X, \theta)}{\partial \theta_j} = \frac{1}{2} \operatorname{tr}\!\left((\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K_\theta^{-1}) \frac{\partial K_\theta}{\partial \theta_j}\right).$$

Parameterizing in log-space ($\theta = (\log \sigma_f^2, \log \ell_m, \log \sigma_n^2, \log \sigma_g^2)$)
guarantees positivity under bounded L-BFGS (`fit_mle`). Analytical gradients
are cross-checked against both 2nd-order central finite differences (`< 1e-6`)
and `broomstick-differentiation::ReverseTape` reverse-mode AD (`< 1e-12`).

---

## 2. Underflow-Safe `LogEI` & Exact 2D/3D `EHVI`

### 2.1 Cancellation-Free Laplace Continued Fraction for `LogEI`

For $Y \sim \mathcal{N}(\mu, \sigma^2)$ and standardized improvement
$z = (s(\mu - f^*) - \xi)/\sigma$, $\operatorname{EI} = \sigma \, h(z)$ with
$h(z) = z \Phi(z) + \phi(z) > 0$. For $z \le -4$, set $t = -z \ge 4$.
Mills' ratio admits Laplace's all-positive continued fraction:
$$R(t) = \frac{\Phi(-t)}{\phi(t)} = \frac{1}{t + C(t)}, \qquad C(t) = \cfrac{1}{t + \cfrac{2}{t + \cfrac{3}{t + \ddots}}} > 0.$$

Substituting $R(t)$ into $h(-t) = \phi(t)\big(1 - t R(t)\big)$ cancels the
subtraction algebraically:
$$1 - t R(t) = 1 - \frac{t}{t + C(t)} = \frac{C(t)}{t + C(t)} > 0.$$

Therefore, without any underflow or catastrophic cancellation for arbitrary $t \ge 4$:
$$\log \operatorname{EI} = \log \sigma - \frac{1}{2}\ln(2\pi) - \frac{t^2}{2} + \ln\!\left(\frac{C(t)}{t + C(t)}\right),$$
$$\frac{\partial \log \operatorname{EI}}{\partial \mu} = \frac{s}{\sigma \, C(t)}, \qquad \frac{\partial \log \operatorname{EI}}{\partial \sigma} = \frac{1}{\sigma}\left(1 + \frac{t}{C(t)}\right).$$

Since $C(t) > 0$ is strictly decreasing in $t$, $\log \operatorname{EI}$ is
strictly increasing in $s\mu$ and strictly increasing in $\sigma$ across the
entire floating-point range ($z \in [-10^6, +10^6]$).

### 2.2 Exact Disjoint Box Decomposition for 2D & 3D `EHVI`

In maximization coordinates above reference point $\mathbf{r} \in \mathbb{R}^M$,
the non-dominated improvement region $\mathcal{N} = [\mathbf{r}, +\infty)^M \setminus \bigcup_{\mathbf{p} \in \mathcal{P}} [\mathbf{r}, \mathbf{p}]$
partitions into disjoint axis-aligned cells $C_k = \prod_{m=1}^M [l_m^{(k)}, u_m^{(k)}]$
($P + 1$ horizontal strips in 2D; exact $z$-slab 2D cross-sections in 3D).
For independent posterior objectives $Y_m \sim \mathcal{N}(\mu_m, \sigma_m^2)$,
$$\operatorname{EHVI}(\boldsymbol{\mu}, \boldsymbol{\sigma}) = \sum_k \prod_{m=1}^M \Psi_1\!\big(l_m^{(k)}, u_m^{(k)}; \mu_m, \sigma_m\big),$$
where the 1D truncated expected length decomposes via
$$\max\!\big(0, \min(Y, u) - l\big) = \max(0, Y - l) - \max(0, Y - u) \implies \Psi_1(l, u; \mu, \sigma) = \operatorname{EI}_{\max}(\mu, \sigma; l) - \operatorname{EI}_{\max}(\mu, \sigma; u).$$

Because $\Psi_1 \ge 0$, $\partial_\mu \Psi_1 = \Phi(\frac{\mu-l}{\sigma}) - \Phi(\frac{\mu-u}{\sigma}) \ge 0$,
and $\partial_\sigma \Psi_1 = \phi(\frac{\mu-l}{\sigma}) - \phi(\frac{\mu-u}{\sigma})$,
both 2D and 3D `EHVI` and their exact gradients are closed-form and verified
against piecewise Gauss–Legendre quadrature to `< 1e-12` and QMC `qNEHVI`.

---

## 3. Active-Learning `AK-MCS` / `AK-SS` Stopping Bounds & Bichon `EFF`

- **Echard Sign-Misclassification Bound (`echard_u`):** For $g(x) \sim \mathcal{N}(\mu(x), \sigma^2(x))$
  and failure region $g(x) \le t$, the probability that the surrogate predicts
  the wrong sign of $g(x) - t$ is exactly $\Phi(-U(x))$ where $U(x) = |\mu(x) - t| / \sigma(x)$.
  Stopping when $\min_{x \in \mathcal{S}} U(x) \ge 2.0$ bounds every pool point's
  misclassification probability by $\Phi(-2) \approx 0.02275$.
- **Bichon `EFF` Exact Identity (`bichon_eff`):** Using the piecewise-linear identity
  $$\max(0, \varepsilon - |Y - t|) = \max(0, Y - (t - \varepsilon)) - 2\max(0, Y - t) + \max(0, Y - (t + \varepsilon)),$$
  we obtain $\operatorname{EFF} = \operatorname{EI}_{\max}(t - \varepsilon) - 2\operatorname{EI}_{\max}(t) + \operatorname{EI}_{\max}(t + \varepsilon)$
  with exact chain-rule total derivative $\frac{d\operatorname{EFF}}{d\sigma} = \partial_\sigma \operatorname{EFF} + \alpha \big[\Phi(\frac{\mu - (t-\varepsilon)}{\sigma}) - \Phi(\frac{\mu - (t+\varepsilon)}{\sigma})\big]$
  when $\varepsilon = \alpha \sigma$.

---

## 4. Wilkinson–Talbot–Heckbert Rescaling, Sheather–Jones KDE & DKW Bands

- **Scale-Invariant Nice Ticks (`broomstick-core::ticks`):** Before running the
  Talbot–Lin–Hanrahan (2010) branch-and-bound search over $(q, j, k, z)$, data
  bounds with $\max(|d_{\min}|, |d_{\max}|) > 10^{100}$ or $< 10^{-100}$ are
  rescaled by an exact power of $10^{\pm 200}$ so $d_{\max} - d_{\min}$ and
  coverage quadratics never overflow or underflow on subnormals (`1e-320`) or
  huge ranges (`1e+300`).
- **Sheather–Jones Plug-in KDE (`broomstick-stats::viz::kde_1d`):** Solves the
  asymptotic MISE fixed-point equation $h = \big((2\sqrt{\pi} \, n \, \hat{S}_D(\alpha(h)))^{-1}\big)^{1/5}$
  by bracketed bisection with 256-bin linear binning for $n > 256$, and pads the
  auto-grid by $\pm 4.5 h$ (capturing $1 - 2\Phi(-4.5) > 0.999993$ of each Gaussian
  kernel so trapezoidal integration equals $1.0 \pm 10^{-4}$).
- **Simultaneous DKW Confidence Envelopes (`qq_plot_points`, `ecdf_bands`):**
  By Massart's tight constant for the Dvoretzky–Kiefer–Wolfowitz inequality,
  $$P\!\left(\sup_{x \in \mathbb{R}} |\hat{F}_n(x) - F(x)| > d_{n,\alpha}\right) \le 2 \exp(-2 n d_{n,\alpha}^2) = \alpha \quad \text{for } d_{n,\alpha} = \sqrt{\frac{\ln(2/\alpha)}{2n}},$$
  giving distribution-free simultaneous $(1-\alpha)$ envelopes valid for every $n \ge 1$.

---

## 5. Marching-Squares Asymptotic Decider & Zero-Leak Topological Stitching

For every grid cell $[x_i, x_{i+1}] \times [y_j, y_{j+1}]$ with corner values
$(v_{00}, v_{10}, v_{11}, v_{01})$:

1. **Bilinear Saddle Disambiguation (Nielson & Hamann 1991):** In the two
   ambiguous saddle masks (`5` and `10`), the bilinear interpolant
   $B(u, v) = (1-u)(1-v)v_{00} + u(1-v)v_{10} + uv v_{11} + (1-u)v v_{01}$
   has hyperbolic level sets whose asymptotes intersect at the unique saddle
   height
   $$v_{\text{saddle}} = \frac{v_{00} v_{11} - v_{10} v_{01}}{v_{00} + v_{11} - v_{10} - v_{01}}.$$
   Comparing $v_{\text{saddle}} \ge c$ selects the unique non-intersecting edge
   pairing matching the true bilinear topology.
2. **Zero-Leak Topological Stitching:** Every crossing point is keyed by its
   exact integer grid edge `GridEdgeId::{Horizontal(ix, iy), Vertical(ix, iy)}`.
   Because every interior edge separates exactly two cells whose shared endpoints
   receive identical `v >= level` classifications, every interior crossed edge has
   graph degree **2** (and every boundary crossed edge has degree **1**). By
   Euler's decomposition of degree-$\le 2$ graphs, tracing all degree-1 paths
   followed by remaining degree-2 components partitions all segments into exact
   maximal open paths and closed simple loops with **zero topological leaks**.

---

## 6. Formal Verification & Fuzzing Inventory (`scripts/verify_formal.py`)

- **17 `#[cfg(kani)]` harnesses** across `broomstick-core` (6), `broomstick-interval` (5), `broomstick-views` (2), and `broomstick-roots` (4).
- **7 `cargo-fuzz` targets** under `fuzz/fuzz_targets/`:
  `interval_decimal`, `aaa_rational`, `pot_mle`, `continuation`, `gek`, `ticks`, and `marching_squares`.
- Execute live on Linux/WSL2 `x86_64` via `python3 scripts/verify_formal.py`
  (and benchmark live Zen 5 `AVX-512F` throughput via
  `cargo bench --features full --bench numerics`).
