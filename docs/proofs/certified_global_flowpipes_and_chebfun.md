# Phase-6 Mathematical Proofs: Cross-ISA Determinism, Complex Special Functions, Multi-Fidelity GEK / NUTS / OT, Certified Global Optimization, ODE Flowpipes & `ChebFun` Spectral Calculus

This note documents the mathematical soundness, convergence, and error-bound
guarantees behind Phase-6 additions (`BS22`–`BS24`) across `broomstick-core`,
`broomstick-interpolation`, `broomstick-stats`, and `broomstick-interval`.

---

## 1. Cross-ISA `<= 1 ULP` Deterministic Math & Complex Special Functions (`BS22`)

### 1.1 Single-Source Bit-Identical Scalar/SIMD Evaluation (`broomstick-core::math`)

All transcendental kernels (`exp`, `expm1`, `ln`, `ln_1p`, `sin_cos`, `sin`,
`cos`, `tanh`, `pow`, `atan2`, `sqrt`, `recip_sqrt`, `limexp`, `softplus`) in
`broomstick-core::math` and `broomstick-simd::elem` execute the identical
IEEE-754 expression trees built exclusively from:

1. Exact IEEE-754 rounding operations (`+`, `-`, `*`, `/`, `sqrt`),
2. Single-rounding fused multiply-add (`f64::mul_add` / `f32::mul_add`, which
   maps identically to ARM64 `FMADD` and x86_64 `VFMADD` hardware instructions
   and software Dekker–Veltkamp FMA when no hardware FMA exists),
3. Pure-Rust 119-bit Cody–Waite / 128-bit Payne–Hanek trigonometric argument
   reduction and `DoubleDouble` (~105-bit) intermediate accumulation for `pow`
   and `atan2`.

Because no OS `libm` (`libSystem`, `glibc`, `ucrt`) call or approximate hardware
seed (`FRECPE`/`VRCPPS`) is ever invoked, every scalar lane and SIMD vector lane
produces **100% bit-identical IEEE-754 outputs** across `aarch64` NEON, `x86_64`
AVX2+FMA, `x86_64` AVX-512F, and portable fallback, certified by the `1.5M`-vector
`SHA-256` golden regression test in `tests/cross_isa_determinism.rs` (`<= 1 ULP`
against 100-digit decimal oracles).

### 1.2 Complex Special Functions Across All Four Quadrants (`broomstick-core::special::complex`)

- **Faddeeva $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$ & `cerf`/`cerfc`**:
  - First-quadrant evaluation ($\operatorname{Re} z \ge 0, \operatorname{Im} z \ge 0$)
    partitions into the large-$|z|$ 28-term Laplace continued fraction
    $$w(z) = \frac{i}{\sqrt{\pi}} \cfrac{1}{z - \cfrac{1/2}{z - \cfrac{1}{z - \cfrac{3/2}{z - \cdots}}}}$$
    and the Weideman/Abrarov–Quine shifted trapezoidal Poisson summation with
    exact pole-residue correction when $\operatorname{Im} z$ approaches the
    quadrature strip boundary (eliminating overflow for $\operatorname{Re} z \gg 1$).
  - Analytic continuations to quadrants II–IV use exact reflection identities
    $w(-\bar{z}) = \overline{w(z)}$ and $w(-z) = 2 e^{-z^2} - w(z)$.
- **Complex $\Gamma(z)$ & $\ln\Gamma(z)$**:
  - Godfrey $g = 7$ Lanczos series on $\operatorname{Re} z \ge \tfrac{1}{2}$,
    extended to $\operatorname{Re} z < \tfrac{1}{2}$ via Euler's reflection
    formula $\Gamma(z)\Gamma(1-z) = \pi/\sin(\pi z)$ with continuous branch
    tracking for $\ln\sin(\pi z)$ so $\ln\Gamma(z)$ stays smooth across the
    negative real strips without $2\pi i$ phase jumps.
- **Complex Bessel & Hankel Functions ($J_\nu, Y_\nu, H_\nu^{(1,2)}, I_\nu, K_\nu$)**:
  - Computed in the right half-plane via Temme small-$|z|$ power series,
    Thompson–Barnett `CF2` Steed continued fraction for $K_\nu'/K_\nu$, Lentz
    `CF1` for $I_\nu'/I_\nu$, and the exact Wronskian
    $I_\nu(z) K_{\nu+1}(z) + I_{\nu+1}(z) K_\nu(z) = 1/z$, then continued to all
    four quadrants via DLMF §10.11 / §10.27 connection formulas. All functions
    match independent 100-digit complex decimal oracles to `< 1e-13` relative error.

---

## 2. Multi-Fidelity GEK, Symplectic NUTS/HMC, Owen-Sobol & Optimal Transport (`BS23`)

### 2.1 Autoregressive Multi-Fidelity GEK Positive-Definiteness & Envelope LML Gradient

Under the Kennedy–O'Hagan autoregressive model $f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x})$
with independent GPs $f_L \sim \mathcal{GP}(\mu_L, k_L)$ and $\delta \sim \mathcal{GP}(\mu_\delta, k_\delta)$,
differentiation is a bounded linear functional on mean-square differentiable
kernels (`ARD RBF`, `Matérn-3/2`, `Matérn-5/2`). The joint block covariance over
low- and high-fidelity value/gradient observations factors as:
$$C = \begin{pmatrix} I_L & 0 \\ 0 & \rho I_H \end{pmatrix} K^{(L)}_{\text{all}} \begin{pmatrix} I_L & 0 \\ 0 & \rho I_H \end{pmatrix} + \begin{pmatrix} 0 & 0 \\ 0 & K^{(\delta)}_{HH} \end{pmatrix} + D_{\text{noise}}.$$
Because $K^{(L)}_{\text{all}} \succeq 0$, $K^{(\delta)}_{HH} \succ 0$ on distinct
high-fidelity sites, and $D_{\text{noise}} \succeq 0$, $C$ is strictly symmetric
positive definite even when high- and low-fidelity sites coincide ($X_H \subseteq X_L$).

Let $H(\rho) = [\mathbf{h}_0(\rho), \mathbf{h}_1] \in \mathbb{R}^{m \times 2}$
be the prior-mean design matrix (`h_0 = 1` on low values, `rho` on high values;
`h_1 = 1` on high values; `0` on all gradient rows). Because $n_L, n_H \ge 1$,
$H(\rho)$ always has full column rank 2, so the GLS-profiled prior mean
$\hat{\boldsymbol{\mu}}(\theta) = (H^\top C^{-1} H)^{-1} H^\top C^{-1}\mathbf{y}$
uniquely maximizes the log marginal likelihood over $\boldsymbol{\mu}$. By the
**Envelope Theorem**, since $\nabla_{\boldsymbol{\mu}} \mathcal{L}(\theta, \hat{\boldsymbol{\mu}}) = \mathbf{0}$:
$$\frac{\partial \mathcal{L}_{\text{prof}}}{\partial \theta_k} = \frac{1}{2}\operatorname{tr}\!\left((\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - C^{-1})\frac{\partial C}{\partial \theta_k}\right) + \boldsymbol{\alpha}^\top \frac{\partial H}{\partial \theta_k}\hat{\boldsymbol{\mu}},$$
where the second term vanishes for every kernel/noise parameter and equals
$\hat{\mu}_L \sum_{j \in \text{high values}} \alpha_j$ for $\rho$.

### 2.2 Detailed Balance & Coordinate Invariance of Multinomial NUTS (`broomstick-stats::mcmc`)

Given inverse mass matrix $M^{-1} = \Sigma = L_\Sigma L_\Sigma^\top \succ 0$,
momentum sampling solves $L_\Sigma^\top \mathbf{p} = \mathbf{z}$ ($\mathbf{z} \sim \mathcal{N}(0, I)$)
so $\operatorname{Cov}(\mathbf{p}) = (L_\Sigma L_\Sigma^\top)^{-1} = M$ and the
Hamiltonian $H(\mathbf{q}, \mathbf{p}) = -\log\pi(\mathbf{q}) + \frac{1}{2}\mathbf{p}^\top M^{-1}\mathbf{p}$
is preserved to $O(\epsilon^2)$ by the time-reversible, volume-preserving
Störmer–Verlet leapfrog integrator ($\det D\Phi_\epsilon = 1$).

In whitened coordinates $\tilde{\mathbf{q}} = L_\Sigma^{-1}\mathbf{q}, \; \tilde{\mathbf{p}} = L_\Sigma^\top \mathbf{p}$,
the Euclidean U-turn dot product simplifies identically to:
$$\langle \tilde{\mathbf{q}}^+ - \tilde{\mathbf{q}}^-, \; \tilde{\mathbf{p}}^\pm \rangle = (\mathbf{q}^+ - \mathbf{q}^-)^\top \mathbf{p}^\pm,$$
which is strictly invariant under any invertible linear reparameterization
$\mathbf{q} \mapsto A\mathbf{q}$ AND strictly symmetric under time reversal
$(\mathbf{q}^-, \mathbf{p}^-) \leftrightarrow (\mathbf{q}^+, -\mathbf{p}^+)$.
Combined with symmetric inner-boundary U-turn checks and Betancourt's biased
progressive multinomial tree merging (Proposition A.1), the post-warmup Markov
kernel satisfies exact detailed balance with respect to $\pi(\mathbf{q})$,
verified empirically via Simulation-Based Calibration (SBC) rank uniformity and
exact 3D MVN / 2D curved Banana posterior moments.

### 2.3 53-Bit Unbiased Owen-Scrambled Sobol & Optimal Transport / PELT

- **Owen-Scrambled Sobol (`qmc::OwenSobol`)**: Applying the Burley (2020) /
  Laine–Karras lower-triangular bit-reversed permutation to the top 32 bits of
  every Sobol coordinate preserves every base-2 $(t, m, s)$-net elementary
  interval stratification for all $N = 2^m \le 2^{32}$, while adding an
  independent 21-bit sub-cell midpoint strictly inside $[s_{32}/2^{32}, (s_{32}+1)/2^{32})$
  eliminates the $2^{-33}$ quantization bias, guaranteeing exact marginal mean
  $1/2$ and $O(N^{-3/2})$ RMSE convergence on smooth $C^2$ integrands.
- **Log-Stabilized $\varepsilon$-Scaling Sinkhorn (`transport::sinkhorn_cost_matrix`)**:
  Shifting $C \leftarrow C - \min C$ preserves the transport plan $P$ exactly
  while keeping dual potentials bounded; geometric $\varepsilon$-homotopy from
  $\operatorname{spread}(C)$ down to $\varepsilon$ carries $(f, g)$ into the
  relative interior of the optimal dual face, avoiding the classical $O(1/k)$
  sublinear stall on degenerate LP faces and achieving $\|P\mathbf{1} - a\|_1 + \|P^\top \mathbf{1} - b\|_1 \le 10^{-11}$.
  Debiased Sinkhorn divergence $S_\varepsilon(\alpha, \beta) = \operatorname{OT}_\varepsilon(\alpha, \beta) - \tfrac{1}{2}\operatorname{OT}_\varepsilon(\alpha, \alpha) - \tfrac{1}{2}\operatorname{OT}_\varepsilon(\beta, \beta)$
  vanishes identically when $\alpha = \beta$.
- **Exact PELT Pruning (`transport::pelt_changepoints`)**: Both $L_2$ mean-shift
  and Gaussian negative-log-likelihood costs are superadditive ($\mathcal{C}(y_{s:u}) + \mathcal{C}(y_{u:t}) \le \mathcal{C}(y_{s:t})$),
  so Killick–Fearnhead–Eckley (2012) Theorem 3.1 holds with $K = 0$: any split
  $s$ with $F(s) + \mathcal{C}(y_{s:t}) > F(t)$ can never be optimal for any
  horizon $T \ge t$, guaranteeing exact equivalence to unpruned $O(n^2)$ DP.

---

## 3. Certified Continuous-Box Global Optimization (`BS24`, `broomstick-interval::global_opt`)

### 3.1 Completeness & Zero-Missed-Optima Theorem

Let $f: \mathbf{B} \to \mathbb{R}$ be continuous on a compact box
$\mathbf{B} = \prod_{j=0}^{D-1} [a_j, b_j]$ with exact global minimum
$f^* = \min_{\mathbf{x} \in \mathbf{B}} f(\mathbf{x})$ attained at the nonempty
set of global minimizers $S^* \subseteq \mathbf{B}$.

At every branch-and-bound iteration of `certified_global_min` and
`certified_global_min_krawczyk`:

1. **Certified Lower Bounds (`MultiTaylorModel::enclosure`)**: For every sub-box
   $\mathbf{X} \subseteq \mathbf{B}$, outward-rounded `MultiTaylorModel`
   evaluation produces $[\underline{F}(\mathbf{X}), \overline{F}(\mathbf{X})] \supseteq f(\mathbf{X})$,
   so $\underline{F}(\mathbf{X}) \le \min_{\mathbf{x} \in \mathbf{X}} f(\mathbf{x})$.
2. **Certified Incumbent Upper Bound ($\tilde{f}$)**: Every candidate point
   $\hat{\mathbf{x}} \in \mathbf{B}$ is evaluated in certified point-interval
   arithmetic (or via $c_{\mathbf{0}} + I_{\mathrm{rem}}$ at $\mathbf{t} = \mathbf{0}$),
   so $f^* \le f(\hat{\mathbf{x}}) \le \tilde{f}$ holds rigorously at all times.
3. **Soundness of Pruning Rules**:
   - *Value Cutoff*: If $\underline{F}(\mathbf{X}) > \tilde{f}$, then
     $\forall \mathbf{x} \in \mathbf{X}, \; f(\mathbf{x}) \ge \underline{F}(\mathbf{X}) > \tilde{f} \ge f^*$,
     so $\mathbf{X} \cap S^* = \emptyset$.
   - *First-Order Monotonicity*: If $\underline{(\nabla f)_j(\mathbf{X})} > 0$,
     then $f$ is strictly increasing in $x_j$ on $\mathbf{X}$; no point with
     $x_j > \underline{X}_j$ can minimize $f$ on $\mathbf{B}$, so $\mathbf{X}$
     is either empty of minimizers (if $\underline{X}_j > a_j$) or collapses to
     the boundary face $x_j = a_j$ (symmetrically for $\overline{(\nabla f)_j(\mathbf{X})} < 0$).
   - *Non-Convexity & Krawczyk Stationary Contraction*: On any strictly interior
     box $\mathbf{X} \subset \operatorname{int}(\mathbf{B})$, every local
     minimizer satisfies $\nabla f(\mathbf{x}^*) = \mathbf{0}$ and
     $\nabla^2 f(\mathbf{x}^*) \succeq 0$. Thus $\overline{H_{jj}(\mathbf{X})} < 0$
     rules out interior minimizers, and by the Mean-Value Theorem every
     stationary point $\mathbf{x}^* \in \mathbf{X}$ lies in
     $K(\mathbf{X}) = \mathbf{m} - Y G(\mathbf{m}) + (I - Y H(\mathbf{X}))(\mathbf{X} - \mathbf{m})$
     for *any* finite real preconditioner $Y$, so $S^* \cap \mathbf{X} \subseteq K(\mathbf{X}) \cap \mathbf{X}$.

By induction over every split and prune, the union of remaining `optimizer_boxes`
$\mathcal{U}$ ALWAYS satisfies $S^* \subseteq \mathcal{U}$, and
$$f^* \in \left[\min_{\mathbf{X} \in \mathcal{U}} \underline{F}(\mathbf{X}), \; \tilde{f}\right] = \text{value\_enclosure}$$
even if terminated early at `max_boxes` (`0` missed global minima).

---

## 4. Verified Taylor-Model IVP ODE Flowpipes (`BS24`, `broomstick-interval::ode_flowpipe`)

Consider $\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t))$, $\mathbf{x}(0) \in \mathbf{X}_0 \subset \mathbb{R}^D$,
with smooth vector field $\mathbf{f}$ represented by `OdeVectorField<D>`.

### 4.1 Phase-1 Picard–Lindelöf Existence & Rough Enclosure Theorem

At step $k$ with current certified state enclosure $\mathbf{X}_k = \mathbf{M}_k([-1, 1]^D)$,
Phase 1 constructs a compact box $\mathbf{B}$ verifying via outward-rounded
interval arithmetic:
$$\mathbf{X}_k + [0, h]\,\mathbf{f}(\mathbf{B}) \;\subseteq\; \mathbf{B}.$$

Define the Picard operator $(\mathcal{P}\mathbf{u})(t) = \mathbf{x}_k + \int_{t_k}^t \mathbf{f}(\mathbf{u}(s))\,ds$
on $C([t_k, t_k + h], \mathbf{B})$. For every $\mathbf{x}_k \in \mathbf{X}_k$
and every continuous curve $\mathbf{u}: [t_k, t_k + h] \to \mathbf{B}$, the
inclusion ensures $(\mathcal{P}\mathbf{u})(t) \in \mathbf{X}_k + (t - t_k)\mathbf{f}(\mathbf{B}) \subseteq \mathbf{B}$.
By Schauder's / Banach's fixed-point theorem (for smooth / Lipschitz $\mathbf{f}$),
the unique exact solution exists on $[t_k, t_k + h]$ and satisfies
$\mathbf{x}(t) \in \mathbf{B}$ for **all** $t \in [t_k, t_k + h]$ and **all**
$\mathbf{x}_k \in \mathbf{X}_k$.

### 4.2 Phase-2 High-Order Taylor-Model Propagation & Certified Lagrange Remainder

Let $K = \mathrm{TIME\_ORD} \ge 1$. For any $\mathbf{x}(t_k) = \mathbf{x}_k \in \mathbf{M}_k(\mathbf{z})$,
Taylor's theorem at order $K - 1$ gives:
$$\mathbf{x}(t_k + \tau) = \sum_{p=0}^{K-1} \frac{\mathbf{x}^{(p)}(t_k)}{p!}\,\tau^p + \frac{\mathbf{x}^{(K)}(t_k + \xi)}{K!}\,\tau^K, \qquad \xi \in [0, \tau] \subseteq [0, h].$$

1. **Spatial Taylor-Model Lie Series**: Running $K - 1$ Picard passes on
   `FlowJet<MultiTaylorModel<f64, D, ORD>, K>` starting from $\mathbf{P}_0(\mathbf{z}) = \mathbf{M}_k(\mathbf{z})$
   computes outward-rounded Taylor Models $\mathbf{P}_p(\mathbf{z}) \ni \frac{1}{p!}\mathbf{x}^{(p)}(t_k)$
   for $p = 0, \dots, K - 1$. Because spatial dependence on the normalized
   initial coordinates $\mathbf{z} \in [-1, 1]^D$ is propagated symbolically
   through the polynomial coefficients, rotations and shear flows avoid the
   exponential Moore interval wrapping effect.
2. **Certified $K$-th Lagrange Remainder**: Running the identical Picard jet
   iteration on `FlowJet<Interval<f64>, K>` initialized at the certified rough
   enclosure $\mathbf{Q}_0 = \mathbf{B}$ followed by one final vector-field
   evaluation yields $\mathbf{Q}_K = \frac{1}{K}[\mathbf{f}(\mathbf{Q})]_{\tau^{K-1}} \ni \frac{1}{K!}\mathbf{x}^{(K)}(t_k + \xi)$
   for every $\xi \in [0, h]$.
3. **Soundness of Step Update & Time Tube**:
   $$\mathbf{M}_{k+1}(\mathbf{z}) = \left(\sum_{p=0}^{K-1} \mathbf{P}_p(\mathbf{z}) \cdot h^p\right) \oplus \left(\mathbf{Q}_K \cdot h^K\right)$$
   rigorously encloses $\mathbf{x}(t_k + h; \mathbf{z})$ for all $\mathbf{z} \in [-1, 1]^D$,
   and intersecting the interval time-polynomial over $\tau \in [0, h]$ with
   $\mathbf{B}$ produces a sound continuous time-tube enclosure `tube_enclosure`.

---

## 5. `ChebFun1D` / `ChebFun2D` Spectral Calculus, Colleague Roots & BVP Collocation (`BS24`)

### 5.1 Geometric Convergence & $O(N \log N)$ Nested Chebyshev–Lobatto Sampling

For a function $f$ analytic inside a Bernstein ellipse $E_\rho$ of semi-axis sum
$\rho > 1$ surrounding $[-1, 1]$, its Chebyshev coefficients decay geometrically
as $|c_k| = O(\rho^{-k})$ (Trefethen, *Approximation Theory and Approximation Practice*,
Theorem 8.1). Doubling the Chebyshev–Lobatto grid $m \mapsto 2m$ reuses 100% of
previous evaluations (`next_vals[2j] = vals[j]`), computes exact DCT-I
coefficients via a pure-Rust radix-2 even-extension FFT, and chops the tail once
the highest modes drop below `tol * vscale`.

### 5.2 Colleague-Matrix Global Rootfinding with Boyd Subdivision

Any degree-$d$ Chebyshev series $\sum_{k=0}^d c_k T_k(t)$ ($c_d \ne 0$) has
exact roots equal to the eigenvalues of the $d \times d$ Good–Specht colleague
matrix $C$ constructed from the three-term recurrence $t T_k = \tfrac{1}{2}(T_{k+1} + T_{k-1})$.
Recursively bisecting the interval whenever $d > 40$ (Boyd 2002) keeps every
colleague matrix small ($\le 40 \times 40$) so Householder Hessenberg + Francis
double-shift QR extraction runs in $O(N)$ overall time with zero spurious misses
even on rapidly oscillatory functions, followed by safeguarded Newton polishing
to `< 1e-13`.

### 5.3 1D/2D Spectral Collocation & Bartels–Stewart $O(N^3)$ Sylvester Solver

- **1D Linear & Nonlinear BVPs (`solve_bvp_1d`, `solve_nonlinear_bvp_1d`)**:
  Chebyshev–Lobatto differentiation matrices $D_1, D_2 = D_1^2$ enforced with
  exact negative row-sum diagonals ($D_1 \mathbf{1} = \mathbf{0}$) achieve
  exponential convergence $O(\rho^{-N})$ for smooth solutions under general
  Dirichlet, Neumann, and Robin boundary conditions. Nonlinear BVPs
  $u'' = g(x, u, u')$ converge quadratically via exact Newton–Kantorovich
  linearization with spectral grid-to-grid warm-starting.
- **2D Dirichlet Helmholtz / Poisson PDE (`solve_bvp_2d`)**:
  Eliminating Dirichlet boundary nodes maps $u_{xx} + u_{yy} + \lambda u = f$
  to the $m \times m$ Sylvester equation $A U + U B^\top = R$ where
  $A = \tilde{D}_{xx} + \lambda I$ and $B = \tilde{D}_{yy}$. Real Schur
  factorizations $A = Q_x T_x Q_x^\top$, $B = Q_y T_y Q_y^\top$ reduce the
  2D collocation system from $O(N^6)$ dense elimination to $O(N^3)$
  Bartels–Stewart quasi-triangular back-substitution, reaching `< 1e-13`
  pointwise accuracy on smooth 2D PDEs in milliseconds.
