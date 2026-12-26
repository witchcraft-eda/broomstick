# Phase 3 Proofs: Rare-Event Yield, Smooth Compact-Model Primitives, AAA Rational Approximation, Monotone N-D Tables & Multivariate Taylor Models

This technical proof note documents the mathematical foundations, stability
invariants, and error bounds for Broomstick Phase 3 (`BS11`–`BS14`):

1. High-sigma rare-event estimation, copulas, and EVT tail quantiles (`broomstick-stats`),
2. Overflow-safe $C^\infty$/$C^2$ compact-model smoothing primitives (`broomstick-core::smooth`),
3. QR-safeguarded Anderson acceleration `AA(m)` and Keller pseudo-arclength continuation (`broomstick-roots`),
4. AAA barycentric rational approximation, pole-residue extraction, and LHP stability filtering (`broomstick-interpolation::rational`),
5. Bernstein–Bézier shape-preserving 2D/3D monotone Hermite tables and Smolyak sparse Chebyshev grids (`broomstick-interpolation`),
6. Certified multivariate Taylor Models `MultiTaylorModel<F, D, ORD>` (`broomstick-interval::multi_taylor`),
7. Mechanized `#[cfg(kani)]` formal verification harness expansion.

---

## 1. High-Sigma Rare-Event Yield, EVT Tails & Correlated Copulas (`broomstick-stats`)

### 1.1 Smooth $\xi \to 0$ Limit & Cancellation-Free Survival Quantiles of GPD and GEV

For the Generalized Pareto Distribution $\mathrm{GPD}(\mu, \sigma, \xi)$ with
$z = (x - \mu)/\sigma \ge 0$, the exact survival function is
$$S(x) = \begin{cases} (1 + \xi z)^{-1/\xi}, & \xi \neq 0, \\ e^{-z}, & \xi = 0. \end{cases}$$
Evaluating $\ln S(x) = -\frac{\ln(1 + \xi z)}{\xi}$ via `ln_1p(xi * z) / xi`
and transitioning smoothly to the Taylor series
$$-\frac{\ln(1 + u)}{u} = -1 + \frac{u}{2} - \frac{u^2}{3} + \frac{u^3}{4} - \cdots \qquad (u = \xi z, \; |u| < 10^{-7})$$
eliminates $0/0$ cancellation as $\xi \to 0$. Conversely, for deep survival
probabilities $q \in [10^{-12}, 10^{-3}]$, `sf_quantile(q)` computes
$$Q_S(q) = \mu + \sigma \frac{\exp(-\xi \ln q) - 1}{\xi} = \mu + \sigma \frac{\operatorname{expm1}(-\xi \ln q)}{\xi}$$
directly from $q$ rather than $1 - q$, preserving full 53-bit significand
precision down to $q = 10^{-12}$ (and below $10^{-300}$) where $1 - q$ would
round identically to `1.0`. The GEV distribution applies the identical
`expm1`/`ln_1p` transformation to $-\ln(-\ln(1 - q)) = -\ln(-\operatorname{ln\_1p}(-q))$.

### 1.2 Exact Clopper–Pearson Binomial Yield Intervals

For $k$ failures in $n$ independent trials ($0 \le k \le n$) at confidence
$1 - \alpha$, the exact Clopper–Pearson two-sided interval $[p_L, p_U]$
satisfies
$$\sum_{j=k}^n \binom{n}{j} p_L^j (1 - p_L)^{n-j} = \frac{\alpha}{2}, \qquad \sum_{j=0}^k \binom{n}{j} p_U^j (1 - p_U)^{n-j} = \frac{\alpha}{2}.$$
By the regularized incomplete beta identity $I_p(k, n - k + 1) = \Pr[\mathrm{Bin}(n, p) \ge k]$,
the exact endpoints are $p_L = I^{-1}_{\alpha/2}(k, n - k + 1)$ (for $k > 0$,
else $0$) and $p_U = 1 - I^{-1}_{\alpha/2}(n - k, k + 1)$ (for $k < n$, else
$1$). Because `broomstick_core::special::betaincinv` is verified to 140-digit
reference oracles, Clopper–Pearson guarantees conservative coverage
$\Pr[p \in [p_L, p_U]] \ge 1 - \alpha$ for all $p \in [0, 1]$ and all $n \ge 1$.

### 1.3 Unbiasedness & Variance Reduction of Importance Sampling, Subset Simulation, and Line Sampling

Let $\mathbf{U} \sim \mathcal{N}(\mathbf{0}, I_d)$ and failure domain
$F = \{ \mathbf{u} \in \mathbb{R}^d : g(\mathbf{u}) \le 0 \}$ with exact failure
probability $P_f = \mathbb{E}_\phi[\mathbf{1}_F(\mathbf{U})]$.

1. **Importance Sampling (Single Shift & Gaussian Mixture):** For any proposal
   density $q(\mathbf{u}) = \sum_{m=1}^M w_m \phi(\mathbf{u} - \boldsymbol{\mu}_m)$
   with $w_m > 0, \sum w_m = 1$, the likelihood ratio is
   $$L(\mathbf{u}) = \frac{\phi(\mathbf{u})}{q(\mathbf{u})} = \left(\sum_{m=1}^M w_m \exp\!\left(\boldsymbol{\mu}_m^\top \mathbf{u} - \tfrac{1}{2}\|\boldsymbol{\mu}_m\|_2^2\right)\right)^{-1},$$
   evaluated via log-sum-exp shift for overflow immunity. Then
   $\hat{P}_{\mathrm{IS}} = \frac{1}{N} \sum_{i=1}^N \mathbf{1}_F(\mathbf{u}_i) L(\mathbf{u}_i)$
   is strictly unbiased ($\mathbb{E}_q[\hat{P}_{\mathrm{IS}}] = P_f$). For a
   linear $6\sigma$ half-space $g(\mathbf{u}) = \beta - \boldsymbol{\alpha}^\top \mathbf{u}$
   ($\beta = 6, P_f = \Phi(-6) \approx 9.866 \times 10^{-10}$) shifted to the
   MPP $\boldsymbol{\mu}^* = \beta \boldsymbol{\alpha}$,
   $$\operatorname{Var}_q(\mathbf{1}_F L) = \mathbb{E}_q[\mathbf{1}_F L^2] - P_f^2 = e^{\beta^2} \Phi(-2\beta) - \Phi(-\beta)^2 \approx \frac{\beta \sqrt{\pi}}{2} P_f^2 \implies \mathrm{CoV}(\hat{P}_{\mathrm{IS}}) \approx \sqrt{\frac{5.3}{N}},$$
   yielding $> 10^8\times$ variance reduction over crude Monte Carlo ($\mathrm{CoV} \approx 3.2 \times 10^4 / \sqrt{N}$).
2. **Au–Beck Subset Simulation:** Factorizing $F = F_m \subset \cdots \subset F_1$
   with conditional levels $\Pr(F_k \mid F_{k-1}) = p_0 \in (0, 1)$ gives
   $P_f = \Pr(F_1) \prod_{k=2}^m \Pr(F_k \mid F_{k-1})$. Component-wise Modified
   Metropolis–Hastings leaves $\mathcal{N}(\mathbf{0}, I_d)\big|_{F_{k-1}}$
   strictly invariant (since each 1D symmetric proposal satisfies detailed balance
   $\phi(u'_j)/\phi(u_j) = \exp(\frac{1}{2}(u_j^2 - u_j'^2))$ and rejects
   outside $F_{k-1}$). Chain autocorrelation is accounted for explicitly via
   the Au–Beck $\gamma_k$ factor in the reported CoV.
3. **Line Sampling (Koutsourelakis et al.):** Decomposing
   $\mathbf{U} = c \boldsymbol{\alpha} + \mathbf{U}_\perp$ with unit direction
   $\boldsymbol{\alpha}$ and orthogonal Gaussian $\mathbf{U}_\perp \perp \boldsymbol{\alpha}$,
   Rao–Blackwellization integrates the 1D component along $\boldsymbol{\alpha}$
   analytically:
   $$P_f = \mathbb{E}_{\mathbf{U}_\perp}\!\left[\Phi(-c^*(\mathbf{U}_\perp))\right], \qquad g(c^* \boldsymbol{\alpha} + \mathbf{U}_\perp) = 0.$$
   When $g$ is linear, $c^*(\mathbf{U}_\perp) \equiv \beta$ is constant so the
   estimator variance is identically **zero**; for weakly curved limit states,
   pairing $\mathbf{U}_\perp$ with QMC Sobol sequences gives near-$O(N^{-1})$
   convergence.

---

## 2. Overflow-Safe $C^\infty$ / $C^2$ Compact-Model Smoothing (`broomstick-core::smooth`)

### 2.1 Cancellation-Free Rationalization & Derivative Bounds

Let $r = \sqrt{d^2 + \varepsilon^2}$ computed via `scale = max(|d|, |eps|)` so
$r = \text{scale} \cdot \sqrt{(d/\text{scale})^2 + (\varepsilon/\text{scale})^2}$
never overflows or underflows for $|d| \le \text{MAX}$.

- **Hyperbolic `smooth_max(a, b, eps)`:** Setting $d = a - b$,
  $$\frac{a + b + r}{2} = \begin{cases} a + \dfrac{\varepsilon^2}{2(r + d)}, & d \ge 0, \\[6pt] b + \dfrac{\varepsilon^2}{2(r - d)}, & d < 0. \end{cases}$$
  In both branches the denominator is $\ge r > 0$, eliminating subtractive
  cancellation for $|d| = 10^6$ while preserving exact algebraic equivalence
  (so forward AD `Dual`/`HyperDual`/`Taylor` and `complex_step` differentiate
  the rationalized branch without precision loss). Its analytical derivative is
  $$\frac{\partial}{\partial a}\operatorname{smooth\_max}(a, b, \varepsilon) = \frac{1}{2}\left(1 + \frac{d}{r}\right) = \frac{\varepsilon^2}{2 r (r - d)} \quad (d < 0) \in (0, 1).$$
- **BSIM/PSP `smooth_hyp_clamp(x, x_sat, delta)`:** With $u = x_{\text{sat}} - x - \delta$
  and $c = 4 \delta x_{\text{sat}} \ge 0$, $r = \sqrt{u^2 + c}$ satisfies:
  $$f(x) = x_{\text{sat}} - \frac{u + r}{2} = \begin{cases} x_{\text{sat}} - \dfrac{u + r}{2}, & u \ge 0, \\[6pt] x_{\text{sat}} - \dfrac{c}{2(r - u)}, & u < 0. \end{cases}$$
  At $x = 0$, $u = x_{\text{sat}} - \delta$ gives $u^2 + c = (x_{\text{sat}} + \delta)^2$,
  hence $r = x_{\text{sat}} + \delta$ and $f(0) = x_{\text{sat}} - \frac{2 x_{\text{sat}}}{2} = 0$
  identically. For all $x \in \mathbb{R}$, $f'(x) = \frac{1}{2}(1 + u/r) \in (0, 1)$,
  $f''(x) = -\frac{c}{2 r^3} \le 0$ (strictly concave), and $f(x) < x_{\text{sat}}$.
- **$C^2$ Linear-Asymptotic `smooth_exp_lim(x, x_max)`:**
  $$E(x) = \begin{cases} e^x, & x \le x_{\max}, \\[4pt] e^{x_{\max}}\!\left(1 + d + \dfrac{d^2}{2(1 + d)}\right), & d = x - x_{\max} > 0. \end{cases}$$
  Differentiating the $d > 0$ tail explicitly gives:
  $$E'(x) = e^{x_{\max}}\!\left(\frac{3}{2} - \frac{1}{2(1 + d)^2}\right), \qquad E''(x) = \frac{e^{x_{\max}}}{(1 + d)^3} > 0, \qquad E'''(x) = \frac{-3 e^{x_{\max}}}{(1 + d)^4}.$$
  At $d = 0^+$: $E(x_{\max}^+) = e^{x_{\max}}$, $E'(x_{\max}^+) = e^{x_{\max}}$,
  $E''(x_{\max}^+) = e^{x_{\max}}$, proving exact global $C^2$ continuity,
  strict monotonicity ($E' > 0$), strict convexity ($E'' > 0$), and linear
  asymptotic growth $E(x) \sim \frac{3}{2} e^{x_{\max}} (x - x_{\max})$ without
  overflow even at $x = 10^6$.

---

## 3. Anderson Acceleration `AA(m)` & Keller Continuation (`broomstick-roots`)

### 3.1 QR-Safeguarded Type-II & Equilibrated Type-I Anderson Acceleration

Given fixed-point iterates $x_k$ and residuals $f_k = G(x_k) - x_k$ with
history differences $\Delta X_k = [\Delta x_{k-m}, \dots, \Delta x_{k-1}]$ and
$\Delta F_k = [\Delta f_{k-m}, \dots, \Delta f_{k-1}]$:

- **Type-II (Walker & Ni 2011):** Computes two-pass re-orthogonalized Modified
  Gram–Schmidt thin QR $\Delta F_k = Q R$. Whenever
  $\max_i |R_{ii}| > \kappa_{\max} \min_i |R_{ii}|$ or any $|R_{ii}| \le 10^{-300}$,
  the oldest column is dropped in-place until full numerical rank is restored,
  then $R \gamma = Q^\top f_k$ is solved by back-substitution.
- **Equilibrated Type-I:** Scales rows by $D_x = \operatorname{diag}(\|\Delta x_r\|_2)$
  and columns by $D_f = \operatorname{diag}(\|\Delta f_c\|_2)$, solving the
  scale-invariant cosine system $(D_x^{-1} \Delta X^\top \Delta F D_f^{-1}) \hat{\gamma} = D_x^{-1} \Delta X^\top f_k$
  and recovering $\gamma = D_f^{-1} \hat{\gamma}$. This eliminates quadratic
  underflow ($\|\Delta X^\top \Delta F\| = O(\|f\|^2)$) near convergence.
- **Step-Growth Safeguard:** If the accelerated update
  $\Delta x_{\mathrm{AA}} = \beta f_k - (\Delta X_k + \beta \Delta F_k)\gamma$
  exceeds `safeguard_factor * ||f_k||` (default $10^4 \|f_k\|$) or is
  non-finite, `AndersonAccelerator` resets history and falls back to a clean
  damped Picard step $\beta f_k$, with zero heap allocations after construction.

### 3.2 Keller Bordered Pseudo-Arclength Continuation & Fold Nonsingularity

For $F(\mathbf{x}, \lambda) = \mathbf{0}$ with unit tangent
$\mathbf{t}_k = (\dot{\mathbf{x}}_k, \dot{\lambda}_k)$ ($\|\mathbf{t}_k\|_2 = 1$),
the augmented Newton Jacobian is
$$A(\mathbf{x}, \lambda) = \begin{pmatrix} F_{\mathbf{x}} & F_\lambda \\ \dot{\mathbf{x}}_k^\top & \dot{\lambda}_k \end{pmatrix}.$$
**Theorem (Keller 1977):** At a simple fold point $(\mathbf{x}^*, \lambda^*)$
where $\operatorname{rank}(F_{\mathbf{x}}) = n - 1$, $F_\lambda \notin \operatorname{range}(F_{\mathbf{x}})$,
and $\dot{\lambda}^* = 0$, the null vector $\boldsymbol{\phi} \in \ker(F_{\mathbf{x}})$
satisfies $\dot{\mathbf{x}}^* = \pm \boldsymbol{\phi} / \|\boldsymbol{\phi}\|_2 \neq \mathbf{0}$,
so the bordered matrix $A(\mathbf{x}^*, \lambda^*)$ is **strictly nonsingular**.
Consequently, Newton's method converges quadratically right through turning
points where plain parameter stepping ($F_{\mathbf{x}}^{-1}$) blows up. To
prevent Newton from jumping across a sharp fold onto a distant branch on the
same hyperplane $\mathbf{t}_k \cdot (\mathbf{z} - \mathbf{z}_k) = \Delta s$,
`ContinuationStepper::step` enforces a local-neighborhood acceptance guard
$\|\mathbf{z}_{k+1} - \mathbf{z}_k\|_2 \le 2.5\,\Delta s$ and automatically
halves $\Delta s$ on rejection.

---

## 4. AAA Barycentric Rational Approximation (`broomstick-interpolation::rational`)

### 4.1 Condition-Preserving SVD & General Barycentric Derivative

For support nodes $S = \{s_1, \dots, s_m\}$ and rational form
$r(z) = N(z)/D(z) = \frac{\sum_{j=1}^m \alpha_j / (z - s_j)}{\sum_{j=1}^m \beta_j / (z - s_j)}$
(with $\alpha_j = \beta_j f_j$ in standard AAA and relaxed $(\alpha_j, \beta_j)$
under Lawson minimax IRLS):

- The smallest right singular vector of the $(M - m) \times m$ Loewner matrix
  is obtained via thin Householder QR ($A = Q R$) followed by **one-sided
  Jacobi SVD** on $R$, avoiding formation of $A^* A$ (thus preserving
  $\kappa(A)$ rather than $\kappa(A)^2$ and resolving exact rational fits to
  $\sim 10^{-15}$).
- The exact Schneider–Werner derivative holds for both pure AAA and Lawson:
  $$r'(z) = \frac{-\sum_{j=1}^m \frac{\alpha_j - r(z)\beta_j}{(z - s_j)^2}}{\sum_{j=1}^m \frac{\beta_j}{z - s_j}} \quad (z \notin S), \qquad r'(s_k) = \frac{1}{\beta_k}\sum_{j \neq k} \frac{\alpha_j - r(s_k)\beta_j}{s_k - s_j} \quad (\beta_k \neq 0).$$

### 4.2 Möbius-Safeguarded Rank-1 Schur Pole Extraction & L'Hôpital Residues

A finite pole $\lambda \notin S$ satisfies $\sum_{j=1}^m \frac{\beta_j}{\lambda - s_j} = 0$.
Setting $u_j = (\lambda - s_j)^{-1}$ and $y_j = \tilde{\beta}_j u_j$ (where
$\tilde{\beta}_j = \beta_j / \sum_k \beta_k$ whenever $\sum \beta_k \neq 0$):
$$\sum_{j=1}^m y_j = 0, \qquad \lambda y_j = s_j y_j + \tilde{\beta}_j \implies \sum_{k=1}^m s_k y_k = -1 \implies \bigl(\operatorname{diag}(s) - \tilde{\beta} s^\top\bigr) y = \lambda y.$$
Because $\mathbf{1}^\top (\operatorname{diag}(s) - \tilde{\beta} s^\top) = \mathbf{0}^\top$,
conjugating by the real Householder reflection $H$ mapping $\mathbf{1}/\sqrt{m}$
to $-e_1$ deflates the trivial zero eigenvalue analytically, leaving an
$(m - 1) \times (m - 1)$ standard complex eigenproblem solved by Householder
Hessenberg + Wilkinson-shifted QR. When $|\sum \beta_k| \le 10^{-7} \sum |\beta_k|$
(poles at $\infty$), the Möbius substitution $\lambda = z_0 + 1/\tau$ maps
$\frac{1}{\lambda - s_j} = \frac{-\tau \hat{s}_j}{\tau - \hat{s}_j}$ with
$\hat{s}_j = (s_j - z_0)^{-1}$ and $\hat{\beta}_j = \beta_j \hat{s}_j$, sending
infinite poles cleanly to $\tau = 0$ and restoring $\sum \hat{\beta}_j = -D(z_0) \neq 0$.
Each simple pole is polished via Newton on $D(\lambda) = 0$ and its residue is
computed by exact L'Hôpital limit
$\operatorname{Res}(r, \lambda) = N(\lambda) / D'(\lambda) = \frac{\sum \alpha_j / (\lambda - s_j)}{-\sum \beta_j / (\lambda - s_j)^2}$.
Froissart-doublet cleanup tests removal of support nodes adjacent to
small-residue poles and **commits only if the refit error stays within $10\times$
of the pre-cleanup error**, preventing deletion of genuine exponentially
clustered branch-cut poles (such as $\sqrt{z}$ near $0$).

---

## 5. Bernstein–Bézier Monotone 2D/3D Hermite & Smolyak Sparse Grids (`broomstick-interpolation`)

### 5.1 Convex-Hull Positivity & Monotonicity Theorem

Any bicubic Hermite patch on $[0, h_x] \times [0, h_y]$ expands identically in
the bivariate cubic Bernstein basis $B^3_p(u) B^3_q(v) \ge 0$
($\sum_{p,q=0}^3 B^3_p(u) B^3_q(v) = 1$):
$$p(u, v) = \sum_{p=0}^3 \sum_{q=0}^3 b_{pq} B^3_p(u) B^3_q(v),$$
where edge control points are $b_{10} = f_{00} + \frac{h_x}{3} f_{x,00}$,
$b_{20} = f_{10} - \frac{h_x}{3} f_{x,10}$ (and analogously on all 4 edges),
and interior twist control points are
$$b_{11} = f_{00} + \frac{h_x}{3} f_{x,00} + \frac{h_y}{3} f_{y,00} + \frac{h_x h_y}{9} f_{xy,00}$$
(and symmetrically at $b_{21}, b_{12}, b_{22}$).

1. **Non-Overshoot & Positivity:** `enforce_bernstein_edge_slopes` enforces
   $\alpha + \beta \le 3$ on every monotone edge (guaranteeing
   $b_0 \le b_1 \le b_2 \le b_3$ or reversed) and $b_1, b_2 \ge 0$ when
   `enforce_positivity` is enabled. `clamp_2d_corner_twist` then intersects the
   allowable interval for $f_{xy}$ across all incident cells so every interior
   control point $b_{11}, b_{21}, b_{12}, b_{22}$ remains inside
   $[\min_{\text{cell}} f, \max_{\text{cell}} f]$ (and $\ge 0$) and respects
   the cell's monotonicity direction. By the convex-hull property of Bernstein
   polynomials, $\min_{p,q} b_{pq} \le p(u, v) \le \max_{p,q} b_{pq}$ holds
   strictly at **every** point $(u, v) \in [0, 1]^2$.
2. **Partial-Derivative Sign Preservation:** Because
   $\frac{\partial p}{\partial u} = 3 \sum_{p=0}^2 \sum_{q=0}^3 (b_{p+1,q} - b_{pq}) B^2_p(u) B^3_q(v)$,
   monotone control nets guarantee $\partial p / \partial u \ge 0$ and
   $\partial p / \partial v \ge 0$ pointwise everywhere. `MonotoneTricubicGrid`
   extends the same Bernstein edge clamping and face-twist clamping to all three
   coordinate planes $(x, y), (x, z), (y, z)$ with $f_{xyz} = 0$.

### 5.2 Smolyak Combination Exactness (`SparseChebyshevGrid`)

For nested 1D Chebyshev–Gauss–Lobatto interpolants $U_i$ ($m(1) = 1$,
$m(l) = 2^{l-1} + 1$ for $l \ge 2$), the Smolyak operator at level $L$ in
dimension $d$ ($q = L + d - 1$):
$$I_{L, d}[f] = \sum_{\max(d, q - d + 1) \le |\mathbf{i}|_1 \le q} (-1)^{q - |\mathbf{i}|_1} \binom{d - 1}{q - |\mathbf{i}|_1} (U_{i_1} \otimes \cdots \otimes U_{i_d})[f]$$
reproduces every multivariate polynomial in the hyperbolic-cross space
$\bigoplus_{|\mathbf{i}|_1 \le q} \bigotimes_{k=1}^d \mathbb{P}_{m(i_k) - 1}$
identically, deduplicating nested grid points via exact dyadic integer keys so
each unique sparse-grid point is evaluated at most once.

---

## 6. Certified Multivariate Taylor Models (`MultiTaylorModel<F, D, ORD>`)

### 6.1 Combinatorial Graded-Lex Indexing & Inclusion Invariant

Let $\mathbf{B} = \prod_{j=0}^{D-1} [a_j, b_j]$ with midpoints $m_j$ and
outward-rounded radii $r_j = \operatorname{mag}([a_j, b_j] \ominus [m_j, m_j])$.
Then every $\mathbf{x} \in \mathbf{B}$ admits $\mathbf{t} \in [-1, 1]^D$ with
$x_j = m_j + r_j t_j$ exactly in $\mathbb{R}$. All $\binom{D + \mathrm{ORD}}{\mathrm{ORD}}$
monomials $\mathbf{t}^\alpha$ ($|\alpha|_1 \le \mathrm{ORD}$) are indexed by the
exact $O(D)$ hockey-stick bijection
$$\operatorname{idx}(\alpha) = \binom{D + |\alpha|_1 - 1}{D} + \sum_{j=0}^{D-2} \left[\binom{r_j + s_j + 1}{s_j + 1} - \binom{r_j - \alpha_j + s_j + 1}{s_j + 1}\right]$$
($r_j = |\alpha|_1 - \sum_{i<j} \alpha_i$, $s_j = D - 2 - j$).

The exact monomial image over $\mathbf{t} \in [-1, 1]^D$ is
$$T_\alpha = \begin{cases} [1, 1], & \alpha = \mathbf{0}, \\ [0, 1], & \forall j,\; 2 \mid \alpha_j \text{ and } \alpha \neq \mathbf{0}, \\ [-1, 1], & \exists j,\; 2 \nmid \alpha_j. \end{cases}$$

Every arithmetic operation (`+`, `-`, `*`, `scale`) accumulates degree
$|\alpha|_1 \le \mathrm{ORD}$ terms in outward-rounded `Interval<F>`, splits
each entry via `split_coeff` sweeping its rounding error $\Delta_\alpha \otimes T_\alpha$
into $I_{\mathrm{rem}}$, sweeps all truncated degree $|\alpha + \beta|_1 > \mathrm{ORD}$
products multiplied by $T_{\alpha+\beta}$ into $I_{\mathrm{rem}}$, and adds
$B(P_a) I_b + B(P_b) I_a + I_a I_b$. Analytic compositions (`recip`, `sqrt`,
and under `exact`: `exp`, `ln`, `sin`, `cos`) center $M(\mathbf{t}) = c_0 + \delta(\mathbf{t})$
at $c_0 = \operatorname{mid}(X)$ and add the certified Lagrange remainder
$\frac{g^{(\mathrm{ORD}+1)}(X)}{(\mathrm{ORD}+1)!} \Delta^{\mathrm{ORD}+1}$,
preserving rigorous containment $\forall \mathbf{t} \in [-1, 1]^D$ for Worst-Case
Corner Analysis across correlated parameter boxes.

---

## 7. Expanded Mechanized `#[cfg(kani)]` Harness Inventory

In addition to the Phase-2 harnesses in `broomstick-core`, `broomstick-interval`,
`broomstick-views`, and `broomstick-roots`, Phase 3 adds the following formal
verification harnesses:

| Crate | Harness | Proven Property |
| :--- | :--- | :--- |
| `broomstick-core` | `verify_smooth_abs_max_min_clamp_safety_f32` | Panic-freedom, finiteness, exact bounds `smooth_abs >= |x|`, `smooth_max >= max(a, b)`, `smooth_min <= min(a, b)`, `smooth_step ∈ [0, 1]`, and `|smooth_abs_jet.d1| <= 1` for symbolic `f32` up to `|x| <= 1e6` |
| `broomstick-core` | `verify_smooth_exp_lim_and_hyp_clamp_invariants_f32` | Overflow immunity, non-negativity, convexity (`d1 >= 0`, `d2 >= 0`) of `smooth_exp_lim`, and saturation bound `smooth_hyp_clamp <= x_sat` across `|x| <= 1e6` |
| `broomstick-interval` | `verify_multi_taylor_dependency_and_remainder_soundness_f32` | Exact cancellation `x - x == [0, 0]`, remainder-sweeping soundness `(x + y)*(x - y) ∋ x0² - y0²`, and `x² ∋ x0²` for arbitrary symbolic `(x0, y0) ∈ [a, b] × [c, d]` |
