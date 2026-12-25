# Root-Finding Termination, Certification & Quadrature Error Proofs

This note documents the termination, certification, and convergence invariants of [`broomstick-roots`](../../crates/broomstick-roots/src/) and [`broomstick-quadrature`](../../crates/broomstick-quadrature/src/).

---

## 1. Finite-Precision Bracket Termination (`broomstick-roots/src/endpoints.rs`)

Let $a, b \in \mathbb{F}$ be distinct finite IEEE-754 floats with $f(a) \cdot f(b) < 0$ (opposite nonzero signs).

### 1.1 Exact Adjacency & Strict Interior Progress

Between any two finite binary floats $a < b$, the set of IEEE-754 numbers in $[a, b]$ is finite (at most $2^{64}$ elements in `f64`, and at most $2^{11}$ binades across all normal/subnormal exponents).

1. **`next_toward(x, other)`** (`broomstick-core::checked::next_toward`) moves `x` by exactly 1 ULP toward `other` via integer bit-pattern successor/predecessor (bridging $-0.0 \leftrightarrow +0.0$ cleanly).
2. In `Options::step`:
   - If the bracket width satisfies $|b - a| \le \tau_{\text{abs}} + \tau_{\text{rel}} \max(|a|, |b|)$ (computed via halved scaling whenever $b - a$ overflows `f64::MAX`), the solver terminates with `Stop::Width`.
   - Otherwise, if `next_toward(x, other) == other`, no representable floating-point value lies strictly between `x` and `other`. The solver terminates with `Stop::Adjacent`, choosing the destination side of the sign change.
   - Otherwise, every step (bisection midpoint `midpoint(a, b)`, Brent, TOMS 748, safeguarded Newton, safeguarded Halley) is clamped strictly into `[next_toward(a, b), next_toward(b, a)]`, guaranteeing that the integer float count $N_k = |\mathbb{F} \cap (a_k, b_k)|$ strictly decreases on **every single iteration**: $N_{k+1} < N_k$.
3. **Worst-case iteration bound:** Because every bisection step halves either the floating-point spacing or the exponent distance, pure bisection terminates from $[- \mathtt{f64::MAX}, +\mathtt{f64::MAX}]$ to two adjacent subnormals in at most $2098$ steps (hence the default `max_iterations = 2180`, allowing up to 80 superlinear interpolation steps plus full bisection fallback).

### 1.2 Safeguarded Halley's Method (`halley.rs`)

Given $(f(x), f'(x), f''(x))$ inside a sign-changing bracket $[a, b]$, Halley's step is:

$$\Delta_{\mathrm{H}} = \frac{f(x) f'(x)}{f'(x)^2 - \frac{1}{2} f(x) f''(x)} = \frac{2 f(x) f'(x)}{2 f'(x)^2 - f(x) f''(x)}.$$

- **Local cubic order:** Near a simple root $r$ ($f'(r) \neq 0$, $f \in C^3$), expanding $f(r + e)$ yields $e_{k+1} = \left(\frac{f''(r)^2}{4 f'(r)^2} - \frac{f'''(r)}{6 f'(r)}\right) e_k^3 + O(e_k^4)$.
- **RTSAFE safeguard:** Following Press et al. (`rtsafe`), the candidate $x_{\text{cand}} = x - \Delta_{\mathrm{H}}$ is accepted **only if** (i) the denominator is finite and nonzero, (ii) $x_{\text{cand}}$ lies strictly inside the interior of $[a, b]$, and (iii) the step achieves sufficient reduction ($|2 \Delta_{\mathrm{H}}| < |\Delta_{\text{prev}}|$). If Halley fails the safeguard, a safeguarded Newton step $\Delta_{\mathrm{N}} = f/f'$ is tried; if that also fails, the step falls back to the exact bracket midpoint. Thus global convergence is unconditionally guaranteed while preserving cubic speed in the basin of attraction.

---

## 2. Certified 1D Interval Newton Theorem (`interval_newton.rs`)

Let $f \in C^1([a, b])$ with inclusion-monotonic interval extensions $F$ of $f$ and $F'$ of $f'$. For a compact box $X = [\underline{x}, \overline{x}]$ with midpoint $m \in X$, define the extended Interval Newton operator using IEEE 1788.1 `div_split` ($\oslash$):

$$N(X) = m - \bigl(F([m, m]) \oslash F'(X)\bigr).$$

**Theorem (Moore 1966; Alefeld & Herzberger 1983; Neumaier 1990):**

1. **Completeness (no roots lost):** Every zero $x^* \in X$ of $f$ satisfies $x^* \in N(X) \cap X$.
   - *Proof:* By the Mean Value Theorem, $0 = f(x^*) = f(m) + f'(\xi)(x^* - m)$ for some $\xi \in X$. Since $f(m) \in F([m, m])$ and $f'(\xi) \in F'(X)$, any $x^* \in X$ solving $f(x^*) = 0$ satisfies $m - x^* \in F([m, m]) \oslash F'(X)$, hence $x^* \in N(X) \cap X$.
2. **Certified non-existence (`Empty` / `Ok(None)`):** If $N(X) \cap X = \varnothing$ (or $0 \notin F(X)$), then $f$ has **no zero** in $X$.
3. **Certified existence & uniqueness (`RootStatus::Unique`):** If $0 \notin F'(X)$ and $N(X) \subseteq X$, then $f$ has a **unique simple zero** $x^* \in N(X)$.
   - *Proof:* Because $0 \notin F'(X)$, $f'(x) \neq 0$ throughout $X$, so $f$ is strictly monotone on $X$ (at most one zero). Furthermore, for every $x \in X$, the operator $g(x) = x - f(x)/f'(\xi_x)$ satisfies $g(X) \subseteq N(X) \subseteq X$. Since $N(X)$ is a compact convex interval mapped into itself by the continuous Newton map, Brouwer's fixed-point theorem guarantees at least one fixed point $x^* \in N(X)$ with $f(x^*) = 0$. Combining monotonicity and existence proves **existence and uniqueness**.
   - Note that `interval_newton` explicitly verifies BOTH $0 \notin F'(X)$ (`!df_x.contains_zero()`) and $N(X) \subseteq X$ (`newton_box.is_subset_of(x)`) before upgrading a box's status to `RootStatus::Unique`. Touching/multiple roots (e.g. $(x - 0.5)^2 = 0$) always satisfy $0 \in F'(X)$ and therefore remain `RootStatus::Possible`—never falsely certified as `Unique`.

---

## 3. Aberth–Ehrlich Polynomial Roots (`poly_roots.rs`)

Given $p(z) = \sum_{k=0}^n c_k z^k$ ($c_n \neq 0$), the Aberth–Ehrlich simultaneous iteration updates approximations $z_1, \dots, z_n \in \mathbb{C}$ via

$$w_i = \frac{p(z_i)/p'(z_i)}{1 - \frac{p(z_i)}{p'(z_i)} \sum_{j \neq i} \frac{1}{z_i - z_j}}, \qquad z_i \leftarrow z_i - w_i.$$

1. **Exact power-of-two root-radius scaling:** Before iterating, coefficients are rescaled by $z = 2^s \tilde{z}$ where $s = \operatorname{round}(\frac{1}{n}\log_2 |c_0 / c_n|)$. Multiplying each $c_k$ by $2^{k s}$ modifies **only exponents** (zero mantissa rounding error!), preventing overflow/underflow while avoiding coefficient perturbations on ill-conditioned polynomials such as Wilkinson's $W_n$.
2. **Overflow-free reversed Horner:** For $|z| > 1$, `eval_newton_step` evaluates the reversed polynomial $q(u) = u^n p(1/u)$ at $u = 1/z$ (`|u| < 1`), recovering $p(z)/p'(z) = q(u) / (u (n q(u) - u q'(u)))$ without overflow even at high degree.
3. **Adams–Bini backward-error stopping:** Evaluation tracks the running roundoff bound $B(|z|)$ and marks $z_i$ converged when $|p(z_i)| \le 2 \varepsilon (2 B(|z_i|) - |p(z_i)|)$—certifying that $z_i$ is an exact root of a polynomial whose coefficients differ from $p$ by at most $O(\varepsilon)$.
4. **Laguerre deflation fallback & `DoubleDouble` complex Newton polish:** Any root stalled by a high-multiplicity cluster is resolved via Laguerre's method with synthetic deflation; all final roots receive 4 complex Newton polish iterations in ~106-bit `DoubleDouble` arithmetic to eliminate `f64` Horner rounding error.

---

## 4. Quadrature Invariants (`broomstick-quadrature`)

### 4.1 Fixed & Adaptive Gauss–Kronrod (`fixed.rs`, `gauss_kronrod.rs`)

- **Algebraic degree of exactness:**
  - `gauss_legendre_7`: exact for all polynomials of degree $\le 13$.
  - `gauss_legendre_15`: exact for all polynomials of degree $\le 29$.
  - `gauss_legendre_31`: exact for all polynomials of degree $\le 61$.
  - `clenshaw_curtis(order = n)`: exact for all polynomials of degree $\le n$ (and $n+1$ for even $n$), with positive weights $\sum w_k = 2$ computed on the fly in $O(n^2)$ with zero heap allocation.
  - Adaptive `G7–K15` embeds the 7-point Gauss rule inside the 15-point Kronrod rule (degree of exactness $23$), using the QUADPACK nonlinear error estimate $E = |K_{15} - G_7|$ scaled by the oscillation factor $(200 |K_{15} - G_7| / I_{\mathrm{abs}})^{3/2}$ and a max-heap selecting the largest-error subinterval on every split.
- **Breakpoint splitting (`with_breakpoints`):** Sorts, deduplicates, and partitions $[a, b]$ at user-supplied interior points before initializing the heap, eliminating Gibbs/algebraic convergence slowdowns at known kinks or jump discontinuities (QUADPACK `QAGP` parity).

### 4.2 Double-Exponential Quadrature (`tanh_sinh.rs`, `improper.rs`)

1. **Finite `[a, b]` (`tanh-sinh`):** Using $x(t) = \tanh(\frac{\pi}{2}\sinh t)$ with stabilized endpoint offset

   $$\delta(t) = 1 - \tanh\left(\frac{\pi}{2}\sinh t\right) = \frac{2 e^{-\pi \sinh t}}{1 + e^{-\pi \sinh t}}, \qquad w(t) = \frac{2\pi \cosh t \, e^{-\pi \sinh t}}{(1 + e^{-\pi \sinh t})^2},$$

   the integrand weight decays doubly exponentially ($O(\exp(-\frac{\pi}{2} e^{|t|}))$). By Takahasi–Mori (1974) and Bailey–Borwein–Jeyabalan (2005), for any integrand analytic on $(-1, 1)$ with algebraic or logarithmic endpoint singularities $|f(x)| = O((1 - |x|)^{-\alpha})$ ($\alpha < 1$), the trapezoidal error decays as $O(\exp(-c N / \ln N))$, achieving 12+ digits within 5–8 halvings.
   - **IEEE-754 Nonzero-Endpoint Representation Limit:** For a single-argument callback `f(x: f64)` integrated over $[a, b]$, near $a = 0$ binary64 resolves offsets down to $2^{-1074} \approx 5 \times 10^{-324}$. Near a nonzero singular endpoint $b \neq 0$ (such as $(1 - x)^{-1/2}$ at $b = 1$), $b - \delta$ rounds to exact $b$ once $\delta < \frac{1}{2}\operatorname{ulp}(b) = 2^{-54} |b|$, leaving an irreducible representational tail of $\int_0^{2^{-54}} u^{-1/2}\,du = 2\sqrt{2^{-54}} \approx 1.49 \times 10^{-8}$. Shifting the singular endpoint to $0$ (e.g. integrating $u^{-1/2}$ on $[0, 1]$) restores full machine precision ($< 10^{-12}$).
2. **Semi-infinite `[a, +∞)` / `(-∞, b]` (`exp-sinh`):** Transforms $u(t) = \exp(\frac{\pi}{2}\sinh t)$, $du/dt = \frac{\pi}{2}\cosh(t)\,u(t)$, integrating algebraic/exponential tails AND integrable singularities at the finite endpoint $a$ (e.g. $\int_0^\infty e^{-x} x^{-1/2}\,dx = \sqrt{\pi}$) simultaneously in one pass.
3. **Doubly infinite `(-∞, +∞)` (`sinh-sinh`):** Transforms $x(t) = \sinh(\frac{\pi}{2}\sinh t)$, $dx/dt = \frac{\pi}{2}\cosh(t)\cosh(\frac{\pi}{2}\sinh t)$, converging doubly exponentially for integrands decaying at least as $O(|x|^{-1-\epsilon})$ as $|x| \to \infty$.
4. **Compensated accumulation:** All adaptive and double-exponential quadratures accumulate partial sums via `broomstick_sum::ScaledSum<f64>` (extended-exponent compensated summation), preventing premature overflow/underflow and catastrophic cancellation across thousands of quadrature nodes.
