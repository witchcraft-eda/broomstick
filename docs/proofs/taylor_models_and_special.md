# Certified Taylor Models, Tier-2 Special Functions, and Mechanized Verification

This note documents the mathematical soundness proofs for Broomstick's certified
Taylor Models (`broomstick-interval::taylor_model`), the accuracy and regime
analysis for Tier-2 special functions and statistical distributions
(`broomstick-core::special`, `broomstick-stats`), and the mechanized bounded
model-checking harnesses (`#[cfg(kani)]`) committed across the workspace.

---

## 1. Certified Univariate Taylor Models (`TaylorModel<F, N>`)

### 1.1 Fundamental Inclusion Invariant

Let $D = [a, b] \subset \mathbb{R}$ be a bounded closed interval, let
$m \in [a, b]$ be its downward-rounded floating-point midpoint, and let
$r = \operatorname{mag}(D \ominus [m, m])$ where $\ominus$ is outward-rounded
interval subtraction. Because $D \ominus [m, m] \supseteq [a - m, b - m]$,
$r \ge \max(|a - m|, |b - m|)$ holds **exactly in $\mathbb{R}$**.

Consequently, for every $x \in D$, there exists $t = (x - m)/r \in [-1, 1]$
(or $t = 0$ if $r = 0$) such that $x = m + r t$ exactly in $\mathbb{R}$.
A `TaylorModel<F, N>` stores floating-point coefficients
$c = (c_0, \dots, c_{N-1})$ and an outward-rounded remainder interval
$I_{\mathrm{rem}} \subseteq \mathbb{R}$ satisfying the **inclusion invariant**:

$$\forall t \in [-1, 1], \qquad f(m + r t) \in \sum_{k=0}^{N-1} c_k t^k + I_{\mathrm{rem}}.$$

The identity variable `TaylorModel::variable(D)` sets $c_0 = m$, $c_1 = r$,
$c_{k \ge 2} = 0$, $I_{\mathrm{rem}} = [0, 0]$, which satisfies the invariant
with **zero remainder width** regardless of whether $m$ is exact.

### 1.2 Coefficient Rounding Sweep (`split_coeff`)

Whenever an arithmetic operation produces an outward-rounded interval enclosure
$A_k = [\underline{a}_k, \overline{a}_k]$ for the $k$-th exact real coefficient,
`split_coeff` chooses $c_k = \operatorname{mid}(A_k)$ and forms the outward-rounded
residual $\Delta_k = A_k \ominus [c_k, c_k]$. Because $a_k = c_k + (a_k - c_k)$
and $a_k - c_k \in \Delta_k$ for all $a_k \in A_k$, sweeping $\Delta_k \otimes T_k$
into $I_{\mathrm{rem}}$ preserves the inclusion invariant, where the exact
monomial image $T_k = \{ t^k : t \in [-1, 1] \}$ is:

$$T_k = \begin{cases} [1, 1] & k = 0, \\ [0, 1] & k \ge 2 \text{ even}, \\ [-1, 1] & k \ge 1 \text{ odd}. \end{cases}$$

### 1.3 Polynomial Multiplication & Truncation Tail

For $M_a = P_a + I_a$ and $M_b = P_b + I_b$ of degree $N - 1$:

$$(P_a(t) + I_a)(P_b(t) + I_b) = \sum_{k=0}^{N-1} \left(\sum_{i+j=k} a_i b_j\right) t^k + \sum_{k=N}^{2N-2} \left(\sum_{i+j=k} a_i b_j\right) t^k + P_a(t) I_b + P_b(t) I_a + I_a I_b.$$

- Each degree $k < N$ convolution sum is accumulated in outward-rounded
  `Interval<F>` arithmetic, split via `split_coeff`, and its residual swept into
  $I_{\mathrm{rem}}$.
- Every truncated degree $N \le k \le 2N - 2$ term is enclosed in `Interval<F>`,
  multiplied by $T_k$, and swept into $I_{\mathrm{rem}}$.
- The remainder cross-terms are enclosed by
  $B(P_a) \otimes I_b \oplus B(P_b) \otimes I_a \oplus I_a \otimes I_b$, where
  $B(P)$ is a certified range bound of $P([-1, 1])$.

Hence $(M_a \cdot M_b)$ rigorously encloses $f_a(x) f_b(x)$ for every $x \in D$.

### 1.4 Range Enclosure & Quadratic Exactness

`poly_enclosure()` computes two independent sound bounds over $t \in [-1, 1]$
and intersects them:

1. **Exact quadratic + monomial tail:** For $q(t) = c_0 + c_1 t + c_2 t^2$, the
   global extrema on $[-1, 1]$ lie in $\{-1, +1\}$ or at the stationary point
   $t^* = -c_1 / (2 c_2)$ if $t^* \in [-1, 1]$, where
   $q(t^*) = c_0 - c_1^2 / (4 c_2)$. Evaluating $q(-1)$, $q(+1)$, and (whenever
   the interval enclosure of $t^*$ overlaps $[-1, 1]$) $c_0 - c_1^2 / (4 c_2)$
   with outward rounding and adding $\sum_{k=3}^{N-1} [c_k, c_k] \otimes T_k$
   yields a sound bound that is **exact on all quadratics** (e.g., $x(1 - x)$
   over $[0, 1]$ evaluates to $[0, 0.25]$ vs. $[0, 1]$ in naive interval
   arithmetic).
2. **Horner over $[-1, 1]$:** Standard Horner interval evaluation over $[-1, 1]$.

Intersecting any two sound enclosures is sound by set intersection. For higher
degrees, `enclosure_subdivided(m)` partitions $[-1, 1]$ into $m$ equal
subintervals, takes the hull of Horner evaluations, and intersects with
`enclosure()`.

### 1.5 Elementary Composition via Lagrange Remainder

For any $C^N$-smooth elementary function $g$ applied to $M(t) = c_0 + \delta(t)$
centered at $c_0 = \operatorname{mid}(X)$ where $X = \operatorname{enclosure}(M)$
and $\Delta = \operatorname{enclosure}(\delta)$ (so $|\Delta|$ is minimized
symmetrically around $0$), Taylor's theorem gives for every $t \in [-1, 1]$
some $\xi(t)$ between $c_0$ and $M(t)$ (hence $\xi(t) \in X$):

$$g(M(t)) = \sum_{k=0}^{N-1} \frac{g^{(k)}(c_0)}{k!} \delta(t)^k + \frac{g^{(N)}(\xi(t))}{N!} \delta(t)^N.$$

For `recip` and `ln`, even tighter exact algebraic / integral remainder
identities apply without loosening the denominator to $X^N$:

$$\frac{1}{c_0 + \delta} = \sum_{k=0}^{N-1} \frac{(-1)^k \delta^k}{c_0^{k+1}} + \frac{(-1)^N \delta^N}{c_0^N (c_0 + \delta)} \in \sum_{k=0}^{N-1} \frac{(-1)^k \delta^k}{c_0^{k+1}} + \frac{(-1)^N \Delta^N}{c_0^N X},$$

$$\ln(c_0 + \delta) = \ln(c_0) + \sum_{k=1}^{N-1} \frac{(-1)^{k-1} \delta^k}{k c_0^k} + \frac{(-1)^{N-1}}{c_0^{N-1}} \int_0^\delta \frac{s^{N-1}}{c_0 + s}\,ds \in \ln(c_0) + \sum_{k=1}^{N-1} \frac{(-1)^{k-1} \delta^k}{k c_0^k} + \frac{(-1)^{N-1} \Delta^N}{N c_0^{N-1} X},$$

where the second inclusion follows from the First Mean Value Theorem for
Integrals since $s^{N-1}$ does not change sign between $0$ and $\delta$.
Evaluating the degree-$(N-1)$ polynomial in `TaylorModel` arithmetic using
certified `Interval<F>` enclosures of $g^{(k)}(c_0) / k!$ and adding the
outward-rounded remainder enclosure into $I_{\mathrm{rem}}$ preserves strict
inclusion for `recip`, `sqrt`, `exp`, `ln`, `sin`, and `cos`.

On $\sin^2(x) + \cos^2(x)$ over $[0.5, 1.5]$ (width $1.0$), naive interval
arithmetic produces width $\approx 1.99$, whereas `TaylorModel<f64, 10>` cancels
polynomial terms up to degree 9 and certifies an enclosure containing $1.0$ of
width $< 10^{-5}$ ($> 10^5\times$ narrower).

### 1.6 Certified Antiderivative (`integrate`)

For verified Picard–Lindelöf ODE steps on $x = m + r t$:

$$\int_m^{m + r t} \left(\sum_{k=0}^{N-1} c_k s^k + I_{\mathrm{rem}}\right) r\,ds = \sum_{k=0}^{N-2} \frac{r c_k}{k + 1} t^{k+1} + \frac{r c_{N-1}}{N} t^N + r I_{\mathrm{rem}} \cdot t.$$

Sweeping coefficient rounding residuals, the degree-$N$ term
$(r c_{N-1} / N) T_N$, and $r I_{\mathrm{rem}} [-1, 1]$ into the remainder
produces a sound Taylor Model enclosure of the definite integral.

---

## 2. Tier-2 Special Functions & Statistical Distributions (`BS07`)

All 29 Tier-2 special functions in `broomstick-core::special` and all 8
continuous distributions in `broomstick-stats` are `#![no_std]` and
`#![forbid(unsafe_code)]`, verified offline against a 140-digit pure-Python
`decimal` oracle generator (`scripts/generate_tier2_oracles.py`) with 525
reference vectors (`tests/oracles/special_tier2_f64.tsv` and
`tests/oracles/stats_f64.tsv`, verified in `tests/special_tier2_stats.rs`).

### 2.1 Numerical Regime Design

- **Bessel & Modified Bessel (`j0`, `j1`, `jn`, `y0`, `y1`, `yn`, `i0`, `i1`, `i_n`, `k0`, `k1`, `kn`, `i0e`, `i1e`, `k0e`, `k1e`):**
  - Small/moderate $x$: `DoubleDouble` (~106-bit) Frobenius/Neumann power series (up to $x \le 8$ for $K_0, K_1$ so Thompson–Barnett CF2 factorial growth never overflows `f64::MAX`, and up to $x \le 20$ for $J, Y, I$).
  - Large $x$: Hankel asymptotic expansions in `DoubleDouble` for $J_0, J_1, Y_0, Y_1$ and exponential-scaled asymptotic/CF2 forms for $I_0, I_1, K_0, K_1$.
  - General integer order $n$: Miller backward recurrence normalized by $J_0 / I_0$ for $J_n, I_n$, and stable forward recurrence for $Y_n, K_n$.
- **Digamma / Trigamma & Incomplete Gamma / Beta (`digamma`, `trigamma`, `gammainc`, `gammaincc`, `betainc`, `betaincinv`):**
  - Reflection + upward recurrence to $x \ge 12$, followed by Bernoulli asymptotic series in `DoubleDouble`.
  - Lower/upper incomplete gamma switches at $x < a + 1$ between `DoubleDouble` series and Lentz modified continued fraction (CF).
  - Regularized incomplete beta applies symmetry $I_x(a, b) = 1 - I_{1-x}(b, a)$ when $x > (a + 1)/(a + b + 2)$, evaluates Lentz CF in `DoubleDouble`, and inverts via safeguarded Halley/Newton refinement in `betaincinv`.
- **Lambert $W$ (`lambert_w0`, `lambert_wm1`):**
  - Branch-point Puiseux expansion near $-e^{-1}$ plus asymptotic/log seed, refined by `DoubleDouble` Halley iteration on $w e^w - z = 0$ to full binary64 accuracy.
- **Elliptic Integrals (`carlson_rf`, `carlson_rd`, `carlson_rj`, `ellipk`, `ellipe`):**
  - Carlson's (1995) duplication theorems in `DoubleDouble` (including the exact Cauchy principal value identity for $R_J(x, y, z, p)$ when $p < 0$); AGM in `DoubleDouble` for $K(m)$ and $E(m)$.
- **QMC Generators (`Sobol`, `SobolFixed`, `Halton`, `lhs_into`):**
  - 1,024 verified GF(2) primitive polynomials with Joe–Kuo direction numbers (`d = 2..=21` exact Table S2, deterministic primitive extensions up to `d = 1024`), Gray-code O(1) advancement, O(1) seek, and Laine–Karras / Burley Owen-style scrambling.

### 2.2 Measured Worst-Case ULP Accuracy (`tests/special_tier2_stats.rs`, 260 vectors)

| Function Group | Functions | Measured Max Error (f64) |
| :--- | :--- | :---: |
| Bessel $J, Y$ | `j0`, `j1`, `jn`, `y0`, `y1`, `yn` | **0–2 ULP** (0 ULP on `j0`, `j1`, `y1`, `yn`) |
| Modified Bessel $I, K$ | `i0`, `i1`, `i_n`, `k0`, `k1`, `kn`, `i0e`, `i1e`, `k0e`, `k1e` | **0–3 ULP** (0 ULP on `i0`, `i1`, `i_n`, `k0`, `k1`, `kn`, `i0e`, `i1e`, `k0e`) |
| Gamma / Beta / Polygamma | `digamma`, `trigamma`, `gammainc`, `gammaincc`, `betainc`, `betaincinv` | **0–4 ULP** (0 ULP on `digamma`, `trigamma`, `gammainc`, `gammaincc`) |
| Lambert $W$ & Elliptic | `lambert_w0`, `lambert_wm1`, `carlson_rf`, `carlson_rd`, `carlson_rj`, `ellipk`, `ellipe` | **0–2 ULP** (0 ULP on `lambert_w0`, `lambert_wm1`, `carlson_rf`, `carlson_rd`, `ellipk`, `ellipe`) |

22 of 29 Tier-2 special functions achieve **0 ULP** (exact faithful/correctly-rounded binary64) across all oracle points, and all 29 stay within **$\le 4$ ULP**; all 265 distribution oracle vectors (`Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`) pass across PDF, log-PDF, CDF, SF, quantile, and moments.

---

## 3. Mechanized Bounded Model-Checking (`#[cfg(kani)]`)

Formal Kani verification harnesses are committed under `#[cfg(kani)] mod kani_proofs`
(with `check-cfg = ['cfg(kani)']` enabled in `[workspace.lints.rust]`):

| Crate | File | Properties Verified |
| :--- | :--- | :--- |
| `broomstick-core` | `crates/broomstick-core/src/kani_proofs.rs` | `TwoSum`/`FastTwoSum` panic-freedom & finiteness; `DoubleDouble::ieee_add`/`Mul` and `DoubleSingle` safety; `Scaled<f64>` shift round-trip & non-panicking arithmetic across all IEEE bit patterns |
| `broomstick-interval` | `crates/broomstick-interval/src/kani_proofs.rs` | NaN/reversed-bound rejection; strict outward-rounding containment for `add`, `sub`, `mul`, `square`, `checked_div`, and IEEE 1788.1 `div_split`; `TaylorModel` dependency cancellation (`x - x == [0, 0]`) and polynomial enclosure containment |
| `broomstick-views` | `crates/broomstick-views/src/kani_proofs.rs` | `Layout::validate_with_origin` implies every `(r, c)` physical offset lies strictly inside `0..len`; mutable validation implies strict injectivity (no aliasing); `reverse_rows`, `reverse_cols`, and 4-way quadrant splits preserve bounds and element counts |
| `broomstick-roots` | `crates/broomstick-roots/src/kani_proofs.rs` | `next_toward(a, b)` strict single-ULP progress and monotonicity across all finite `f64`; overflow-safe `midpoint(a, b)` strictly inside `(a, b)` whenever `a` and `b` are non-adjacent |

### Running Kani Verification

With [Kani](https://model-checking.github.io/kani/) installed (`cargo install --locked kani-verifier && cargo kani setup`), run:

```sh
cargo kani -p broomstick-core
cargo kani -p broomstick-interval --no-default-features
cargo kani -p broomstick-views
cargo kani -p broomstick-roots
```
