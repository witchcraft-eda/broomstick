# Compensated Arithmetic & Summation Error Proofs

This note records the floating-point error-free transformation (EFT) identities, formal error bounds, and exponent/subnormal preconditions underlying [`broomstick-core::compensated`](../../crates/broomstick-core/src/compensated/) and [`broomstick-sum`](../../crates/broomstick-sum/src/).

Throughout, let $\mathbb{F}$ denote IEEE-754 binary floating-point arithmetic in round-to-nearest-even (RNE) with unit roundoff $u = 2^{-p}$ ($u = 2^{-53}$ for `f64`, $u = 2^{-24}$ for `f32`), machine epsilon $\varepsilon = 2u$, and underflow/overflow thresholds $\eta = 2^{e_{\min}}$ (`MIN_POSITIVE`) and $\Omega = (2 - 2u)2^{e_{\max}}$ (`MAX`). Standard operations are denoted $\oplus, \ominus, \otimes, \oslash$ and exact real operations by $+, -, \cdot, /$.

---

## 1. Error-Free Transformations

### 1.1 Dekker `FastTwoSum` (`fast_two_sum`)

Given $a, b \in \mathbb{F}$ with $|a| \ge |b|$ (or more generally, when the exponent of $a$ is at least that of $b$), `fast_two_sum(a, b)` computes:

$$s = a \oplus b, \qquad e = b \ominus (s \ominus a).$$

**Theorem (Dekker 1971):** If $s$ does not overflow, then $s + e = a + b$ **exactly** in $\mathbb{R}$, with $|e| \le u |s|$ and $s = \mathrm{fl}(a + b)$.

**Preconditions:**
- $|a| \ge |b|$ (otherwise $s \ominus a$ can fail to be exact and $s + e \neq a + b$).
- No overflow in $a \oplus b$. Underflow cannot occur in $s \ominus a$ or $b \ominus (s \ominus a)$ under IEEE-754 gradual underflow (Hauser / Boldo–Daumas).

### 1.2 Knuth `TwoSum` (`two_sum`)

For arbitrary $a, b \in \mathbb{F}$ without ordering assumptions, `two_sum(a, b)` computes:

$$s = a \oplus b, \qquad b' = s \ominus a, \qquad a' = s \ominus b', \qquad \delta_a = a \ominus a', \qquad \delta_b = b \ominus b', \qquad e = \delta_a \oplus \delta_b.$$

**Theorem (Knuth 1969, Theorem B):** Provided $a \oplus b$ does not overflow, $s + e = a + b$ **exactly** in $\mathbb{R}$, with $|e| \le u |s|$. Even when $a, b$ are subnormal, gradual underflow keeps all intermediate differences exact.

### 1.3 FMA / Dekker `TwoProd` (`two_prod`)

Given $a, b \in \mathbb{F}$:

$$p = a \otimes b, \qquad e = \operatorname{fma}(a, b, -p).$$

- Under `feature = "std"`, `Arithmetic::mul_add` calls hardware FMA (`f64::mul_add` / `f32::mul_add`).
- Under `#![no_std]`, `no_std_math::f64_mul_add` / `f32_mul_add` computes exact split-and-accumulate FMA (with prescaling against intermediate overflow/underflow in `no_std_math::fma`).

**Theorem (Ogita–Rump–Oishi 2005, Prop. 3.1):** Provided $a \cdot b$ does not overflow and $|a \cdot b| \ge 2^{e_{\min} + p - 1}$ (`2^-969` for `f64`, `2^-103` for `f32`), $p + e = a \cdot b$ **exactly** in $\mathbb{R}$ with $|e| \le u |p|$.

**Subnormal / Extreme-Exponent Precondition:** When $|a \cdot b| < 2^{e_{\min} + p - 1}$, the residual $e = a \cdot b - p$ may underflow into the subnormal grid, incurring an absolute error bounded by $\tfrac{1}{2} \eta_{\text{sub}} = 2^{e_{\min} - p}$. For operations requiring extended exponent immunity across the full binary64 range (`broomstick-sum::ScaledSum`, `ProductAccumulator`, `ScaledDot`, and `broomstick-complex` out-of-band `*`/`/`), `broomstick-core::Scaled<F>` factors out exact powers of two (`scale_pow2`) before applying `two_prod`.

---

## 2. Compensated Summation & Dot Products (`broomstick-sum`)

Let $x_1, \dots, x_n \in \mathbb{F}$ with exact sum $S = \sum_{i=1}^n x_i$ and condition number

$$\kappa = \frac{\sum_{i=1}^n |x_i|}{|S|}.$$

### 2.1 `Neumaier`, `WideNeumaier`, and `BlockedNeumaier`

At each step, `Neumaier` maintains `(sum, comp)` updated by:

$$t = \mathrm{sum} \oplus x_i, \qquad \mathrm{comp} \leftarrow \mathrm{comp} \oplus \begin{cases} (\mathrm{sum} \ominus t) \oplus x_i & |\mathrm{sum}| \ge |x_i|, \\ (x_i \ominus t) \oplus \mathrm{sum} & |\mathrm{sum}| < |x_i|. \end{cases}$$

By Dekker's theorem, each step captures the exact local rounding error $e_i = \mathrm{sum}_{i-1} + x_i - t_i$ regardless of relative magnitude (improving on Kahan summation when $|x_i| > |\mathrm{sum}|$). Accumulating the compensation terms in $\mathbb{F}$ yields the classical bound (Higham 2002; Neumaier 1974):

$$|\widehat{S} - S| \le \bigl(2u + O(n u^2)\bigr) \sum_{i=1}^n |x_i| \quad\Longrightarrow\quad \frac{|\widehat{S} - S|}{|S|} \le \bigl(2u + O(n u^2)\bigr) \kappa$$

with the practical improvement that for well-conditioned or moderately ill-conditioned sums ($\kappa \ll u^{-1}$), the leading $O(u)$ term cancels leaving $|\widehat{S} - S| \le u |S| + \gamma_{n}^2 \sum |x_i|$ where $\gamma_k = \frac{ku}{1 - ku}$.

`BlockedNeumaier` (and `broomstick-simd::sum_blocked_neumaier`) splits the input across 4 independent Neumaier lanes and merges them via `TwoSum` reduction. This preserves the same $O(u + n u^2 \kappa)$ asymptotic error class while exposing 4-wide ILP/SIMD parallelism (bit-identical across `portable`, `aarch64` NEON, `x86_64` AVX2+FMA, and `wasm32` `simd128`).

### 2.2 `ExactSum` (`DoubleDouble`-Backed Summation)

`ExactSum<F>` accumulates every term into a `DoubleDouble` using `ieee_add` (Knuth `TwoSum` on both high and low words). Every addition carries working unit roundoff $u_{\mathrm{dd}} \le 3 u^2 \approx 3.7 \times 10^{-32}$ (for `f64`). Thus:

$$\frac{|\widehat{S}_{\mathrm{exact}} - S|}{|S|} \le u + O(n u^2) \kappa,$$

recovering full 53-bit `f64` accuracy (within 1 ULP) up to condition numbers $\kappa \approx 10^{16}$ where single-word `Neumaier` loses all low-order digits.

### 2.3 Ogita–Rump–Oishi `Dot2` (`dot2`)

For vectors $a, b \in \mathbb{F}^n$, `dot2` executes Algorithm 5.3 of Ogita, Rump & Oishi (2005):

1. $(p, s) \leftarrow \mathrm{TwoProd}(a_1, b_1)$.
2. For $i = 2, \dots, n$:
   - $(h, r) \leftarrow \mathrm{TwoProd}(a_i, b_i)$,
   - $(p, q) \leftarrow \mathrm{TwoSum}(p, h)$,
   - $s \leftarrow s \oplus (q \oplus r)$.
3. Return $p \oplus s$.

**Theorem (Ogita–Rump–Oishi 2005, Theorem 5.6):** Provided no intermediate overflow or subnormal underflow occurs and $n u < 1/2$,

$$|\widehat{d} - a^\top b| \le u |a^\top b| + \gamma_{n}^2 \sum_{i=1}^n |a_i b_i| \quad\text{with}\quad \gamma_n^2 \approx n^2 u^2 \approx n^2 \cdot 1.23 \times 10^{-32}\;(\text{for } \mathtt{f64}).$$

In particular, `dot2` behaves as if the dot product were evaluated in twice the working precision (`~106` bits for `f64`) and rounded once, with **zero heap allocation**.

---

## 3. `DoubleDouble` and `DoubleSingle` Arithmetic

A pair $(h, \ell) \in \mathbb{F}^2$ represents the unevaluated sum $h + \ell$ normalized so that $h = h \oplus \ell$ and $|\ell| \le \tfrac{1}{2}\operatorname{ulp}(h)$.

### 3.1 `DoubleDouble` (`f64` pair, ~105–106 bits)

- **Addition (`ieee_add`):** Uses two-word Knuth `TwoSum` on `(a.hi, b.hi)` and `(a.lo, b.lo)` followed by two `TwoSum` renormalizations (`sum_parts`). By Joldes–Muller–Popescu (2017, Algorithm 6, `AccurateDWPlusDW`), the relative error is bounded by $3 u^2 + 13 u^3 \le 3.7 \times 10^{-32}$ even under catastrophic cancellation of the high words.
- **Multiplication:** `product_parts` forms $(p, e) = \mathrm{TwoProd}(a_h, b_h)$, adds $\operatorname{fma}(a_h, b_\ell, a_\ell b_h)$, and renormalizes with `FastTwoSum` (relative error $\le 5 u^2$, Joldes–Muller–Popescu Algorithm 12).
- **Division:** Newton–Karp quotient refinement $(q_1, q_2, q_3)$ using `DoubleDouble` residuals achieves relative error $\le 9.8 u^2$.
- **Elementaries (`sqrt`, `exp`, `exp_m1`, `ln`, `ln_1p`, `sin_cos`, `atan`, `atan2`, `hypot`, `powi`):**
  - `exp`/`exp_m1`: range-reduced modulo $\ln 2$ (`DD_LN_2`), 5 argument halvings + degree-13 Taylor series + 5 `expm1(2x) = 2 ex + ex^2` squarings; small arguments $|x| < 10^{-20}$ short-circuit to $x + \frac{1}{2}x^2$ to preserve subnormal bits without halving into underflow.
  - `ln`/`ln_1p`: exact exponent extraction + `atanh` transform $u = (m - 1)/(m + 1)$ (`|u| \le 0.172`) with degree-33 odd series; small $|x| < 10^{-20}$ short-circuit to $x - \frac{1}{2}x^2$.
  - `sin_cos`: 106-bit Cody–Waite reduction (and 128-bit Payne–Hanek for $|x| \ge 2^{25}$) + 5 halvings + degree-13/14 Taylor series + 5 `1 - cos(2\theta) = 2 \sin^2\theta` doublings; $|x| < 10^{-18}$ short-circuits to $(x, 1)$ since $x^2/2 < 5 \times 10^{-37} \ll 2^{-106}$, preserving subnormal inputs to 0 ULP.
  - `powi`: when positive exponentiation of `|exp|` overflows on negative powers (e.g. `2.0.powi(-1025)`), falls back to `pow_u32(1 / self, |exp|)` to produce accurate subnormal results instead of prematurely underflowing to `0.0`.
  - Audited in [`tests/ulp_audit.rs`](../../tests/ulp_audit.rs) against 100-digit exact oracles across 516 `f64` vectors: every `DoubleDouble` elementary rounds to within **0–1 ULP** of the correctly rounded `f64` result.

### 3.2 `DoubleSingle` (`f32` pair, ~48 bits)

`DoubleSingle` applies the exact same Knuth `TwoSum`, Dekker `FastTwoSum`, and FMA/Dekker `TwoProd` error-free transformations to `f32` pairs (`hi: f32, lo: f32`), yielding ~48 bits of significand precision ($u_{\mathrm{ds}} \approx 3 \cdot 2^{-48} \approx 1.1 \times 10^{-14}$), exact `from_f64` / `to_f64` conversion within `f32` exponent range, and bit-level compatibility with GPU `float2` emulated double precision.

### 3.3 Exponent-Range Preconditions Summary

| Primitive | Normal safe band (`f64`) | Behavior outside band |
| :--- | :--- | :--- |
| `two_sum` / `fast_two_sum` | $\|a + b\| \le \Omega$ | Exact down to subnormals (`gradual underflow`) |
| `two_prod` | $2^{-969} \le \|ab\| \le \Omega$ | Residual $e$ may underflow ($\le 2^{-1075}$ abs error) |
| `DoubleDouble` | $2^{-969} \le \|x\| \le 2^{969}$ | `Scaled<DoubleDouble>` used in `broomstick-complex` for full range |
| `DoubleSingle` | $2^{-103} \le \|x\| \le 2^{103}$ | `from_f64` saturates to `±inf` beyond `f32::MAX` |
| `ScaledSum` / `ProductAccumulator` | Full IEEE-754 range | Exact exponent factoring prevents overflow & underflow |
