# Phase-4 Mathematical Proofs & Accuracy Audit: `broomstick-simd::elem`, Global Sensitivity / PCE, Vector AAA Passivity, 4D Monotone Tables, and Certified N-D Krawczyk Roots

This technical note documents the mathematical soundness, error bounds, convexity theorems, and bit-identicality guarantees for the Phase-4 primitives introduced across `BS15`–`BS18` (`broomstick 0.4.0`):

1. **Cross-Architecture `<= 1 ULP` Vectorized Elementary Math (`broomstick-simd::elem`) & Bit-Identical AVX-512F Reductions** (`BS16`)
2. **Global Sensitivity (Saltelli/Jansen Sobol, SRC/SRRC, Morris) & Orthonormal Polynomial Chaos Expansion (`PceModel`)** (`BS15`)
3. **Set-Valued / Vector AAA Shared-Pole Rational Fitting & Weighted Convex Passivity Enforcement** (`BS17`)
4. **4D Bernstein–Bézier Monotone Hermite Lookup Tables (`MonotoneQuadricubicGrid`)** (`BS17`)
5. **Certified Multivariate Interval Newton / Krawczyk Root Isolation (`broomstick-roots::interval_newton_nd`)** (`BS18`)

---

## 1. `broomstick-simd::elem` Range Reduction, Error Bounds (`<= 1 ULP`), and AVX-512F Bit-Identicality

### 1.1 Branchless IEEE-754 Exponent Construction & Decomposition

All five backends (`aarch64` NEON, `x86_64` AVX2+FMA, `x86_64` AVX-512F, `wasm32` `simd128`, and `#![forbid(unsafe_code)]` portable) avoid integer–float conversion instructions by using exact floating-point magic constants:

- **Exact power-of-two construction `exp2_int(k)`**:
  - In `f64`, for any exact integer $k \in [-1021, 1021]$, $k + 1023 \in [2, 2044]$ fits inside the low 11 bits of the binary64 significand of $2^{52} + (k + 1023)$. Adding $M_{64} = 2^{52} + 1023 = 4\,503\,599\,627\,371\,519.0$ and shifting the raw 64-bit pattern left by 52 places yields `((k + 1023) as u64) << 52`, which is **exact** $2^k$.
  - In `f32`, for $k \in [-126, 126]$, adding $M_{32} = 2^{23} + 127 = 8\,388\,735.0$ and shifting left by 23 places yields exact $2^k$.
- **Exact exponent extraction `frexp_sqrt2(x)`**:
  - For positive normal $x$ with raw IEEE bits $u$, $e_{\text{biased}} = u \gg 52 \in [1, 2046]$. Bitwise OR with `0x4330_0000_0000_0000` ($2^{52}$) followed by subtracting $M_{64}$ yields exact $e = e_{\text{biased}} - 1023$ as `f64` with zero rounding error. Masking the mantissa to $[1, 2)$ and branching vector-wise on $m > \sqrt{2}$ (`m *= 0.5`, `e += 1`) places $m \in [\sqrt{1/2}, \sqrt{2}]$ so $f = m - 1$ is **exact** by Sterbenz's Lemma.

### 1.2 Cody–Waite Constants & Polynomial Error Bounds

1. **Exponential (`exp_into`, `expm1_into`)**:
   - Let $\ln 2 = \mathrm{LN2\_HI} + \mathrm{LN2\_LO} + \varepsilon$ where:
     - `f64`: $\mathrm{LN2\_HI} = \text{0x3fe62e42fefa3800}$ (11 trailing zero significand bits, so $k \cdot \mathrm{LN2\_HI}$ is **exact** even without FMA for $|k| \le 2048$), $\mathrm{LN2\_LO} = \text{0x3d2ef35793c76730}$, $|\varepsilon| < 2 \times 10^{-31} < 2^{-102}$.
     - `f32`: three-part split (`0x3f317200`, `0x35bfbe8e`, `0x29779abd`), exact to $< 2^{-50}$.
   - For $|r| \le \frac{\ln 2}{2} \approx 0.3466$ (and direct band $|x| \le 0.55$ in `expm1_into` to avoid the $k = 1$ cancellation spike near $x \approx 0.35$–$0.50$), the degree-15 Estrin polynomial for $e^r - 1$ has truncation error:
     $$\left|\sum_{n=16}^\infty \frac{r^n}{n!}\right| \le \frac{0.55^{16}}{16!} \approx 3.4 \times 10^{-18} \ll 2^{-53}.$$
   - For $|x| > 0.55$ in `expm1_into`, $2^k - 1$ is exact in `f64` for all $-53 \le k \le 53$, eliminating cancellation in $2^k(1 + p(r)) - 1 = (2^k - 1) + 2^k p(r)$. Signed zero `-0.0` is preserved bit-for-bit via explicit `x == 0.0` selection.

2. **Logarithms (`ln_into`, `ln_1p_into`)**:
   - With $f = m - 1$ exact ($m \in [\sqrt{1/2}, \sqrt{2}]$) and $s = f / (2 + f)$ ($|s| \le \frac{\sqrt{2}-1}{\sqrt{2}+1} \approx 0.17157$), Sun/fdlibm's algebraic identity:
     $$\ln(1 + f) = f - \frac{1}{2} f^2 + s \left(\frac{1}{2} f^2 + R(s^2)\right), \qquad R(z) = 2 z \sum_{k=1}^{\infty} \frac{z^{k-1}}{2k + 1}$$
     keeps the leading term $f$ exact and attenuates any rounding error in $s$ by $|s| \le 0.172$. Truncating `f64` at $z^9 / 21$ gives truncation error $\le 2 \cdot 0.1716^{21} / 23 \approx 7.5 \times 10^{-18} \ll 2^{-53}$.
   - `ln_1p_into` evaluates the same identity directly on $|x| \le 0.29$ (with $f = x$, $e = 0$) and uses exact TwoSum residual $c = (1 + x)_{\text{rem}}$ with $\ln(1 + x) = \ln(u) + c / u$ outside $[-0.29, 0.29]$.

3. **Simultaneous Sine/Cosine (`sin_cos_into`)**:
   - Three-part 119-bit Cody–Waite $\pi/2$ split (`0x3ff921fb54400000`, `0x3dd0b4611a600000`, `0x3ba3198a2e037073`) with 22 and 20 trailing zero bits makes $k \cdot P_1$ and $k \cdot P_2$ exact for all $|k| < 2^{20}$ (`|x| <= 524_288.0`).
   - Quadrant bits $q = (k + 1.5 \cdot 2^{52})_{\text{bits}} \mathbin{\&} 3$ select swap (`q & 1`), sine sign (`(q & 2) << 62`), and cosine sign (`((q + 1) & 2) << 62`) completely branchlessly; large $|x| > 2^{19}$ lanes fall back to exact 128-bit Payne–Hanek reduction.

4. **Hyperbolic Tangent (`tanh_into`)**:
   - Direct Lambert continued-fraction Padé $[7/8]$ (`f64`) / $[3/4]$ (`f32`) for $|x| \le 0.6$: $\tanh(|x|) = |x| + |x|^3 P(|x|^2) / Q(|x|^2)$ has truncation error $< 10^{-19}$ (`f64`) and avoids the 3-rounding-step `e2 / (e2 + 2)` spike near $|x| \approx 0.25$.
   - For $0.6 < |x| < 20.0$, $\tanh(|x|) = 1 - \frac{2}{e^{2|x|} + 1}$ has $e^{2|x|} > 3.32$, guaranteeing zero cancellation and error $\le 1\text{ ULP}$.

5. **FMA-Refined Reciprocal Square Root (`recip_sqrt_into`)**:
   - Given IEEE correctly rounded $s = \sqrt{x}$ ($x = s^2 + e_s$ with $e_s = \operatorname{fma}(-s, s, x)$) and $r = \operatorname{fl}(1 / s)$ ($1 - s r = e_d = \operatorname{fma}(-s, r, 1)$):
     $$\frac{1}{\sqrt{x}} = \frac{1}{s}\left(1 + \frac{e_s}{s^2}\right)^{-1/2} = r\left(1 + e_d - \frac{1}{2} r (e_s r) + O(u^2)\right).$$
   - Single-step refinement yields $< 0.51\text{ ULP}$ with FMA and $\le 1\text{ ULP}$ without FMA (`wasm32`), while preserving all IEEE-754 `rSqrt` edge cases (`+0 -> +∞`, `-0 -> -∞`, `+∞ -> +0`, `< 0 -> NaN`).

6. **Overflow-Safe `limexp_into` & `softplus_into`**:
   - `limexp_into` precomputes `DoubleDouble::from(x_max).exp()` once outside the loop and evaluates $e^{x_{\max}}\bigl(1 + d + \frac{1}{2} d \frac{d}{1 + d}\bigr)$ for $d = x - x_{\max} > 0$, preventing $d^2$ overflow up to $x = 10^{300}$ while achieving $\le 1\text{ ULP}$ against 105-bit `DoubleDouble` references.
   - `softplus_into` computes $\max(x, 0) + \operatorname{ln\_1p}(e^{-|x|})$ across $|x| \le 708$, preventing overflow for all finite $x$.

### 1.3 Measured 100-Digit Oracle ULP Audit (`tests/ulp_audit.rs`)

| Kernel | `f64` Max ULP (100-digit oracle) | `f32` Max ULP (100-digit oracle) |
| :--- | :---: | :---: |
| `exp_into` | **1** | **1** |
| `expm1_into` | **0** | **1** |
| `ln_into` | **0** | **1** |
| `ln_1p_into` | **0** | **0** |
| `sin_cos_into` (`sin` / `cos`) | **1 / 1** | **1 / 0** |
| `tanh_into` | **0** | **0** |
| `sqrt_into` | **0** | **0** |
| `recip_sqrt_into` (`DoubleDouble` ref) | **<= 1** | **<= 1** |
| `limexp_into` (`DoubleDouble` ref) | **<= 1** | **<= 1** |
| `softplus_into` (`DoubleDouble` ref) | **<= 1** | **<= 1** |

### 1.4 Bit-Identical AVX-512F 2×4-Lane / 4×4-Lane Neumaier Reductions

In `crates/broomstick-simd/src/avx512.rs`, floating-point Neumaier compensation is non-associative across different lane counts. To utilize 512-bit loads, sign-bit clears (`sum_abs`), products (`dot_blocked_neumaier`), and scaled squares (`norm_l2`) while remaining **100% bit-identical** to `portable`, `avx2`, and `neon`:

- Each 512-bit `__m512d` (`8 × f64`) is computed at full 512-bit width, then extracted into low/high 256-bit halves (`_mm512_castpd512_pd256`, `_mm512_extractf64x4_pd::<1>`) and fed sequentially into the exact 4-lane Neumaier recurrence `neumaier_step_pd`.
- Each 512-bit `__m512` (`16 × f32`) is extracted into four 128-bit quarters (`0, 1, 2, 3`) and fed sequentially into `neumaier_step_ps`.
- Therefore lane $l \in \{0, 1, 2, 3\}$ receives the **exact identical ordered sequence** $(v_l, v_{l+4}, v_{l+8}, \dots)$ across every architecture.
- For `min_max` and `max_abs`, NaN-ignoring, signed-zero-ordered `minNum`/`maxNum` is strictly associative and commutative across finite/infinite/signed-zero inputs, so folding 8→4→2→1 (`f64`) and 16→8→4→2→1 (`f32`) is bit-identical to `portable`.

---

## 2. Global Sensitivity (Saltelli/Jansen) & Orthonormal PCE Variance Decomposition (`BS15`)

### 2.1 Saltelli & Jansen Unbiased Sobol Estimators

For independent inputs $\mathbf{X} \in \mathbb{R}^d$ and square-integrable response $Y = f(\mathbf{X})$ with variance $V = \operatorname{Var}(Y) > 0$, let $A, B \in \mathbb{R}^{N \times d}$ be independent QMC/MC sample matrices and $A_B^{(i)}$ denote $A$ with column $i$ replaced by column $i$ of $B$.

- **Saltelli (2010) First-Order Estimator**:
  $$\widehat{V}_i = \frac{1}{N} \sum_{k=1}^{N} f(B_k) \bigl(f((A_B^{(i)})_k) - f(A_k)\bigr).$$
  Taking expectations: since $B_k$ and $A_k$ are independent, $\mathbb{E}[f(B_k) f(A_k)] = \mu^2$; since $B_k$ and $(A_B^{(i)})_k$ share coordinate $i$ and are otherwise independent, $\mathbb{E}[f(B_k) f((A_B^{(i)})_k)] = \mathbb{E}[\mathbb{E}[Y \mid X_i]^2]$. Subtracting gives $\mathbb{E}[\widehat{V}_i] = \operatorname{Var}(\mathbb{E}[Y \mid X_i]) = V \cdot S_i$.
- **Jansen (1999) Total-Effect Estimator**:
  $$\widehat{V}_{T_i} = \frac{1}{2N} \sum_{k=1}^{N} \bigl(f(A_k) - f((A_B^{(i)})_k)\bigr)^2.$$
  Conditioning on $\mathbf{X}_{\sim i}$: $f(A_k)$ and $f((A_B^{(i)})_k)$ are conditionally i.i.d. given $\mathbf{X}_{\sim i}$, so $\frac{1}{2}\mathbb{E}[(f(A_k) - f((A_B^{(i)})_k))^2 \mid \mathbf{X}_{\sim i}] = \operatorname{Var}(Y \mid \mathbf{X}_{\sim i})$. Taking outer expectation gives $\mathbb{E}[\widehat{V}_{T_i}] = \mathbb{E}[\operatorname{Var}(Y \mid \mathbf{X}_{\sim i})] = V \cdot S_{T_i}$, and $\widehat{V}_{T_i} \ge 0$ unconditionally.

### 2.2 Orthonormal PCE Variance Decomposition (Sudret 2008) & Exact LOO-CV

Let $\{\Psi_\alpha(\boldsymbol{\xi})\}_{\alpha \in \mathcal{A}}$ be the tensor-product orthonormal polynomial basis ($\Psi_\alpha(\boldsymbol{\xi}) = \prod_{j=0}^{d-1} \psi_{\alpha_j}^{(j)}(\xi_j)$ with $\mathbb{E}[\Psi_\alpha \Psi_\beta] = \delta_{\alpha\beta}$ and $\Psi_{\mathbf{0}} \equiv 1$), built from normalized probabilist's Hermite polynomials ($\xi_j \sim \mathcal{N}(0, 1)$) and normalized Legendre polynomials ($\xi_j \sim \mathrm{Uniform}[-1, 1]$). For $Y \approx \sum_{\alpha \in \mathcal{A}} c_\alpha \Psi_\alpha(\boldsymbol{\xi})$:

1. **Exact Mean & Variance**:
   $$\mu = \mathbb{E}[Y] = c_{\mathbf{0}}, \qquad V = \operatorname{Var}(Y) = \sum_{\alpha \in \mathcal{A} \setminus \{\mathbf{0}\}} c_\alpha^2.$$
2. **Exact Analytical Sobol Indices**:
   Grouping multi-indices $\mathcal{A}_i = \{\alpha \in \mathcal{A} : \alpha_i > 0 \land \alpha_k = 0\ \forall k \ne i\}$ and $\mathcal{A}_{T_i} = \{\alpha \in \mathcal{A} : \alpha_i > 0\}$:
   $$S_i = \frac{1}{V} \sum_{\alpha \in \mathcal{A}_i} c_\alpha^2, \qquad S_{T_i} = \frac{1}{V} \sum_{\alpha \in \mathcal{A}_{T_i}} c_\alpha^2.$$
3. **Exact Hat-Matrix Analytical Leave-One-Out MSE**:
   In `PceModel::fit_ols`, thin modified Gram–Schmidt QR factors the design matrix $\Phi = Q R$ ($Q^\top Q = I_P$). The diagonal leverages of the projection matrix $H = \Phi (\Phi^\top \Phi)^{-1} \Phi^\top = Q Q^\top$ are $h_{kk} = \sum_{p=0}^{P-1} Q_{kp}^2 \in [0, 1]$. By the Sherman–Morrison rank-1 downdate identity, the leave-one-out residual at sample $k$ satisfies $y_k - \hat{y}_k^{(-k)} = \frac{y_k - \hat{y}_k}{1 - h_{kk}}$, giving exact $\mathrm{MSE}_{\mathrm{LOO}} = \frac{1}{N} \sum_{k=1}^N \left(\frac{y_k - \hat{y}_k}{1 - h_{kk}}\right)^2$ in $O(N P)$ with zero refits.

---

## 3. Set-Valued / Vector AAA & Weighted Convex Passivity Enforcement (`BS17`)

### 3.1 Shared-Pole Stacked Block-Loewner Formulation

For a $P \times Q$ complex matrix response $H(z) \in \mathbb{C}^{P \times Q}$ with $E = P Q$ entries and per-entry normalization factors $s_e > 0$, `VectorAaaApproximant` represents every entry with **one common denominator**:

$$R_e(z) = \frac{\sum_{j=1}^m \frac{w_j H_e(s_j)}{z - s_j}}{\sum_{j=1}^m \frac{w_j}{z - s_j}}, \qquad e \in \{0, \dots, E - 1\}.$$

Linearizing $D(z_i) H_e(z_i) - N_e(z_i) = 0$ over all test nodes $z_i \notin \{s_1, \dots, s_m\}$ and all entries $e$ yields the single stacked block-Loewner system $L \mathbf{w} \approx \mathbf{0}$ with entries $L_{(i, e), j} = s_e^{-1} \frac{H_e(z_i) - H_e(s_j)}{z_i - s_j}$. Minimizing $\|L \mathbf{w}\|_2$ over $\|\mathbf{w}\|_2 = 1$ via thin Householder QR + one-sided Jacobi SVD produces a single scalar weight vector $\mathbf{w}$ whose denominator zeros $D(p_k) = 0$ are the shared poles of the entire $P \times Q$ network.

### 3.2 Convexity of Passivity Cones & Exact Weighted Half-Space Projections

With fixed strictly LHP poles $\{p_1, \dots, p_K\}$ ($\operatorname{Re}(p_k) < 0$), the matrix macromodel

$$H_\theta(j\omega) = D + \sum_{k=1}^{K} \frac{R_k}{j\omega - p_k} = \sum_{m=0}^{K} \phi_m(\omega) M_m, \qquad \phi(\omega) = \bigl[1,\; (j\omega - p_1)^{-1}, \dots, (j\omega - p_K)^{-1}\bigr]^\top$$

depends **linearly** on the parameter tuple $\theta = (M_0, M_1, \dots, M_K) = (D, R_1, \dots, R_K)$.

**Theorem (Convexity & Minimum-Energy Half-Space Projection).**
1. The scattering passive set $\mathcal{P}_S = \{\theta : \forall \omega,\; \sigma_{\max}(H_\theta(j\omega)) \le 1\}$ and the admittance positive-real set $\mathcal{P}_Y = \{\theta : \forall \omega,\; \lambda_{\min}(\tfrac{1}{2}(H_\theta(j\omega) + H_\theta(j\omega)^*)) \ge 0\}$ are **closed convex sets** in $\theta$, because $\sigma_{\max}(\cdot)$ is a convex operator norm and $\lambda_{\min}(\tfrac{1}{2}(\cdot + \cdot^*))$ is a concave spectral function.
2. Given any SPD metric $W^{-1} = R^* R$ on the basis space (chosen from the QR factor $R$ of the sample Cauchy matrix $A$, so $\langle \Delta\theta, \Delta\theta \rangle_{R^*R} = \sum_i \|H_{\Delta\theta}(z_i)\|_F^2$ measures exact in-band $L^2$ perturbation energy):
   - **Scattering violation** at $\omega^*$ with top singular triple $(\sigma_{\max}, \mathbf{u}, \mathbf{v})$ ($\sigma_{\max} = \operatorname{Re}(\mathbf{u}^* H(j\omega^*) \mathbf{v}) > 1$): the linear supporting constraint is $\operatorname{Re}(\mathbf{u}^* H_{\theta + \Delta\theta}(j\omega^*) \mathbf{v}) \le 1 - \epsilon$. Minimizing $\frac{1}{2} \|\Delta\theta\|_{R^*R}^2$ subject to this single linear inequality gives the unique closed-form KKT solution:
     $$\Delta M_m = -\frac{\sigma_{\max} - (1 - \epsilon)}{\operatorname{Re}(\phi(\omega^*)^\top g)} \, g_m \, (\mathbf{u} \mathbf{v}^*), \qquad g = (R^* R)^{-1} \overline{\phi(\omega^*)}.$$
   - **Admittance violation** at $\omega^*$ with bottom eigenpair $(\lambda_{\min}, \mathbf{v})$ ($\lambda_{\min} = \operatorname{Re}(\mathbf{v}^* H(j\omega^*) \mathbf{v}) < 0$): the supporting constraint is $\operatorname{Re}(\mathbf{v}^* H_{\theta + \Delta\theta}(j\omega^*) \mathbf{v}) \ge \epsilon$, giving:
     $$\Delta M_m = +\frac{\epsilon - \lambda_{\min}}{\operatorname{Re}(\phi(\omega^*)^\top g)} \, g_m \, (\mathbf{v} \mathbf{v}^*).$$
3. By Polyak / Agmon–Motzkin–Schoenberg convex projection theory, each step strictly decreases the $W^{-1}$-distance $\|\theta^{(t)} - \theta^*\|_{R^*R}^2$ to every strictly passive point $\theta^* \in \operatorname{int}(\mathcal{P})$ (Fejér monotonicity), guaranteeing convergence to a strictly passive macromodel with minimal in-band distortion.

---

## 4. 4D Bernstein–Bézier `MonotoneQuadricubicGrid` Convex-Hull Bounds (`BS17`)

On each 4D cell $\prod_{a=0}^3 [x_a^{(i_a)}, x_a^{(i_a + 1)}]$, the quadricubic Hermite polynomial has an equivalent tensor-product Bernstein–Bézier control net $B_{k_0, k_1, k_2, k_3}$ ($k_a \in \{0, 1, 2, 3\}$):

1. **Edge monotonicity & positivity**: Along every 1D grid line, PCHIP slopes are tightened so every interval's endpoint slopes $(s_0, s_1)$ satisfy $s_0 / \delta \ge 0$, $s_1 / \delta \ge 0$, and $(s_0 + s_1)/\delta \le 3$, ensuring the 1D Bézier control polygon $(b_0, b_1, b_2, b_3)$ is monotone without overshoot. When `enforce_positivity == true`, clamping $s_0 \ge -3 f_0 / h$ and $s_1 \le 3 f_1 / h$ guarantees $b_1, b_2 \ge 0$.
2. **Face twist clamping**: On all $\binom{4}{2} = 6$ coordinate planes (`01, 02, 03, 12, 13, 23`), each knot's mixed partial $f_{ab}$ is clamped into the intersection of all 4 incident cells' Bernstein monotonicity and positivity intervals (`clamp_2d_corner_twist`).
3. **Zero higher-order twists**: Setting all 3rd and 4th mixed partials to zero eliminates interior cell oscillations while retaining exact $C^1$ continuity across all cell faces and enabling exact zero-allocation 16-corner evaluation of $(f, \nabla f) \in \mathbb{R} \times \mathbb{R}^4$.

---

## 5. Certified Multivariate Interval Newton / Krawczyk (`BS18`)

For $\mathbf{f} \in C^1(\mathbf{X}, \mathbb{R}^D)$ on a compact box $\mathbf{X} \subset \mathbb{R}^D$ ($D \in 2..=6$) with inclusion-isotonic interval extensions $F(\mathbf{X}) \supseteq \{\mathbf{f}(\mathbf{x}) : \mathbf{x} \in \mathbf{X}\}$ and $J(\mathbf{X}) \supseteq \{D\mathbf{f}(\mathbf{x}) : \mathbf{x} \in \mathbf{X}\}$, midpoint $\mathbf{m} = \operatorname{mid}(\mathbf{X})$, and **any** finite real matrix $Y \in \mathbb{R}^{D \times D}$, define the Krawczyk operator:

$$K(\mathbf{X}) = \mathbf{m} - Y \cdot F(\mathbf{m}) + (I - Y \cdot J(\mathbf{X})) \cdot (\mathbf{X} - \mathbf{m}).$$

**Theorem (Krawczyk 1969; Moore 1977; Neumaier 1990 Theorem 5.1.8).**
Let $\mathbf{g}(\mathbf{x}) = \mathbf{x} - Y \mathbf{f}(\mathbf{x})$. By the multivariate Mean Value Theorem, for every $\mathbf{x} \in \mathbf{X}$ and each coordinate $i$, there exists $\boldsymbol{\xi}_i \in \mathbf{X}$ on the segment $[\mathbf{m}, \mathbf{x}]$ such that:

$$g_i(\mathbf{x}) = m_i - (Y \mathbf{f}(\mathbf{m}))_i + \sum_{j=0}^{D-1} \bigl(I - Y D\mathbf{f}(\boldsymbol{\xi}_i)\bigr)_{ij} (x_j - m_j) \in K_i(\mathbf{X}).$$

Consequently:
1. **Zero Containment & Root-Free Exclusion**: Every zero $\mathbf{x}^* \in \mathbf{X}$ of $\mathbf{f}$ satisfies $\mathbf{g}(\mathbf{x}^*) = \mathbf{x}^* \in K(\mathbf{X}) \cap \mathbf{X}$. Therefore, if $K(\mathbf{X}) \cap \mathbf{X} = \emptyset$ (or if $0 \notin F_i(\mathbf{X})$ for any $i$), $\mathbf{X}$ contains **no zero** of $\mathbf{f}$.
2. **Certified Existence (Brouwer)**: If $K(\mathbf{X}) \subseteq \mathbf{X}$, then $\mathbf{g}$ maps the compact convex box $\mathbf{X}$ continuously into itself; by the Brouwer Fixed-Point Theorem, $\mathbf{g}$ has at least one fixed point $\mathbf{x}^* \in K(\mathbf{X}) \subseteq \mathbf{X}$.
3. **Certified Nonsingularity & Uniqueness (Banach)**: `interval_newton_nd_all` certifies `RootBoxStatus::Unique` **only** when BOTH:
   - $K(\mathbf{X}) \subset \operatorname{int}(\mathbf{X})$ (strict coordinate-wise interior inclusion $\underline{X}_i < \underline{K}_i$ and $\overline{K}_i < \overline{X}_i$ for all $i$), AND
   - the outward-rounded upper bound on $\|I - Y J(\mathbf{X})\|_\infty = \max_i \sum_j \operatorname{mag}((I - Y J(\mathbf{X}))_{ij})$ is strictly $< 1$.
   Then for every real matrix $A \in J(\mathbf{X})$, $\|I - Y A\|_\infty < 1$, which implies both $Y$ and $A$ are **nonsingular** (Neumann series $(I - (I - YA))^{-1} = \sum_{k=0}^\infty (I - YA)^k$ converges!). Hence $\mathbf{g}(\mathbf{x}^*) = \mathbf{x}^* \implies Y \mathbf{f}(\mathbf{x}^*) = \mathbf{0} \implies \mathbf{f}(\mathbf{x}^*) = \mathbf{0}$, and $\mathbf{g}$ is a strict contraction on $\mathbf{X}$ in $\|\cdot\|_\infty$, certifying that $\mathbf{x}^* \in K(\mathbf{X}) \cap \mathbf{X}$ is the **unique** zero of $\mathbf{f}$ in $\mathbf{X}$.
4. **Post-Coalescence $\epsilon$-Inflation Soundness**: When a simple zero lies directly on a bisection hyperplane, adjacent `Possible` sub-boxes are coalesced into their hull $\mathbf{H}$ and inflated slightly ($\mathbf{H}_{\text{infl}} \subseteq \text{domain}$). Because the exact same Krawczyk–Moore–Brouwer criterion is evaluated on $\mathbf{H}_{\text{infl}}$, upgrading a box to `RootBoxStatus::Unique` preserves 100% mathematical rigor while eliminating spurious boundary splits (verified on all 3 DC operating points of a bistable cross-coupled CMOS latch, including the symmetric origin $(0, 0)$).

---

## 6. Formal Verification (`Kani`) & Fuzzing (`cargo-fuzz`) Inventory

Committed mechanized harnesses and fuzz targets executed via `python3 scripts/verify_formal.py`:

| Crate / Target | Location | Verified Properties |
| :--- | :--- | :--- |
| `broomstick-core` | `crates/broomstick-core/src/kani_proofs.rs` | `two_sum`/`fast_two_sum` zero-NaN & exactness, `smooth` monotonicity/positivity/non-overflow invariants |
| `broomstick-interval` | `crates/broomstick-interval/src/kani_proofs.rs` | Outward-rounded endpoint enclosure soundness, `TaylorModel` & `MultiTaylorModel` remainder containment |
| `broomstick-views` | `crates/broomstick-views/src/kani_proofs.rs` | Zero-UB strided bounds & `split_quadrants` disjointness |
| `broomstick-roots` | `crates/broomstick-roots/src/kani_proofs.rs` | `next_toward` strict ULP progress, midpoint interiority, and 2D Krawczyk contraction/pruning invariants |
| `fuzz/interval_decimal` | `fuzz/fuzz_targets/interval_decimal.rs` | `parse_bounds` + `decimal_bounds` containment round-trip (`f64` & `f32`) |
| `fuzz/aaa_rational` | `fuzz/fuzz_targets/aaa_rational.rs` | Real/Complex/Vector AAA fitting, pole extraction, stability & passivity enforcement |
| `fuzz/pot_mle` | `fuzz/fuzz_targets/pot_mle.rs` | POT PWM/MLE fitting, `Gpd`/`Gev` CDF monotonicity & tail quantiles |
| `fuzz/continuation` | `fuzz/fuzz_targets/continuation.rs` | Keller pseudo-arclength `ContinuationStepper` fold traversal finiteness |
