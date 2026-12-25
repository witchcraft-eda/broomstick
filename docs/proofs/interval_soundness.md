# Interval Arithmetic Soundness Proof

This note establishes the mathematical containment (inclusion-monotonicity) invariants of [`broomstick-interval`](../../crates/broomstick-interval/src/) across its three layers:

1. **Software integer outward-rounding kernel** ([`kernel.rs`](../../crates/broomstick-interval/src/kernel.rs)),
2. **Hardware-accelerated directed-rounding batch engine & FP environment scopes** ([`hardware.rs`](../../crates/broomstick-interval/src/hardware.rs)),
3. **Exact rational / fixed-point `BigInt` transcendental enclosures** ([`functions/`](../../crates/broomstick-interval/src/functions/)).

---

## 1. Fundamental Containment Invariant

Every non-empty `Interval<F>` stores an ordered pair of endpoints $(a, b) \in \mathbb{F}_{\pm\infty}^2$ with $a \le b$, $a < +\infty$, $b > -\infty$, representing the closed real set

$$\gamma([a, b]) = \{ x \in \mathbb{R} \mid a \le x \le b \}.$$

The empty interval represents $\gamma(\varnothing) = \varnothing$. Zero endpoints are canonicalized as $(-0.0, +0.0)$ so sign-preserving negation works uniformly without altering $\gamma$.

**Soundness Requirement:** For every real $k$-ary operation $f: D \subseteq \mathbb{R}^k \to \mathbb{R}$ and inputs $X_1, \dots, X_k$:

- If $\gamma(X_1) \times \dots \times \gamma(X_k) \subseteq D$, then the returned interval $Y = F(X_1, \dots, X_k)$ satisfies

  $$\{ f(x_1, \dots, x_k) \mid x_i \in \gamma(X_i) \} \subseteq \gamma(Y).$$

- If any point lies outside $D$, domain-restricted operations return `Err(EnclosureError::OutsideDomain)` (or `DivisionByZero` for division across $0$, while `div_split` returns the IEEE 1788.1 extended disjoint union `Split::{Empty, One, Two}`).

---

## 2. Integer Kernel Outward-Rounding Proof (`kernel.rs`)

Because Rust/LLVM does not guarantee preservation of runtime floating-point rounding modes across optimizer passes (`fenv`), scalar interval operations in `kernel.rs` perform **zero floating-point arithmetic**. Instead, every finite endpoint $x \in \mathbb{F}$ is decoded bit-exactly into `(sign, significand, exponent)` representing $x = \pm m \cdot 2^e$:

- **Directed rounding `round(q, up)`:** Given an exact rational $q = N / D$ (or exact scaled integer sum/product/quotient/square root):
  - For positive $q$: compute the exact integer floor $n = \lfloor q \cdot 2^{-s} \rfloor$ and remainder $r = N \bmod (D \cdot 2^s)$ at target exponent shift $s = \max(\lfloor \log_2 q \rfloor - p + 1, e_{\min} - p + 1)$.
  - Downward rounding (`up = false`) emits $n$; upward rounding (`up = true`) emits $n + \mathbf{1}_{r > 0}$.
  - For negative $q$: outward rounding reflects symmetrically ($\nabla(-q) = -\triangle(q)$, $\triangle(-q) = -\nabla(q)$).
  - Overflow beyond `F::MAX` maps to `F::MAX` when rounding toward $-\infty$ and $+\infty$ when rounding toward $+\infty$; underflow below `min_subnormal` maps to $0$ when rounding down and `min_subnormal` when rounding up.
- **Exactness:** Every scalar primitive (`add`, `sub`, `mul`, `divide`, `sqrt`, `hypot_point`, `pow_u32`, `midpoint`, `radius`) computes the **tightest representable** outward-rounded IEEE-754 endpoint (0-ULP outward rounding), independent of the calling thread's hardware `FPCR` / `MXCSR` rounding mode or FTZ/DAZ bits!
- **Endpoint monotonicity (`corners`):**
  - Addition/subtraction are monotone in each argument: $[a, b] + [c, d] = [\nabla(a+c), \triangle(b+d)]$.
  - Multiplication and zero-excluding division are bilinear/fractional-linear and attain extrema on the four corners $\{a, b\} \times \{c, d\}$: taking $\min$ of downward-rounded corner evaluations and $\max$ of upward-rounded corner evaluations is guaranteed to enclose the image.
  - `square([a, b])` accounts for dependency ($x \cdot x = x^2 \ge 0$), clamping the lower bound to $0$ whenever $0 \in [a, b]$.

---

## 3. Hardware Batch Engine & FP Control Invariants (`hardware.rs`)

For bulk slice/matrix kernels (`add_into`, `sub_into`, `mul_into`, `checked_div_into`, `sum`, `dot`, `dot_view`, `gemm`), `Batch` accelerates finite operations on `aarch64` using single-direction upward rounding via negation duality:

$$\nabla(x + y) = -\triangle\bigl((-x) + (-y)\bigr), \qquad \nabla(x \cdot y) = -\triangle\bigl((-x) \cdot y\bigr), \qquad \nabla(x / y) = -\triangle\bigl((-x) / y\bigr).$$

### 3.1 Compiler-Barrier & Representation Safety

1. **Scoped RAII mode guard (`Batch`):** Captures the calling thread's original `FPCR` via volatile `mrs`, writes `UPWARD = 1 << 22` (round toward $+\infty$, traps masked, **FTZ = 0** ensuring gradual underflow even if the caller had FTZ enabled), and holds `PhantomData<*mut ()>` (`!Send`, `!Sync`) so the token cannot escape the thread. `Drop` unconditionally restores the exact saved `FPCR` via `msr` on both normal exit and panic unwind.
2. **Opaque integer-register boundary:** Each NEON kernel (`arch::single`, `arch::double`) accepts raw `[u32; 2]` / `[u64; 2]` bit arrays, negates the lower-bound lane by XORing the IEEE sign bit (`1 << 31` or `1 << 63`, performing zero FP ops), executes `fadd`/`fmul`/`fdiv`/`fmax` inside a single `asm!` block, and extracts results directly back to integer registers via `umov`. LLVM never sees an `f32`/`f64` value across the `Batch` boundary and therefore cannot hoist, sink, constant-fold, or reorder FP operations across the `FPCR` writes.
3. **Finite-only fast path:** Any non-finite operand (rays $\pm\infty$) or non-`aarch64` target falls back transparently to the integer kernel in `kernel.rs`, which is bit-identical on finite inputs too.

### 3.2 `with_nearest` Decimal-Conversion Scope

Decimal parsing/formatting invokes standard library conversions that assume default round-to-nearest-even (`RNE`) and gradual underflow. `with_nearest(lower, upper, f)` temporarily switches `FPCR` to `0` (`aarch64`) or `MXCSR` to `0x1F80` (`x86_64`), threading the slice pointers/lengths through the entry `asm!` barrier and `&result` through the exit `asm!` barrier so the compiler cannot hoist parsing before the switch or sink it after restoration, with a `Drop` guard ensuring unwind safety.

**Active Hardware Verification:** [`tests/interval_ieee1788.rs`](../../tests/interval_ieee1788.rs) actively switches the thread's hardware `FPCR` (`aarch64`) / `MXCSR` (`x86_64`) across all 4 IEEE rounding modes (`RNE`, `RTP`, `RTN`, `RTZ`) **plus** flush-to-zero (`FTZ`/`DAZ`), verifying that all 192 100-digit oracle enclosures, all batch kernels, decimal round-trips, and panic-unwind register restorations hold bit-for-bit.

---

## 4. Rational / Fixed-Point `BigInt` Transcendental Enclosures (`functions/`)

Under `feature = "exact"` (now `#![no_std]` + `alloc`), transcendental functions evaluate exact rational endpoints on a certified fixed-point integer grid of scale $S = 2^{192}$ (`FIXED_BITS = 192`).

### 4.1 Certified Constants (`functions/constants.rs`)

- **$\pi$:** Computed via Machin's identity $\pi = 16\arctan(1/5) - 4\arctan(1/239)$ on a $2^{1216}$ grid (`atan_inv_int`). Because the Leibniz series alternates with strictly decreasing terms, halting when $\lfloor S / ((2i+1) q^{2i+1}) \rfloor = 0$ and adding $\pm 1$ grid unit strictly encloses the tail, giving a certified enclosure $[\underline{\pi}, \overline{\pi}]$ of width $< 2^{-1200}$ (sufficient to reduce even `f64::MAX` $\approx 2^{1024}$ to $[-\pi, \pi]$ with $> 170$ spare bits!).
- **$\ln 2$, $\ln 10$, $\arctan(1/2)$:** Computed via $\ln 2 = 2\operatorname{atanh}(1/3)$, $\ln 10 = 3\ln 2 + 2\operatorname{atanh}(1/9)$, and $\arctan(1/2) = \arctan(1/3) + \arctan(1/7)$ on a $2^{256}$ grid (`atanh_inv_int` bounds the positive geometric tail by $\frac{q^2}{q^2 - 1} \cdot \frac{1}{S} < \frac{2}{S}$), yielding widths $< 2^{-238}$.

### 4.2 Fixed-Point Operation & Remainder Truncation Proofs

Every fixed-point addition adds lower/upper bounds directly; every fixed-point multiplication `fixed_mul` takes the minimum `div_floor(scale)` and maximum `div_ceil(scale)` across all four endpoint products; division by positive integer $d$ uses `(lo.div_floor(d), hi.div_ceil(d))`. Finally `enclose_fixed` widens the sum by $\pm 1$ grid unit ($\pm 2^{-192}$), which strictly dominates the Lagrange Taylor remainder in every kernel:

| Function family | Reduced domain | Series terms | Analytic Lagrange remainder bound | Grid margin |
| :--- | :--- | :--- | :--- | :--- |
| `sin`, `cos`, `tan` | $\|r\| \le 13$ (after exact $2k\pi$ shift) | $j = 1 \dots 127$ (deg $\ge 254$) | $\frac{13^{255}}{255!} < 2^{-715} \ll 2^{-192}$ | $\pm 2^{-192}$ |
| `exp`, `exp_m1`, `exp2`, `sinh`, `cosh`, `tanh` | $\|r\| \le \frac{1}{2}$ (after $k\ln 2$ shift) | $j = 1 \dots 56$ (deg $56$) | $\le \frac{2 \cdot 0.5^{57}}{57!} < 2^{-300} \ll 2^{-192}$ | $\pm 2^{-192}$ |
| `ln`, `ln_1p`, `log2`, `log10` | $\|u\| = \left\|\frac{m-1}{m+1}\right\| \le \frac{1}{3}$ | $j = 0 \dots 64$ (odd deg $129$) | $\le \frac{2}{131}\cdot\frac{3^{-131}}{1 - 1/9} < 2^{-214} \ll 2^{-192}$ | $\pm 2^{-192}$ |
| `atan`, `asin`, `acos`, `atan2` | $\|t\| \le 0.27$ (after $\tan(\pi/6)$ / half-angle) | Alternating series until term $= 0$ | Bounded by first omitted term $\le 2^{-192}$ | $\pm 2^{-192}$ |
| `asinh`, `acosh`, `atanh` | Composed via certified `sqrt_rat` & `ln_rat_rational` / `ln_1p` | Exact composition of monotone enclosures | Preserved by inclusion monotonicity | $\pm 2^{-192}$ |
| `cbrt` | Exact integer cube root `BigUint::cbrt` on scaled mantissa | Exact integer $\lfloor \sqrt[3]{M} \rfloor$ and $+1$ if $r^3 < M$ | **0 remainder** (exact integer root!) | Tightest float |

For tiny arguments $|x| < 2^{-32}$, direct analytic Taylor brackets (e.g. $x - x^3/6 \le \sin x \le x$ for $x > 0$, $x + x^2/2 \le e^x - 1 \le x + x^2$ for $x > 0$) bypass the absolute $2^{-192}$ grid so subnormal inputs down to $2^{-1074}$ retain full relative tightness.

### 4.3 Extrema & Monotonicity Over Wide Intervals

- Strictly monotone functions (`exp`, `exp_m1`, `exp2`, `ln`, `ln_1p`, `log2`, `log10`, `cbrt`, `sinh`, `tanh`, `asinh`, `acosh`, `atanh`, `asin`, `acos`, `atan`) evaluate only the two endpoints with directed rounding (reversing endpoint order for decreasing `acos`).
- Non-monotone periodic/even functions (`sin`, `cos`, `cosh`) check analytically whether interior critical points ($k\pi/2$ for `sin`/`cos`, $0$ for `cosh`) fall inside the reduced interval and include the exact extremal values ($\pm 1$ or $1$) before rounding outward.
- `tan` checks for any pole $\pi/2 + k\pi$ inside the reduced rational interval and returns `Err(EnclosureError::OutsideDomain)` if a pole is enclosed or reachable.
- `atan2(Y, X)` checks quadrant signs and returns $[-\pi, \pi]$ whenever a box straddles the negative real branch cut or contains the origin.
