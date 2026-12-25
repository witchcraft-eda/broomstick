# `no_std_math` Range Reduction & Measured ULP Audit

This note proves the precision of trigonometric range reduction in [`broomstick-core::no_std_math`](../../crates/broomstick-core/src/no_std_math/) and records the exact worst-case ULP errors measured against our independent 100-digit Python `Decimal` oracle ([`scripts/generate_oracles.py`](../../scripts/generate_oracles.py), [`tests/ulp_audit.rs`](../../tests/ulp_audit.rs)).

---

## 1. Trigonometric Range Reduction Proof (`no_std_math/trig.rs`)

To evaluate $\sin(x), \cos(x), \tan(x)$ accurately for any finite binary64 $x$, we decompose

$$x = q \cdot \frac{\pi}{2} + r, \qquad q \in \mathbb{Z}, \qquad |r| \le \frac{\pi}{4}.$$

Two complementary reduction regimes guarantee full 53-bit accuracy across the entire IEEE-754 range $|x| \le \mathtt{f64::MAX} \approx 1.7977 \times 10^{308}$:

### 1.1 Moderate Arguments ($|x| < 2^{20}$): 119-Bit Cody–Waite Reduction

For $|x| < 2^{20}$, `f64_sin_cos` computes $q = \operatorname{round}(x \cdot 2/\pi)$ with $|q| \le 667{,}545 < 2^{20}$ and splits $\pi/2$ into three binary64 constants:

$$\frac{\pi}{2} = c_1 + c_2 + c_3 + \delta_{\mathrm{cw}}$$

where:
- $c_1 = \mathtt{PIO2\_HI}$ carries **33 significant bits** (trailing 20 significand bits are zero),
- $c_2 = \mathtt{PIO2\_MID}$ carries **33 significant bits** (trailing 20 significand bits are zero),
- $c_3 = \mathtt{PIO2\_LO}$ carries **53 significant bits**,
- $|\delta_{\mathrm{cw}}| < 2^{-119}$.

Because $|q| < 2^{20}$ fits in 20 integer bits and both $c_1$ and $c_2$ have at least 20 trailing zero bits, **both products $q \cdot c_1$ and $q \cdot c_2$ are exact in `f64`** (zero rounding error!). Furthermore:
- $x - q c_1$ cancels at least 19 leading bits (exact by Sterbenz's lemma whenever $|r|$ is small).
- The total approximation error in $r = ((x - q c_1) - q c_2) - q c_3$ satisfies

  $$|\Delta r| \le |q| \cdot |\delta_{\mathrm{cw}}| + u |q c_3| < 2^{20} \cdot 2^{-119} + 2^{-53} \cdot 2^{20} \cdot 2^{-68} < 2^{-98}.$$

Even for the worst-case binary64 multiple of $\pi/2$ below $2^{20}$ (where $|r| \ge 2^{-35}$ by continued-fraction approximations of $\pi$), the relative error in $r$ satisfies $|\Delta r| / |r| < 2^{-63} \ll 2^{-53}$.

### 1.2 Large Arguments ($2^{20} \le |x| \le \mathtt{f64::MAX}$): 128-Bit Payne–Hanek Reduction

For $|x| \ge 2^{20}$, `payne_hanek_reduce(x)` multiplies the 53-bit significand $m \in [2^{52}, 2^{53})$ of $|x| = m \cdot 2^{e - 52}$ by the exact binary expansion of $\frac{1}{2\pi}$ stored in `INV_TAU: [u64; 20]` (1,216 fractional bits, covering $e \le 1023$ with $> 140$ guard bits beyond the exponent!).

1. Skipping integer turns (bits strictly above bit position $0$ of $x / (2\pi)$), we extract three contiguous 64-bit words `word(0)`, `word(1)`, `word(2)` starting at bit offset `start = 64 + e - 52`, representing $192$ consecutive fractional bits of $2^{e - 52} / (2\pi)$.
2. Forming `turns = (high * m) + ((word(2) * m) >> 64)` modulo $2^{128}$ retains **128 fractional bits** of $x / (2\pi)$ with truncation error strictly below $2^{-127}$ turns (i.e., $< 2\pi \cdot 2^{-127} < 2^{-124}$ radians!).
3. By Kahan's theorem (the closest any binary64 float can approach a nonzero integer multiple of $\pi/2$ is $\ge 2^{-61}$ radians, attained near $x \approx 6.38 \times 10^{139}$), 128 fractional bits leaves at least $124 - 61 = \mathbf{63}$ **valid bits** after cancellation—10 full guard bits beyond `f64`'s 53-bit significand!
4. Rounding `turns` to the nearest quarter-turn yields `(quadrant, remainder)` with $|r| \le \pi/4$, and converting `(remainder as f64) * scale_pow2(FRAC_PI_2, -128)` recovers $r$ to within $0.51$ ULP across the entire `f64` exponent range up to `f64::MAX`.

### 1.3 Kernel Polynomial Truncation on $|r| \le \pi/4$

- $\sin(r)$ uses a degree-17 odd Maclaurin polynomial: $|R_{17}(r)| \le \frac{(\pi/4)^{19}}{19!} \approx 8.3 \times 10^{-20} < 2^{-63} \ll 2^{-53}$.
- $\cos(r)$ uses a degree-16 even Maclaurin polynomial: $|R_{16}(r)| \le \frac{(\pi/4)^{18}}{18!} \approx 2.0 \times 10^{-18} < 2^{-58} \ll 2^{-53}$.

### 1.4 Note on `std::f64::atanh` / `std::f32::atanh` Near `-1`

During our 100-digit oracle audit (`BS05`), `tests/ulp_audit.rs` caught a known accuracy defect in Rust's `std::f64::atanh` and `std::f32::atanh`: evaluating `0.5 * ((2x)/(1 - x)).ln_1p()` directly for $x = -(1 - 2^{-53})$ rounds $1 - x = 2 - 2^{-53}$ up to $2.0$, causing an error of $\frac{1}{2}\ln 2 \approx 0.3466$ ($9.7 \times 10^{13}$ ULPs in `f64`, $3.6 \times 10^{5}$ ULPs in `f32`). `broomstick-core`'s `Elementary::atanh` now folds odd symmetry (`self.abs().atanh().copysign(self)`) under `std` as well as `no_std`, bringing both paths to **0–1 ULP** across $(-1, 1)$.

---

## 2. Measured Worst-Case ULP Audit Tables (`BS05`)

All values below were measured directly by running:

```sh
cargo test --test ulp_audit --no-default-features --features core -- --nocapture
```

against 1,245 independent 100-digit Python `Decimal` reference vectors (`tests/oracles/*.tsv`), covering subnormals (`from_bits(1)`), `MIN_POSITIVE`, binade transitions, near-zero cancellation regimes, domain boundaries (`±1.0.next_down/up()`), deep tails (`p = 1e-300`, `x = -37`), and Payne–Hanek arguments up to `2^1000` and `f64::MAX` / `f32::MAX`.

### 2.1 `broomstick-core::no_std_math` (`Elementary` / `Float`, `#![no_std]`)

| Function | `f64` max ULP (516 vectors) | `f32` max ULP (456 vectors) | Domain highlights audited |
| :--- | :---: | :---: | :--- |
| `sqrt` | **1** | **0** | Subnormals to `MAX` |
| `cbrt` | **1** | **0** | Signed subnormals to `±MAX` |
| `hypot` | **1** | **0** | Subnormals, `1e±200`, `MAX/2` |
| `sin` | **1** | **0** | Subnormals, `π/2`, `2^100`, `2^1000`, `MAX` |
| `cos` | **1** | **0** | Subnormals, `π/2`, `2^100`, `2^1000`, `MAX` |
| `tan` | **2** | **0** | Near poles, `2^500`, `2^1000`, `MAX` |
| `asin` | **2** | **0** | `[-1, 1]`, `±1.next_toward(0)`, subnormals |
| `acos` | **1** | **0** | `[-1, 1]`, `±1.next_toward(0)`, subnormals |
| `atan` | **1** | **0** | Subnormals to `±MAX` |
| `atan2` | **0** | **0** | All 4 quadrants, subnormals, `±MAX` |
| `sinh` | **1** | **0** | Subnormals to `±709` (`f64`) / `±88` (`f32`) |
| `cosh` | **1** | **0** | Subnormals to `±709` (`f64`) / `±88` (`f32`) |
| `tanh` | **0** | **0** | Subnormals to saturation |
| `asinh` | **1** | **0** | Subnormals to `±MAX` |
| `acosh` | **1** | **0** | `1.0`, `1.0.next_up()`, to `MAX` |
| `atanh` | **1** | **0** | `(-1, 1)`, including `±1.0.next_toward(0)` |
| `exp` | **1** | **0** | Subnormal tail `-744` to `+709.7` |
| `exp2` | **1** | **0** | `-1073` to `+1023.5` |
| `exp_m1` | **2** | **0** | Subnormals, `±1e-14`, `±0.35`, to `+709.7` |
| `ln` | **1** | **0** | Subnormals, `1 ± 1 ULP`, to `MAX` |
| `ln_1p` | **1** | **0** | `-1.next_up()`, subnormals, `1e-12`, to `MAX` |
| `log2` | **1** | **0** | Exact powers of 2, subnormals, `MAX` |
| `log10` | **2** | **0** | Subnormals, `1 ± 1 ULP`, to `MAX` |
| `powf` | **1** | **0** | Subnormals, `1.0001^1000`, `MAX^0.5` |

### 2.2 `broomstick-core::special` (`#![no_std]`, `#![forbid(unsafe_code)]`)

| Function | `f64` max ULP (137 vectors) | `f32` max ULP (136 vectors) | Domain highlights audited |
| :--- | :---: | :---: | :--- |
| `erf` | **0** | **0** | Subnormals to `±6` |
| `erfc` | **1** | **0** | `-5` through deep tail `x = 26` |
| `erfcx` | **1** | **0** | `-2` through `1e100` |
| `erfinv` | **1** | **0** | Subnormals, `±MIN_POSITIVE`, `±(1 - 1e-12)` |
| `erfcinv` | **0** | **0** | Deep tail `p = 1e-300` through `1.999` |
| `lgamma` | **0** | **0** | Negative reflections `-10.5`, near `1`/`2`, `1e10` |
| `tgamma` | **0** | **0** | Negative reflections `-10.5` to `170.5` |
| `ln_beta` | **1** | **0** | Asymmetric `(1e-5, 1e5)`, `(0.5, 100)`, `(100, 200)` |
| `normal_cdf` | **1** | **0** | Deep tail `x = -37` (`f64`) / `-13` (`f32`) to `+8` |
| `normal_inv_cdf` | **0** | **0** | Deep tail `p = 1e-300` through `1 - 1e-12` |
