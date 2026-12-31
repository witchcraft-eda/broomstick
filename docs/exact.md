Zero-allocation `#![no_std]` exact Shewchuk adaptive geometric predicates,
stack floating-point expansions, fixed-width 256-bit integers, and ~212-bit
quad-double arithmetic.

Enable `exact`. Combines:
- **Shewchuk expansions** (`exact::expansion`): error-free transforms (`two_sum`,
  `fast_two_sum`, `two_diff`, `fast_two_diff`, `two_prod`), slice expansion
  algorithms, and fixed-capacity stack [`exact::Expansion`].
- **Exact geometric predicates** (`exact::predicates`): adaptive fast-filter to
  exact [`exact::orient2d_exact`], [`exact::incircle2d_exact`],
  [`exact::orient3d_exact`], [`exact::insphere3d_exact`], and cancellation-safe
  [`exact::triangle_solid_angle`].
- **256-bit exact integers** (`exact::int256`): [`exact::U256`],
  [`exact::I256`], overflow-free [`exact::det2x2_sign_i64`],
  [`exact::det3x3_sign_i64`], [`exact::orient2d_i64`],
  [`exact::incircle2d_i64`], and [`exact::cmp_rational_i128`].
- **Quad-double arithmetic** (`exact::quad_double`): [`exact::QuadDouble`]
  (~212-bit, ~64 decimal digits) implementing `Field`, `Conjugate`, `Magnitude`,
  `Arithmetic`, and `Elementary` with elementary functions accurate to
  `<= 1e-60`.

```rust
use broomstick::exact::{I256, QuadDouble, orient2d_exact, triangle_solid_angle};

let eps = 2.0_f64.powi(-53);
assert!(orient2d_exact([0.0, 0.0], [1.0, 1.0], [0.5, 0.5 + eps]) > 0.0);

let omega = triangle_solid_angle(
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
);
assert!((omega - core::f64::consts::FRAC_PI_2).abs() < 1e-15);

let big = I256::mul_wide_i128(i128::MAX, i128::MAX);
assert!(big > I256::ZERO);

let pi_from_atan = QuadDouble::from(1.0).atan() * QuadDouble::from(4.0);
assert!((pi_from_atan - QuadDouble::PI).abs().to_f64() < 1e-60);
```
