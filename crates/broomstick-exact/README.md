# broomstick-exact

Zero-allocation, `#![no_std]`, `#![forbid(unsafe_code)]` exact geometric
predicates, arbitrary-sign Shewchuk adaptive expansions, fixed-width 256-bit
integers, and ~212-bit quad-double arithmetic.

- **Shewchuk expansions** (`expansion`): error-free transformations (`two_sum`,
  `fast_two_sum`, `two_diff`, `fast_two_diff`, `two_prod`), slice-based
  expansion ops (`grow_expansion`, `expansion_sum`, `fast_expansion_sum`,
  `scale_expansion`, `compress`, `estimate`), and fixed-capacity stack
  `Expansion<CAP>`.
- **Adaptive exact geometric predicates** (`predicates`): `orient2d_exact`,
  `incircle2d_exact`, `orient3d_exact`, `insphere3d_exact`, and
  cancellation-safe `triangle_solid_angle` (Van Oosterom–Strackee).
- **256-bit exact integers** (`int256`): `U256`, `I256`, overflow-free
  `det2x2_sign_i64`, `det3x3_sign_i64`, `orient2d_i64`, `incircle2d_i64`, and
  exact rational comparison `cmp_rational_i128`.
- **Quad-double arithmetic** (`quad_double`): `QuadDouble` (~212-bit, ~64
  decimal digits) implementing `Field`, `Conjugate`, `Magnitude`, `Arithmetic`,
  and `Elementary` with elementary functions accurate to `<= 1e-60`.

```rust
use broomstick_exact::{I256, QuadDouble, orient2d_exact, triangle_solid_angle};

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
