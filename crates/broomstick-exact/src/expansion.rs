//! Shewchuk adaptive non-overlapping floating-point expansions on the stack.
//!
//! Every routine in this module is `#![no_std]`, `#![forbid(unsafe_code)]`, and
//! performs zero heap allocations. Components in slice-based expansions and in
//! [`Expansion`] are ordered from least significant (smallest magnitude) to
//! most significant (largest magnitude), following Shewchuk (1997).

use crate::ExactError;

// ============================================================================
// Error-Free Transformations (EFTs)
// ============================================================================

/// Exact error-free sum of two `f64` values (Knuth's `TwoSum`).
///
/// Returns `(sum, err)` such that `sum + err == a + b` exactly as real numbers
/// whenever neither intermediate overflows, with `|err| <= 0.5 * ulp(sum)`.
#[inline(always)]
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;

    (x, a_round + b_round)
}

/// Faster error-free sum requiring `|a| >= |b|` or `a == 0.0` (Dekker's `FastTwoSum`).
///
/// Returns `(sum, err)` with `sum + err == a + b` exactly.
#[inline(always)]
#[must_use]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;

    (x, b - b_virt)
}

/// Exact error-free difference of two `f64` values (`TwoDiff`).
///
/// Returns `(diff, err)` such that `diff + err == a - b` exactly as real numbers.
#[inline(always)]
#[must_use]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virt = a - x;
    let a_virt = x + b_virt;
    let b_round = b_virt - b;
    let a_round = a - a_virt;

    (x, a_round + b_round)
}

/// Faster error-free difference requiring `|a| >= |b|` or `a == 0.0` (`FastTwoDiff`).
///
/// Returns `(diff, err)` with `diff + err == a - b` exactly.
#[inline(always)]
#[must_use]
pub fn fast_two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virt = a - x;

    (x, b_virt - b)
}

/// Exact roundoff tail of an already-computed difference `x = a - b`.
#[inline(always)]
#[must_use]
pub(crate) fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let b_virt = a - x;
    let a_virt = x + b_virt;
    let b_round = b_virt - b;
    let a_round = a - a_virt;

    a_round + b_round
}

/// Exact error-free product of two `f64` values (`TwoProd`).
///
/// Uses hardware FMA (`f64::mul_add`) when `std` is enabled and prescaled
/// Dekker splitting in `#![no_std]` builds via `broomstick_core::compensated::two_prod`,
/// returning `(prod, err)` such that `prod + err == a * b` exactly whenever
/// neither overflows nor underflows below subnormal precision.
#[inline(always)]
#[must_use]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    broomstick_core::compensated::two_prod(a, b)
}

/// Exact 3-component difference `(a1, a0) - b`, returned in increasing order `(x0, x1, x2)`.
#[inline(always)]
pub(crate) fn two_one_diff(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (i, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, i);

    (x0, x1, x2)
}

/// Exact 4-component difference `(a1, a0) - (b1, b0)`, returned in increasing order `[x0, x1, x2, x3]`.
#[inline(always)]
pub(crate) fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let (x0, j, i) = two_one_diff(a1, a0, b0);
    let (x1, x2, x3) = two_one_diff(i, j, b1);

    [x0, x1, x2, x3]
}

// ============================================================================
// Slice-Based Shewchuk Expansion Operations
// ============================================================================

/// Add scalar `b` to non-overlapping expansion `e`, writing `e.len() + 1`
/// components into `h` and returning the output length.
///
/// # Panics
///
/// Panics if `h.len() < e.len() + 1`.
#[inline]
pub fn grow_expansion(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    assert!(
        h.len() > e.len(),
        "output slice too small for grow_expansion"
    );

    let mut q = b;

    for (i, &en) in e.iter().enumerate() {
        let (q_new, hh) = two_sum(q, en);
        q = q_new;
        h[i] = hh;
    }

    h[e.len()] = q;

    e.len() + 1
}

/// Add scalar `b` to non-overlapping expansion `e`, eliminating zero components
/// while always emitting at least one limb (`[0.0]` for an exact zero sum).
///
/// # Panics
///
/// Panics if `h.len() < e.len() + 1`.
#[inline]
pub fn grow_expansion_zeroelim(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    assert!(
        h.len() > e.len(),
        "output slice too small for grow_expansion_zeroelim"
    );

    let mut q = b;
    let mut h_idx = 0_usize;

    for &en in e {
        let (q_new, hh) = two_sum(q, en);
        q = q_new;

        if hh != 0.0 {
            h[h_idx] = hh;
            h_idx += 1;
        }
    }

    if q != 0.0 || h_idx == 0 {
        h[h_idx] = q;
        h_idx += 1;
    }

    h_idx
}

/// Sum two non-overlapping expansions `e` and `f` via repeated `grow_expansion`,
/// writing `e.len() + f.len()` components into `h`.
///
/// # Panics
///
/// Panics if `h.len() < e.len() + f.len()`.
#[inline]
pub fn expansion_sum(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    let total = e.len() + f.len();
    assert!(h.len() >= total, "output slice too small for expansion_sum");

    h[..e.len()].copy_from_slice(e);
    let mut cur = e.len();

    for &fn_val in f {
        let mut q = fn_val;

        for slot in &mut h[..cur] {
            let (q_new, hh) = two_sum(q, *slot);
            q = q_new;
            *slot = hh;
        }

        h[cur] = q;
        cur += 1;
    }

    cur
}

/// Sum two non-overlapping expansions `e` and `f`, eliminating zero components.
///
/// Always emits at least one component (`[0.0]` when the exact sum is zero).
///
/// # Panics
///
/// Panics if `h.len() < (e.len() + f.len()).max(1)`.
#[inline]
pub fn expansion_sum_zeroelim(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    let min_cap = (e.len() + f.len()).max(1);
    assert!(
        h.len() >= min_cap,
        "output slice too small for expansion_sum_zeroelim"
    );

    if e.is_empty() && f.is_empty() {
        h[0] = 0.0;
        return 1;
    }

    let mut cur = 0_usize;

    for &en in e {
        if en != 0.0 {
            h[cur] = en;
            cur += 1;
        }
    }

    for &fn_val in f {
        let mut q = fn_val;
        let mut w = 0_usize;

        for r in 0..cur {
            let (q_new, hh) = two_sum(q, h[r]);
            q = q_new;

            if hh != 0.0 {
                h[w] = hh;
                w += 1;
            }
        }

        if q != 0.0 || w == 0 {
            h[w] = q;
            w += 1;
        }

        cur = w;
    }

    if cur == 0 {
        h[0] = 0.0;
        cur = 1;
    }

    cur
}

/// Linear-time `O(|e| + |f|)` merge sum of two non-overlapping expansions `e` and `f`
/// (Shewchuk's `Fast-Expansion-Sum`).
///
/// Writes `e.len() + f.len()` components into `h` and returns that length.
///
/// # Panics
///
/// Panics if `h.len() < e.len() + f.len()`.
#[inline]
pub fn fast_expansion_sum(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    let total = e.len() + f.len();
    assert!(
        h.len() >= total,
        "output slice too small for fast_expansion_sum"
    );

    if e.is_empty() {
        h[..f.len()].copy_from_slice(f);
        return f.len();
    }

    if f.is_empty() {
        h[..e.len()].copy_from_slice(e);
        return e.len();
    }

    let mut e_idx = 0_usize;
    let mut f_idx = 0_usize;
    let mut h_idx = 0_usize;

    let mut q = if f[0].abs() < e[0].abs() {
        f_idx = 1;
        f[0]
    } else {
        e_idx = 1;
        e[0]
    };

    if e_idx < e.len() && f_idx < f.len() {
        let next = if f[f_idx].abs() < e[e_idx].abs() {
            let v = f[f_idx];
            f_idx += 1;
            v
        } else {
            let v = e[e_idx];
            e_idx += 1;
            v
        };

        let (q_new, hh) = fast_two_sum(next, q);
        q = q_new;
        h[h_idx] = hh;
        h_idx += 1;

        while e_idx < e.len() && f_idx < f.len() {
            let next_val = if f[f_idx].abs() < e[e_idx].abs() {
                let v = f[f_idx];
                f_idx += 1;
                v
            } else {
                let v = e[e_idx];
                e_idx += 1;
                v
            };

            let (q_new, hh) = two_sum(q, next_val);
            q = q_new;
            h[h_idx] = hh;
            h_idx += 1;
        }
    }

    while e_idx < e.len() {
        let (q_new, hh) = two_sum(q, e[e_idx]);
        e_idx += 1;
        q = q_new;
        h[h_idx] = hh;
        h_idx += 1;
    }

    while f_idx < f.len() {
        let (q_new, hh) = two_sum(q, f[f_idx]);
        f_idx += 1;
        q = q_new;
        h[h_idx] = hh;
        h_idx += 1;
    }

    h[h_idx] = q;

    h_idx + 1
}

/// Linear-time `O(|e| + |f|)` merge sum eliminating zero components
/// (Shewchuk's `Fast-Expansion-Sum-Zeroelim`).
///
/// Always emits at least one component (`[0.0]` when the exact sum is zero) so
/// `h[len - 1]` always holds the most significant component and exact sign.
///
/// # Panics
///
/// Panics if `h.len() < (e.len() + f.len()).max(1)`.
#[inline]
pub fn fast_expansion_sum_zeroelim(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    let min_cap = (e.len() + f.len()).max(1);
    assert!(
        h.len() >= min_cap,
        "output slice too small for fast_expansion_sum_zeroelim"
    );

    if e.is_empty() && f.is_empty() {
        h[0] = 0.0;
        return 1;
    }

    if e.is_empty() {
        let mut h_idx = 0_usize;

        for &v in f {
            if v != 0.0 {
                h[h_idx] = v;
                h_idx += 1;
            }
        }

        if h_idx == 0 {
            h[0] = 0.0;
            return 1;
        }

        return h_idx;
    }

    if f.is_empty() {
        let mut h_idx = 0_usize;

        for &v in e {
            if v != 0.0 {
                h[h_idx] = v;
                h_idx += 1;
            }
        }

        if h_idx == 0 {
            h[0] = 0.0;
            return 1;
        }

        return h_idx;
    }

    let mut e_idx = 0_usize;
    let mut f_idx = 0_usize;
    let mut h_idx = 0_usize;

    let mut q = if f[0].abs() < e[0].abs() {
        f_idx = 1;
        f[0]
    } else {
        e_idx = 1;
        e[0]
    };

    if e_idx < e.len() && f_idx < f.len() {
        let next = if f[f_idx].abs() < e[e_idx].abs() {
            let v = f[f_idx];
            f_idx += 1;
            v
        } else {
            let v = e[e_idx];
            e_idx += 1;
            v
        };

        let (q_new, hh) = fast_two_sum(next, q);
        q = q_new;

        if hh != 0.0 {
            h[h_idx] = hh;
            h_idx += 1;
        }

        while e_idx < e.len() && f_idx < f.len() {
            let next_val = if f[f_idx].abs() < e[e_idx].abs() {
                let v = f[f_idx];
                f_idx += 1;
                v
            } else {
                let v = e[e_idx];
                e_idx += 1;
                v
            };

            let (q_new, hh) = two_sum(q, next_val);
            q = q_new;

            if hh != 0.0 {
                h[h_idx] = hh;
                h_idx += 1;
            }
        }
    }

    while e_idx < e.len() {
        let (q_new, hh) = two_sum(q, e[e_idx]);
        e_idx += 1;
        q = q_new;

        if hh != 0.0 {
            h[h_idx] = hh;
            h_idx += 1;
        }
    }

    while f_idx < f.len() {
        let (q_new, hh) = two_sum(q, f[f_idx]);
        f_idx += 1;
        q = q_new;

        if hh != 0.0 {
            h[h_idx] = hh;
            h_idx += 1;
        }
    }

    if q != 0.0 || h_idx == 0 {
        h[h_idx] = q;
        h_idx += 1;
    }

    h_idx
}

/// Multiply a non-overlapping expansion `e` by scalar `b`, writing `2 * e.len()`
/// components into `h`.
///
/// # Panics
///
/// Panics if `h.len() < 2 * e.len()`.
#[inline]
pub fn scale_expansion(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    assert!(
        h.len() >= 2 * e.len(),
        "output slice too small for scale_expansion"
    );

    if e.is_empty() {
        return 0;
    }

    let (mut q, hh) = two_prod(e[0], b);
    h[0] = hh;
    let mut h_idx = 1_usize;

    for &en in &e[1..] {
        let (prod, prod_err) = two_prod(en, b);
        let (sum, hh1) = two_sum(q, prod_err);
        h[h_idx] = hh1;
        h_idx += 1;

        let (q_new, hh2) = two_sum(prod, sum);
        h[h_idx] = hh2;
        h_idx += 1;
        q = q_new;
    }

    h[h_idx] = q;

    h_idx + 1
}

/// Multiply a non-overlapping expansion `e` by scalar `b`, eliminating zero components.
///
/// Always emits at least one component (`[0.0]` when the exact product is zero).
///
/// # Panics
///
/// Panics if `h.len() < (2 * e.len()).max(1)`.
#[inline]
pub fn scale_expansion_zeroelim(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    let min_cap = (2 * e.len()).max(1);
    assert!(
        h.len() >= min_cap,
        "output slice too small for scale_expansion_zeroelim"
    );

    if e.is_empty() || b == 0.0 {
        h[0] = 0.0;
        return 1;
    }

    let (mut q, hh) = two_prod(e[0], b);
    let mut h_idx = 0_usize;

    if hh != 0.0 {
        h[h_idx] = hh;
        h_idx += 1;
    }

    for &en in &e[1..] {
        let (prod, prod_err) = two_prod(en, b);
        let (sum, hh1) = two_sum(q, prod_err);

        if hh1 != 0.0 {
            h[h_idx] = hh1;
            h_idx += 1;
        }

        let (q_new, hh2) = two_sum(prod, sum);

        if hh2 != 0.0 {
            h[h_idx] = hh2;
            h_idx += 1;
        }

        q = q_new;
    }

    if q != 0.0 || h_idx == 0 {
        h[h_idx] = q;
        h_idx += 1;
    }

    h_idx
}

/// Compress a non-overlapping expansion `e` in place into `e[..new_len]` using
/// Shewchuk's two-pass `Compress` algorithm (Theorem 23).
///
/// Preserves the exact real sum while eliminating zeros and reducing overlap.
/// Returns `0` only if `e` is empty; otherwise returns `new_len >= 1`.
#[inline]
pub fn compress_in_place(e: &mut [f64]) -> usize {
    if e.len() <= 1 {
        return e.len();
    }

    // Top-down pass: fold components toward the high end of `e`.
    let mut bottom = e.len() - 1;
    let mut q = e[bottom];

    for i in (0..e.len() - 1).rev() {
        let enow = e[i];
        let (q_new, q_lo) = two_sum(q, enow);

        if q_lo != 0.0 {
            e[bottom] = q_new;
            bottom -= 1;
            q = q_lo;
        } else {
            q = q_new;
        }
    }

    e[bottom] = q;

    // Bottom-up pass: pack non-zero limbs starting from index 0.
    let mut top = 0_usize;
    q = e[bottom];

    for i in (bottom + 1)..e.len() {
        let (q_new, q_lo) = two_sum(e[i], q);

        if q_lo != 0.0 {
            e[top] = q_lo;
            top += 1;
        }

        q = q_new;
    }

    e[top] = q;

    top + 1
}

/// Compress a non-overlapping expansion `e` into `h`, returning the compressed length.
///
/// Always writes at least one component (`[0.0]` if `e` is empty or sums to zero).
///
/// # Panics
///
/// Panics if `h.len() < e.len().max(1)`.
#[inline]
pub fn compress(e: &[f64], h: &mut [f64]) -> usize {
    assert!(
        h.len() >= e.len().max(1),
        "output slice too small for compress"
    );

    if e.is_empty() {
        h[0] = 0.0;
        return 1;
    }

    h[..e.len()].copy_from_slice(e);

    compress_in_place(&mut h[..e.len()])
}

/// Produce a single `f64` approximation to the expansion `e` by summing limbs
/// from least significant to most significant.
#[inline]
#[must_use]
pub fn estimate(e: &[f64]) -> f64 {
    let mut q = 0.0_f64;

    for &x in e {
        q += x;
    }

    q
}

/// Return the exact sign (`-1`, `0`, or `+1`) of a non-overlapping expansion `e`
/// without risk of overflow or underflow.
#[inline]
#[must_use]
pub fn expansion_sign(e: &[f64]) -> i8 {
    for &x in e.iter().rev() {
        if x > 0.0 {
            return 1;
        }

        if x < 0.0 {
            return -1;
        }
    }

    0
}

/// Negate every component of an expansion slice in place.
#[inline]
pub fn negate_expansion(e: &mut [f64]) {
    for slot in e.iter_mut() {
        *slot = -*slot;
    }
}

// ============================================================================
// Fixed-Capacity Stack Expansion Type
// ============================================================================

/// Fixed-capacity, zero-allocation Shewchuk floating-point expansion stored
/// entirely on the stack.
///
/// Active components `self.as_slice()` are maintained in non-overlapping,
/// increasing-magnitude order with zeros eliminated, so [`Self::sign`] inspects
/// the most significant limb in `O(1)` without overflow or underflow.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::Expansion;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::Expansion;")]
///
/// let mut acc = Expansion::<8>::from_f64(1e100);
/// acc.grow_in_place(1.0).unwrap();
/// acc.grow_in_place(-1e100).unwrap();
/// acc.grow_in_place(1e-100).unwrap();
///
/// assert_eq!(acc.sign(), 1);
/// assert_eq!(acc.estimate(), 1.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Expansion<const CAP: usize> {
    limbs: [f64; CAP],
    len: usize,
}

impl<const CAP: usize> Default for Expansion<CAP> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<const CAP: usize> Expansion<CAP> {
    /// Exact additive identity (`0`).
    pub const ZERO: Self = Self {
        limbs: [0.0; CAP],
        len: 0,
    };

    /// Create an empty (exact zero) stack expansion.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::ZERO
    }

    /// Create a stack expansion containing a single `f64` value.
    ///
    /// # Panics
    ///
    /// Panics if `CAP == 0` and `x != 0.0`.
    #[inline]
    #[must_use]
    pub fn from_f64(x: f64) -> Self {
        let mut out = Self::ZERO;

        if x != 0.0 {
            assert!(CAP >= 1, "Expansion<0> cannot store non-zero values");
            out.limbs[0] = x;
            out.len = 1;
        }

        out
    }

    /// Construct from an existing non-overlapping slice, compressing if needed.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the non-zero compressed
    /// representation requires more than `CAP` limbs.
    #[inline]
    pub fn from_slice(src: &[f64]) -> Result<Self, ExactError> {
        let mut out = Self::ZERO;

        for &x in src {
            out.grow_in_place(x)?;
        }

        Ok(out)
    }

    /// Fixed maximum limb capacity `CAP`.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Number of currently stored non-zero limbs (`0` represents exact zero).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no limbs are currently stored (always true for exact zero).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View the active non-overlapping limbs in increasing order of magnitude.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.limbs[..self.len]
    }

    /// Whether the expansion represents exact zero.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.sign() == 0
    }

    /// Exact sign (`-1`, `0`, or `+1`) without overflow or underflow.
    #[inline]
    #[must_use]
    pub fn sign(&self) -> i8 {
        expansion_sign(self.as_slice())
    }

    /// Single `f64` estimate obtained by summing limbs from smallest to largest.
    #[inline]
    #[must_use]
    pub fn estimate(&self) -> f64 {
        estimate(self.as_slice())
    }

    /// Negate this expansion in place.
    #[inline]
    pub fn negate(&mut self) {
        negate_expansion(&mut self.limbs[..self.len]);
    }

    /// Return a negated copy of this expansion.
    #[inline]
    #[must_use]
    pub fn negated(&self) -> Self {
        let mut copy = *self;
        copy.negate();
        copy
    }

    /// Compress limbs in place via Shewchuk's two-pass [`compress_in_place`].
    #[inline]
    pub fn compress(&mut self) {
        if self.len == 0 {
            return;
        }

        let new_len = compress_in_place(&mut self.limbs[..self.len]);

        if new_len == 1 && self.limbs[0] == 0.0 {
            self.len = 0;
        } else {
            self.len = new_len;
        }
    }

    /// Add scalar `b` to this expansion in place, compressing on demand if full.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the sum needs more than `CAP` limbs.
    #[inline]
    pub fn grow_in_place(&mut self, b: f64) -> Result<(), ExactError> {
        if b == 0.0 {
            return Ok(());
        }

        if self.len == CAP {
            self.compress();
        }

        let mut q = b;
        let mut w = 0_usize;

        for r in 0..self.len {
            let (q_new, hh) = two_sum(q, self.limbs[r]);
            q = q_new;

            if hh != 0.0 {
                self.limbs[w] = hh;
                w += 1;
            }
        }

        if q != 0.0 {
            if w >= CAP {
                return Err(ExactError::CapacityExceeded {
                    required: w + 1,
                    capacity: CAP,
                });
            }

            self.limbs[w] = q;
            w += 1;
        }

        self.len = w;

        Ok(())
    }

    /// Return a new expansion equal to `self + b`.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the result exceeds `CAP` limbs.
    #[inline]
    pub fn grow(&self, b: f64) -> Result<Self, ExactError> {
        let mut out = *self;
        out.grow_in_place(b)?;
        Ok(out)
    }

    /// Add another stack expansion `rhs`, returning a stack expansion of capacity `OUT`.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the sum cannot fit in `OUT` limbs.
    #[inline]
    pub fn add<const B: usize, const OUT: usize>(
        &self,
        rhs: &Expansion<B>,
    ) -> Result<Expansion<OUT>, ExactError> {
        if self.len + rhs.len <= OUT {
            let mut out = Expansion::<OUT>::ZERO;

            if self.len == 0 && rhs.len == 0 {
                return Ok(out);
            }

            let len = fast_expansion_sum_zeroelim(self.as_slice(), rhs.as_slice(), &mut out.limbs);

            out.len = if len == 1 && out.limbs[0] == 0.0 {
                0
            } else {
                len
            };

            return Ok(out);
        }

        // Incremental growth handles cancellations that keep the result within `OUT`.
        let mut out = Expansion::<OUT>::from_slice(self.as_slice())?;

        for &v in rhs.as_slice() {
            out.grow_in_place(v)?;
        }

        Ok(out)
    }

    /// Subtract another stack expansion `rhs`, returning a stack expansion of capacity `OUT`.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the difference cannot fit in `OUT` limbs.
    #[inline]
    pub fn sub<const B: usize, const OUT: usize>(
        &self,
        rhs: &Expansion<B>,
    ) -> Result<Expansion<OUT>, ExactError> {
        let neg_rhs = rhs.negated();
        self.add(&neg_rhs)
    }

    /// Scale this expansion by `b`, returning a stack expansion of capacity `OUT`.
    ///
    /// # Errors
    ///
    /// Returns [`ExactError::CapacityExceeded`] if the product cannot fit in `OUT` limbs.
    #[inline]
    pub fn scale<const OUT: usize>(&self, b: f64) -> Result<Expansion<OUT>, ExactError> {
        if self.len == 0 || b == 0.0 {
            return Ok(Expansion::<OUT>::ZERO);
        }

        if 2 * self.len <= OUT {
            let mut out = Expansion::<OUT>::ZERO;
            let len = scale_expansion_zeroelim(self.as_slice(), b, &mut out.limbs);

            out.len = if len == 1 && out.limbs[0] == 0.0 {
                0
            } else {
                len
            };

            return Ok(out);
        }

        let mut out = Expansion::<OUT>::ZERO;

        for &en in self.as_slice() {
            let (prod, err) = two_prod(en, b);
            out.grow_in_place(err)?;
            out.grow_in_place(prod)?;
        }

        Ok(out)
    }
}
