//! Hardware floating-point environment control for interval kernels and adapters.
//!
//! [`Batch`] is a private arithmetic scope holding directed upward rounding for
//! library-controlled kernels; no user callbacks run with directed rounding.
//! [`with_nearest`] temporarily restores Rust's default round-to-nearest-even
//! environment with gradual underflow for string-based converters invoked from
//! an enclosing non-default FP environment.

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[path = "aarch64.rs"]
mod arch;

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[path = "x86_64/mod.rs"]
mod arch;

#[cfg(test)]
mod tests;

use broomstick_views::{MatrixView, MatrixViewMut};

use super::{EnclosureScalar, Interval, kernel as k};
use k::Endpoint;

/// Run `f(lower, upper)` under Rust's default floating-point control state
/// (round-to-nearest-even with gradual underflow and masked exceptions),
/// restoring the caller's control register on normal return and panic unwind.
///
/// The string slices are threaded through the entry barrier and the return
/// value through the exit barrier so the compiler cannot hoist dependent
/// parsing before the environment switch or sink it after restoration.
pub fn with_nearest<T>(lower: &str, upper: &str, f: impl FnOnce(&str, &str) -> T) -> T {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        struct Restore {
            saved: u64,
            active: bool,
        }

        impl Drop for Restore {
            fn drop(&mut self) {
                if self.active {
                    arch::set_control(self.saved);
                }
            }
        }

        let saved: u64;
        let mut lp = lower.as_ptr();
        let mut ll = lower.len();
        let mut up = upper.as_ptr();
        let mut ul = upper.len();

        // SAFETY: the assembly preserves all four pointer/length inputs while
        // masking traps and setting RNE with gradual underflow. Opaque outputs
        // establish compiler dependencies for dependent string parsing.
        unsafe {
            core::arch::asm!(
                "mrs {saved}, fpcr",
                "msr fpcr, xzr",
                "/* {lp} {ll} {up} {ul} */",
                saved = out(reg) saved,
                lp = inout(reg) lp,
                ll = inout(reg) ll,
                up = inout(reg) up,
                ul = inout(reg) ul,
                options(nostack, preserves_flags)
            );
        }

        let mut restore = Restore {
            saved,
            active: true,
        };

        // SAFETY: entry assembly left both valid UTF-8 slices unchanged.
        let (lower, upper) = unsafe {
            (
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(lp, ll)),
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(up, ul)),
            )
        };

        let result = f(lower, upper);

        // SAFETY: `result` is initialized before this opaque memory access.
        // The scope restores exactly the control word captured at entry.
        unsafe {
            core::arch::asm!(
                "msr fpcr, {saved}",
                "/* {result} */",
                saved = in(reg) saved,
                result = in(reg) &result,
                options(nostack, preserves_flags)
            );
        }

        restore.active = false;
        result
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        // Default x86_64 MXCSR: all SIMD FP exceptions masked (bits 7..=12 = 0x1F80),
        // round-to-nearest-even (bits 13..=14 = 0), gradual underflow (FTZ=0, DAZ=0).
        const DEFAULT_MXCSR: u32 = 0x1F80;

        struct Restore {
            saved: u32,
            active: bool,
        }

        impl Drop for Restore {
            fn drop(&mut self) {
                if self.active {
                    let saved = self.saved;

                    // SAFETY: restores the thread's original MXCSR saved on entry.
                    unsafe {
                        core::arch::asm!(
                            "ldmxcsr [{ptr}]",
                            ptr = in(reg) &saved,
                            options(nostack, preserves_flags)
                        );
                    }
                }
            }
        }

        let mut saved: u32 = 0;
        let default_word: u32 = DEFAULT_MXCSR;
        let mut lp = lower.as_ptr();
        let mut ll = lower.len();
        let mut up = upper.as_ptr();
        let mut ul = upper.len();

        // SAFETY: saves current MXCSR into `saved` and loads default RNE + gradual
        // underflow state while preserving all four slice pointer/length registers
        // as opaque compiler barriers so parsing cannot be hoisted before ldmxcsr.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{saved}]",
                "ldmxcsr [{default_word}]",
                "/* {lp} {ll} {up} {ul} */",
                saved = in(reg) &mut saved,
                default_word = in(reg) &default_word,
                lp = inout(reg) lp,
                ll = inout(reg) ll,
                up = inout(reg) up,
                ul = inout(reg) ul,
                options(nostack, preserves_flags)
            );
        }

        let mut restore = Restore {
            saved,
            active: true,
        };

        // SAFETY: entry assembly left both valid UTF-8 slices unchanged.
        let (lower, upper) = unsafe {
            (
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(lp, ll)),
                core::str::from_utf8_unchecked(core::slice::from_raw_parts(up, ul)),
            )
        };

        let result = f(lower, upper);

        // SAFETY: `result` is initialized before this opaque memory dependency,
        // preventing parsing from sinking past the MXCSR restoration.
        unsafe {
            core::arch::asm!(
                "ldmxcsr [{saved}]",
                "/* {result} */",
                saved = in(reg) &saved,
                result = in(reg) &result,
                options(nostack, preserves_flags)
            );
        }

        restore.active = false;
        result
    }

    #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
    f(lower, upper)
}

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Add,
    Sub,
    Mul,
    Div,
}

pub(crate) const OP_ADD: u8 = 0;
pub(crate) const OP_SUB: u8 = 1;
pub(crate) const OP_MUL: u8 = 2;
pub(crate) const OP_DIV: u8 = 3;

impl Operation {
    #[inline(always)]
    pub(crate) const fn from_code(code: u8) -> Self {
        match code {
            OP_ADD => Self::Add,
            OP_SUB => Self::Sub,
            OP_MUL => Self::Mul,
            _ => Self::Div,
        }
    }
}

/// Possession of this private token guarantees upward rounding with gradual
/// underflow. Its lifetime contains a complete library-controlled kernel.
pub(crate) struct Batch {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    saved: u64,
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    saved: u32,
    // The rounding state belongs to this thread; neither the token nor a
    // reference to it may cross a thread boundary. This marker allocates nothing.
    thread: core::marker::PhantomData<*mut ()>,
}

impl Batch {
    #[inline]
    pub(crate) fn new() -> Self {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        {
            let saved = arch::control();
            arch::set_control(arch::UPWARD);

            Self {
                saved,
                thread: core::marker::PhantomData,
            }
        }

        #[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri))))]
        Self {
            thread: core::marker::PhantomData,
        }
    }

    /// Execute a library-controlled kernel inside a scoped directed-rounding `Batch`.
    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn run<R>(f: impl FnOnce(&Self) -> R) -> R {
        let batch = Self::new();
        f(&batch)
    }

    #[inline]
    pub(crate) fn calculate<F: EnclosureScalar>(
        &self,
        a: (Endpoint<F>, Endpoint<F>),
        b: (Endpoint<F>, Endpoint<F>),
        op: Operation,
    ) -> (Endpoint<F>, Endpoint<F>) {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        if [a.0, a.1, b.0, b.1].into_iter().all(k::is_finite) {
            let bits = self.direct::<F>(
                [a.0.to_bits(), a.1.to_bits()],
                [b.0.to_bits(), b.1.to_bits()],
                op,
            );

            return (
                Endpoint::from_bits(bits[0] ^ F::SIGN_BITS),
                Endpoint::from_bits(bits[1]),
            );
        }

        // Rays, overflowed intermediates, and unsupported architectures use the
        // same integer semantics as scalar operators. This performs no FP math.
        match op {
            Operation::Add => (k::add(a.0, b.0, false), k::add(a.1, b.1, true)),
            Operation::Sub => (
                k::add(a.0, k::negate(b.1), false),
                k::add(a.1, k::negate(b.0), true),
            ),
            Operation::Mul => super::corners(a, b, k::multiply),
            Operation::Div => super::corners(a, b, k::divide),
        }
    }

    #[inline(always)]
    pub(crate) fn elementwise_slice<const OP: u8, F: EnclosureScalar>(
        &self,
        left: &[Interval<F>],
        right: &[Interval<F>],
        output: &mut [Interval<F>],
    ) {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            if F::FRACTION == 23 {
                if output.len() >= 4 {
                    // SAFETY: `Batch` holds FPCR upward rounding with gradual underflow;
                    // NEON is mandatory on all AArch64 targets.
                    unsafe {
                        arch::elementwise_f32_neon::<OP, F>(self, left, right, output);
                    }
                    return;
                }
            } else if output.len() >= 2 {
                // SAFETY: `Batch` holds FPCR upward rounding with gradual underflow;
                // NEON is mandatory on all AArch64 targets.
                unsafe {
                    arch::elementwise_f64_neon::<OP, F>(self, left, right, output);
                }
                return;
            }
        }

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            if F::FRACTION == 23 {
                if arch::has_avx512f() && output.len() >= 16 {
                    // SAFETY: `Batch` holds MXCSR upward rounding; `has_avx512f()` verified AVX-512F.
                    unsafe {
                        arch::elementwise_f32_avx512::<OP, F>(self, left, right, output);
                    }
                    return;
                }

                if arch::has_avx2() && output.len() >= 8 {
                    // SAFETY: `Batch` holds MXCSR upward rounding; `has_avx2()` verified AVX2.
                    unsafe {
                        arch::elementwise_f32_avx2::<OP, F>(self, left, right, output);
                    }
                    return;
                }
            } else {
                if arch::has_avx512f() && output.len() >= 8 {
                    // SAFETY: `Batch` holds MXCSR upward rounding; `has_avx512f()` verified AVX-512F.
                    unsafe {
                        arch::elementwise_f64_avx512::<OP, F>(self, left, right, output);
                    }
                    return;
                }

                if arch::has_avx2() && output.len() >= 4 {
                    // SAFETY: `Batch` holds MXCSR upward rounding; `has_avx2()` verified AVX2.
                    unsafe {
                        arch::elementwise_f64_avx2::<OP, F>(self, left, right, output);
                    }
                    return;
                }
            }
        }

        let op = Operation::from_code(OP);

        for ((&a, &b), out) in left.iter().zip(right).zip(output) {
            *out = Interval::raw(
                a.bounds
                    .zip(b.bounds)
                    .map(|(a, b)| self.calculate(a, b, op)),
            );
        }
    }

    /// Compute `sum + (a * b)` in input order inside this active `Batch` scope,
    /// keeping the intermediate product in hardware SIMD registers on `aarch64`
    /// and `x86_64`.
    #[inline(always)]
    pub(crate) fn mul_add<F: EnclosureScalar>(
        &self,
        sum: Interval<F>,
        a: Interval<F>,
        b: Interval<F>,
    ) -> Interval<F> {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        if let (Some(s), Some(a), Some(b)) = (sum.bounds, a.bounds, b.bounds)
            && [s.0, s.1, a.0, a.1, b.0, b.1].into_iter().all(k::is_finite)
        {
            // SAFETY: a private `Batch` token holds upward rounding with gradual
            // underflow; all 6 endpoints are finite binary32/binary64 encodings.
            // Under upward rounding, finite `a * b` can only produce finite or `+inf`
            // (never `-inf` or `NaN`), so `finite + (a * b)` never forms `inf - inf`.
            let bits = unsafe {
                if F::FRACTION == 23 {
                    arch::mul_add_single(
                        [s.0.to_bits() as u32, s.1.to_bits() as u32],
                        [a.0.to_bits() as u32, a.1.to_bits() as u32],
                        [b.0.to_bits() as u32, b.1.to_bits() as u32],
                    )
                    .map(u64::from)
                } else {
                    arch::mul_add_double(
                        [s.0.to_bits(), s.1.to_bits()],
                        [a.0.to_bits(), a.1.to_bits()],
                        [b.0.to_bits(), b.1.to_bits()],
                    )
                }
            };

            return Interval::raw(Some((
                Endpoint::from_bits(bits[0] ^ F::SIGN_BITS),
                Endpoint::from_bits(bits[1]),
            )));
        }

        let product = Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Mul)),
        );

        Interval::raw(
            sum.bounds
                .zip(product.bounds)
                .map(|(s, p)| self.calculate(s, p, Operation::Add)),
        )
    }

    /// Compute the enclosing dot product of contiguous slices in exact input order.
    #[inline(always)]
    pub(crate) fn dot_slice<F: EnclosureScalar>(
        &self,
        left: &[Interval<F>],
        right: &[Interval<F>],
    ) -> Interval<F> {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            if F::FRACTION == 23 {
                if left.len() >= 4 {
                    // SAFETY: `Batch` holds FPCR upward rounding with gradual underflow;
                    // `left.len() == right.len()` was validated by caller.
                    return unsafe { arch::dot_f32_neon(self, left, right) };
                }
            } else if left.len() >= 2 {
                // SAFETY: `Batch` holds FPCR upward rounding with gradual underflow;
                // `left.len() == right.len()` was validated by caller.
                return unsafe { arch::dot_f64_neon(self, left, right) };
            }
        }

        left.iter()
            .zip(right)
            .fold(Interval::ZERO, |sum, (&a, &b)| self.mul_add(sum, a, b))
    }

    /// Compute the enclosing matrix product `output = left * right` in exact `k = 0..K` order.
    #[inline(always)]
    pub(crate) fn gemm_kernel<F: EnclosureScalar>(
        &self,
        left: MatrixView<'_, Interval<F>>,
        right: MatrixView<'_, Interval<F>>,
        mut output: MatrixViewMut<'_, Interval<F>>,
    ) {
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            if right.ncols() >= 4 && left.ncols() >= 2 {
                // SAFETY: `Batch` holds FPCR upward rounding with gradual underflow;
                // dimensions were validated by caller.
                unsafe {
                    if F::FRACTION == 23 {
                        arch::gemm_f32_neon(self, left, right, output);
                    } else {
                        arch::gemm_f64_neon(self, left, right, output);
                    }
                }
                return;
            }
        }

        for r in 0..left.nrows() {
            for c in 0..right.ncols() {
                let mut sum = Interval::ZERO;

                for k in 0..left.ncols() {
                    sum = self.mul_add(sum, left[(r, k)], right[(k, c)]);
                }

                output[(r, c)] = sum;
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn add<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Add)),
        )
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn sub<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Sub)),
        )
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn mul<F: EnclosureScalar>(&self, a: Interval<F>, b: Interval<F>) -> Interval<F> {
        Interval::raw(
            a.bounds
                .zip(b.bounds)
                .map(|(a, b)| self.calculate(a, b, Operation::Mul)),
        )
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    #[inline(always)]
    fn direct<F: EnclosureScalar>(&self, a: [u64; 2], b: [u64; 2], op: Operation) -> [u64; 2] {
        // SAFETY: a private Batch token holds the mode throughout this call.
        // Encodings are binary32 or binary64, sealed by EnclosureScalar.
        unsafe {
            if F::FRACTION == 23 {
                arch::single(a.map(|v| v as u32), b.map(|v| v as u32), op).map(u64::from)
            } else {
                arch::double(a, b, op)
            }
        }
    }
}

impl Drop for Batch {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        arch::set_control(self.saved);
    }
}
