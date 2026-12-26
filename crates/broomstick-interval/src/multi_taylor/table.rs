//! Compile-time precomputed monomial basis and multiplication tables for
//! [`super::MultiTaylorModel`].
//!
//! Covers all common `(D, ORD)` pairs (including every `1 <= D <= 8, 0 <= ORD <= 6`)
//! via lazy monomorphized `const` tables in `.rodata` — requiring zero runtime
//! initialization, zero heap allocations, `#![no_std]`, and `#![forbid(unsafe_code)]`.
//! Unusually large `(D, ORD)` pairs fall back cleanly to an owned `alloc` table.
#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::{EnclosureScalar, Interval, kernel as k};

const MAX_FAST_D: usize = 16;
const MAX_FAST_ORD: usize = 16;

/// Exact binomial coefficient $\binom{n}{k}$ for small multivariate dimensions
/// and orders.
#[inline]
pub(crate) const fn binom_usize(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }

    let k = if k > n - k { n - k } else { k };
    let mut num = 1_usize;
    let mut i = 0_usize;

    while i < k {
        num = num * (n - i) / (i + 1);
        i += 1;
    }

    num
}

/// Overflow-safe binomial coefficient used during compile-time tier selection.
#[inline]
const fn checked_binom_usize(n: usize, k: usize) -> Option<usize> {
    if k > n {
        return Some(0);
    }

    let k = if k > n - k { n - k } else { k };
    let mut num = 1_usize;
    let mut i = 0_usize;

    while i < k {
        let Some(prod) = num.checked_mul(n - i) else {
            return None;
        };

        num = prod / (i + 1);
        i += 1;
    }

    Some(num)
}

/// Total number of $D$-variate monomials of total degree at most `ord`:
/// $\binom{D + \mathrm{ord}}{\mathrm{ord}}$.
#[inline]
#[must_use]
pub const fn monomial_count(dim: usize, ord: usize) -> usize {
    binom_usize(dim + ord, ord)
}

/// Closed-form $O(D)$ combinatorial bijection mapping a multi-index
/// $\alpha = (\alpha_0, \dots, \alpha_{D-1})$ with total degree $k = \sum \alpha_j \le \mathrm{ORD}$
/// to its unique graded-lexicographic slot in `0..monomial_count(D, ORD)`.
#[inline]
pub(crate) const fn monomial_index_slice(dim: usize, alpha: &[u8]) -> usize {
    let mut deg = 0_usize;
    let mut j = 0_usize;

    while j < dim {
        deg += alpha[j] as usize;
        j += 1;
    }

    if deg == 0 {
        return 0;
    }

    // Offset for all monomials of strictly smaller total degree: C(D + deg - 1, D).
    let mut idx = binom_usize(dim + deg - 1, dim);

    // Within fixed total degree `deg`, count lexicographically smaller tuples via hockey-stick identity.
    let mut rem = deg;
    let mut j = 0_usize;

    while j + 1 < dim {
        let aj = alpha[j] as usize;

        if aj > 0 {
            let s = dim - 2 - j;
            idx += binom_usize(rem + s + 1, s + 1) - binom_usize(rem - aj + s + 1, s + 1);
            rem -= aj;
        }

        j += 1;
    }

    idx
}

/// Closed-form $O(D)$ graded-lexicographic index for a fixed-size multi-index.
#[inline]
pub(crate) const fn monomial_index<const D: usize>(alpha: &[u8; D]) -> usize {
    monomial_index_slice(D, alpha)
}

/// Borrowed view of precomputed monomial metadata and packed `(i, j) -> k`
/// multiplication schedule for a fixed `(D, ORD)`.
#[derive(Clone, Copy)]
pub(crate) struct MonomialTableView<'a> {
    pub(crate) count: usize,
    pub(crate) deg_offsets: &'a [usize],
    pub(crate) parity: &'a [u64],
    pub(crate) exponents_flat: &'a [u8],
    pub(crate) axis_linear: &'a [usize],
    pub(crate) axis_quad: &'a [usize],
    pub(crate) mul_row_starts: &'a [usize],
    pub(crate) mul_targets: &'a [u16],
}

/// Static compile-time packed table with fixed tier capacities.
struct PackedTable<const T_CAP: usize, const EXP_CAP: usize, const M_CAP: usize> {
    count: usize,
    dim: usize,
    ord: usize,
    mul_len: usize,
    deg_offsets: [usize; MAX_FAST_ORD + 2],
    parity: [u64; T_CAP],
    exponents_flat: [u8; EXP_CAP],
    axis_linear: [usize; MAX_FAST_D],
    axis_quad: [usize; MAX_FAST_D],
    mul_row_starts: [usize; T_CAP],
    mul_targets: [u16; M_CAP],
}

impl<const T_CAP: usize, const EXP_CAP: usize, const M_CAP: usize>
    PackedTable<T_CAP, EXP_CAP, M_CAP>
{
    const fn empty() -> Self {
        Self {
            count: 0,
            dim: 0,
            ord: 0,
            mul_len: 0,
            deg_offsets: [0; MAX_FAST_ORD + 2],
            parity: [0; T_CAP],
            exponents_flat: [0; EXP_CAP],
            axis_linear: [0; MAX_FAST_D],
            axis_quad: [0; MAX_FAST_D],
            mul_row_starts: [0; T_CAP],
            mul_targets: [0; M_CAP],
        }
    }

    const fn as_view(&'static self) -> MonomialTableView<'static> {
        MonomialTableView {
            count: self.count,
            deg_offsets: self.deg_offsets.split_at(self.ord + 2).0,
            parity: self.parity.split_at(self.count).0,
            exponents_flat: self.exponents_flat.split_at(self.count * self.dim).0,
            axis_linear: self.axis_linear.split_at(self.dim).0,
            axis_quad: self.axis_quad.split_at(self.dim).0,
            mul_row_starts: self.mul_row_starts.split_at(self.count).0,
            mul_targets: self.mul_targets.split_at(self.mul_len).0,
        }
    }
}

const fn fill_degree_lex(
    dim: usize,
    axis: usize,
    rem: usize,
    cur: &mut [u8; MAX_FAST_D],
    exponents_flat: &mut [u8],
    parity: &mut [u64],
    cursor: &mut usize,
) {
    if axis + 1 == dim {
        cur[axis] = rem as u8;

        let idx = *cursor;
        let base = idx * dim;
        let mut p_mask = 0_u64;
        let mut d = 0_usize;

        while d < dim {
            let e = cur[d];
            exponents_flat[base + d] = e;

            if (e & 1) != 0 {
                p_mask |= 1_u64 << d;
            }

            d += 1;
        }

        parity[idx] = p_mask;
        *cursor = idx + 1;
        return;
    }

    let mut v = 0_usize;

    while v <= rem {
        cur[axis] = v as u8;
        fill_degree_lex(dim, axis + 1, rem - v, cur, exponents_flat, parity, cursor);
        v += 1;
    }
}

const fn build_packed_table<
    const D: usize,
    const ORD: usize,
    const T_CAP: usize,
    const EXP_CAP: usize,
    const M_CAP: usize,
>() -> PackedTable<T_CAP, EXP_CAP, M_CAP> {
    let mut table = PackedTable::empty();

    if D == 0 || D > MAX_FAST_D || ORD > MAX_FAST_ORD {
        return table;
    }

    let Some(count) = checked_binom_usize(D + ORD, ORD) else {
        return table;
    };
    let Some(mul_len) = checked_binom_usize(2 * D + ORD, ORD) else {
        return table;
    };

    if count > T_CAP || count * D > EXP_CAP || mul_len > M_CAP {
        return table;
    }

    table.count = count;
    table.dim = D;
    table.ord = ORD;
    table.mul_len = mul_len;

    let mut cur = [0_u8; MAX_FAST_D];
    let mut cursor = 0_usize;
    let mut deg = 0_usize;

    while deg <= ORD {
        table.deg_offsets[deg] = cursor;
        fill_degree_lex(
            D,
            0,
            deg,
            &mut cur,
            &mut table.exponents_flat,
            &mut table.parity,
            &mut cursor,
        );
        deg += 1;
    }

    table.deg_offsets[ORD + 1] = cursor;

    if ORD >= 1 {
        let mut axis = 0_usize;

        while axis < D {
            let mut e1 = [0_u8; MAX_FAST_D];
            e1[axis] = 1;
            table.axis_linear[axis] = monomial_index_slice(D, &e1);
            axis += 1;
        }
    }

    if ORD >= 2 {
        let mut axis = 0_usize;

        while axis < D {
            let mut e2 = [0_u8; MAX_FAST_D];
            e2[axis] = 2;
            table.axis_quad[axis] = monomial_index_slice(D, &e2);
            axis += 1;
        }
    }

    let mut mul_cursor = 0_usize;
    let mut d_i = 0_usize;

    while d_i <= ORD {
        let i_start = table.deg_offsets[d_i];
        let i_end = table.deg_offsets[d_i + 1];
        let j_end = table.deg_offsets[ORD - d_i + 1];
        let mut i = i_start;

        while i < i_end {
            table.mul_row_starts[i] = mul_cursor;
            let base_i = i * D;
            let mut j = 0_usize;

            while j < j_end {
                let base_j = j * D;
                let mut sum = [0_u8; MAX_FAST_D];
                let mut d = 0_usize;

                while d < D {
                    sum[d] = table.exponents_flat[base_i + d] + table.exponents_flat[base_j + d];
                    d += 1;
                }

                table.mul_targets[mul_cursor] = monomial_index_slice(D, &sum) as u16;
                mul_cursor += 1;
                j += 1;
            }

            i += 1;
        }

        d_i += 1;
    }

    table
}

/// Compile-time tiered table selector. Only the matching tier constant is
/// evaluated and emitted into `.rodata` for any instantiated `(D, ORD)`.
struct TableCache<const D: usize, const ORD: usize>;

impl<const D: usize, const ORD: usize> TableCache<D, ORD> {
    const TIER1: PackedTable<36, 216, 256> = build_packed_table::<D, ORD, 36, 216, 256>();
    const TIER2: PackedTable<128, 1024, 1536> = build_packed_table::<D, ORD, 128, 1024, 1536>();
    const TIER3: PackedTable<512, 4096, 8192> = build_packed_table::<D, ORD, 512, 4096, 8192>();
    const TIER4: PackedTable<3072, 24_576, 75_000> =
        build_packed_table::<D, ORD, 3072, 24_576, 75_000>();

    const TABLE: Option<MonomialTableView<'static>> = {
        if D == 0 || D > MAX_FAST_D || ORD > MAX_FAST_ORD {
            None
        } else if let (Some(count), Some(mul_len)) = (
            checked_binom_usize(D + ORD, ORD),
            checked_binom_usize(2 * D + ORD, ORD),
        ) {
            if count <= 36 && count * D <= 216 && mul_len <= 256 {
                Some(Self::TIER1.as_view())
            } else if count <= 128 && count * D <= 1024 && mul_len <= 1536 {
                Some(Self::TIER2.as_view())
            } else if count <= 512 && count * D <= 4096 && mul_len <= 8192 {
                Some(Self::TIER3.as_view())
            } else if count <= 3072 && count * D <= 24_576 && mul_len <= 75_000 {
                Some(Self::TIER4.as_view())
            } else {
                None
            }
        } else {
            None
        }
    };
}

/// Owned heap-backed fallback for unusually huge `(D, ORD)` pairs that exceed
/// the compile-time static table tiers.
pub(crate) struct OwnedMonomialTable {
    pub(crate) count: usize,
    pub(crate) deg_offsets: Vec<usize>,
    pub(crate) parity: Vec<u64>,
    pub(crate) is_even: Vec<bool>,
    pub(crate) exponents_flat: Vec<u8>,
    pub(crate) axis_linear: Vec<usize>,
    pub(crate) axis_quad: Vec<usize>,
    pub(crate) mul_row_starts: Vec<usize>,
    pub(crate) mul_targets: Vec<usize>,
}

impl OwnedMonomialTable {
    fn build<const D: usize, const ORD: usize>() -> Self {
        let count = monomial_count(D, ORD);
        let mut deg_offsets = Vec::with_capacity(ORD + 2);
        let mut parity = Vec::with_capacity(count);
        let mut is_even = Vec::with_capacity(count);
        let mut exponents_flat = Vec::with_capacity(count * D);
        let mut cur = [0_u8; D];

        for deg in 0..=ORD {
            deg_offsets.push(parity.len());
            fill_degree_lex_vec(
                0,
                deg,
                &mut cur,
                &mut exponents_flat,
                &mut parity,
                &mut is_even,
            );
        }

        deg_offsets.push(parity.len());

        let mut axis_linear = vec![0_usize; D];
        let mut axis_quad = vec![0_usize; D];

        if ORD >= 1 {
            for (axis, slot) in axis_linear.iter_mut().enumerate() {
                let mut e1 = [0_u8; D];
                e1[axis] = 1;
                *slot = monomial_index(&e1);
            }
        }

        if ORD >= 2 {
            for (axis, slot) in axis_quad.iter_mut().enumerate() {
                let mut e2 = [0_u8; D];
                e2[axis] = 2;
                *slot = monomial_index(&e2);
            }
        }

        let mut mul_row_starts = vec![0_usize; count + 1];
        let mut mul_targets = Vec::new();
        let mut sum = [0_u8; D];

        for d_i in 0..=ORD {
            let i_start = deg_offsets[d_i];
            let i_end = deg_offsets[d_i + 1];
            let j_end = deg_offsets[ORD - d_i + 1];

            for (i, row_start_slot) in mul_row_starts
                .iter_mut()
                .enumerate()
                .take(i_end)
                .skip(i_start)
            {
                *row_start_slot = mul_targets.len();
                let base_i = i * D;

                for j in 0..j_end {
                    let base_j = j * D;

                    for axis in 0..D {
                        sum[axis] = exponents_flat[base_i + axis] + exponents_flat[base_j + axis];
                    }

                    mul_targets.push(monomial_index(&sum));
                }
            }
        }

        mul_row_starts[count] = mul_targets.len();

        Self {
            count,
            deg_offsets,
            parity,
            is_even,
            exponents_flat,
            axis_linear,
            axis_quad,
            mul_row_starts,
            mul_targets,
        }
    }
}

fn fill_degree_lex_vec<const D: usize>(
    axis: usize,
    rem: usize,
    cur: &mut [u8; D],
    exponents_flat: &mut Vec<u8>,
    parity: &mut Vec<u64>,
    is_even: &mut Vec<bool>,
) {
    if axis + 1 == D {
        cur[axis] = rem as u8;
        let mut p_mask = 0_u64;
        let mut all_even = true;

        for (d, &e) in cur.iter().enumerate() {
            exponents_flat.push(e);

            if (e & 1) != 0 {
                all_even = false;

                if d < 64 {
                    p_mask |= 1_u64 << d;
                }
            }
        }

        parity.push(p_mask);
        is_even.push(all_even);
        return;
    }

    for v in 0..=rem {
        cur[axis] = v as u8;
        fill_degree_lex_vec(axis + 1, rem - v, cur, exponents_flat, parity, is_even);
    }
}

/// Unified table handle: static zero-alloc reference for all fast `(D, ORD)`,
/// heap fallback only for unusually huge `(D, ORD)`.
pub(crate) enum MonomialTable {
    Static(MonomialTableView<'static>),
    Dynamic(OwnedMonomialTable),
}

impl MonomialTable {
    #[inline]
    pub(crate) fn for_shape<const D: usize, const ORD: usize>() -> Self {
        if let Some(view) = TableCache::<D, ORD>::TABLE {
            Self::Static(view)
        } else {
            Self::Dynamic(OwnedMonomialTable::build::<D, ORD>())
        }
    }

    #[inline]
    pub(crate) fn count(&self) -> usize {
        match self {
            Self::Static(v) => v.count,
            Self::Dynamic(o) => o.count,
        }
    }

    #[inline]
    pub(crate) fn deg_offsets(&self) -> &[usize] {
        match self {
            Self::Static(v) => v.deg_offsets,
            Self::Dynamic(o) => &o.deg_offsets,
        }
    }

    #[inline]
    pub(crate) fn exponents_flat(&self) -> &[u8] {
        match self {
            Self::Static(v) => v.exponents_flat,
            Self::Dynamic(o) => &o.exponents_flat,
        }
    }

    #[inline]
    pub(crate) fn axis_linear(&self) -> &[usize] {
        match self {
            Self::Static(v) => v.axis_linear,
            Self::Dynamic(o) => &o.axis_linear,
        }
    }

    #[inline]
    pub(crate) fn axis_quad(&self) -> &[usize] {
        match self {
            Self::Static(v) => v.axis_quad,
            Self::Dynamic(o) => &o.axis_quad,
        }
    }

    #[inline]
    pub(crate) fn is_all_even(&self, idx: usize) -> bool {
        match self {
            Self::Static(v) => v.parity[idx] == 0,
            Self::Dynamic(o) => o.is_even[idx],
        }
    }

    /// Whether the sum of exponent vectors `exp[i] + exp[j]` has every component even.
    #[inline]
    pub(crate) fn sum_is_all_even<const D: usize>(&self, i: usize, j: usize) -> bool {
        match self {
            Self::Static(v) => v.parity[i] == v.parity[j],
            Self::Dynamic(o) => {
                if D <= 64 {
                    o.parity[i] == o.parity[j]
                } else {
                    let bi = i * D;
                    let bj = j * D;
                    (0..D).all(|d| ((o.exponents_flat[bi + d] ^ o.exponents_flat[bj + d]) & 1) == 0)
                }
            }
        }
    }

    #[inline]
    pub(crate) fn mul_row_start(&self, i: usize) -> usize {
        match self {
            Self::Static(v) => v.mul_row_starts[i],
            Self::Dynamic(o) => o.mul_row_starts[i],
        }
    }

    #[inline]
    pub(crate) fn mul_target(&self, offset: usize) -> usize {
        match self {
            Self::Static(v) => usize::from(v.mul_targets[offset]),
            Self::Dynamic(o) => o.mul_targets[offset],
        }
    }
}

/// Exact interval product `iv * [0, 1]` without rounding error or multiplication.
#[inline]
pub(crate) fn scale_unit_even<F: EnclosureScalar>(iv: Interval<F>) -> Interval<F> {
    let Some((lo, hi)) = iv.bounds else {
        return Interval::empty();
    };

    let z = k::zero();
    let new_lo = if k::cmp(lo, z).is_lt() { lo } else { z };
    let new_hi = if k::cmp(hi, z).is_gt() { hi } else { z };

    Interval::raw(Some((new_lo, new_hi)))
}

/// Exact interval product `iv * [-1, 1]` without rounding error or multiplication.
#[inline]
pub(crate) fn scale_unit_odd<F: EnclosureScalar>(iv: Interval<F>) -> Interval<F> {
    let Some((lo, hi)) = iv.bounds else {
        return Interval::empty();
    };

    let mag = k::max(k::abs_bits(lo), k::abs_bits(hi));

    Interval::raw(Some((k::negate(mag), mag)))
}

/// Scale `iv` by the exact unit-box enclosure of monomial `idx`
/// (`[1, 1]` for `idx == 0`, `[0, 1]` if all exponents even, `[-1, 1]` otherwise).
#[inline]
pub(crate) fn scale_by_monomial_unit<F: EnclosureScalar>(
    table: &MonomialTable,
    idx: usize,
    iv: Interval<F>,
) -> Interval<F> {
    if idx == 0 {
        iv
    } else if table.is_all_even(idx) {
        scale_unit_even(iv)
    } else {
        scale_unit_odd(iv)
    }
}

/// Provide a temporary mutable slice of `len` `Interval<F>` elements initialized
/// to `fill`, using tiered stack buffers for `len <= 512` (0 heap allocations)
/// and falling back to `Vec` only for larger counts.
#[inline]
pub(crate) fn with_interval_buf<F: EnclosureScalar, R>(
    len: usize,
    fill: Interval<F>,
    f: impl FnOnce(&mut [Interval<F>]) -> R,
) -> R {
    if len <= 32 {
        let mut buf = [fill; 32];
        f(&mut buf[..len])
    } else if len <= 128 {
        let mut buf = [fill; 128];
        f(&mut buf[..len])
    } else if len <= 512 {
        let mut buf = [fill; 512];
        f(&mut buf[..len])
    } else {
        let mut buf = vec![fill; len];
        f(&mut buf)
    }
}
