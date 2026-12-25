#!/usr/bin/env python3
"""Generate independent 80-digit mathematical oracle tables for Broomstick BS05.

Uses only Python's standard library (`decimal`, `fractions`, `math`, `struct`)
so the reference values are completely independent of C `libm` and Rust `std`.

Outputs compact hex-encoded TSV tables under `tests/oracles/`:
  - `math_f64.tsv`      : unary/binary elementary functions in binary64
  - `math_f32.tsv`      : unary/binary elementary functions in binary32
  - `special_f64.tsv`   : special functions in binary64
  - `special_f32.tsv`   : special functions in binary32
  - `interval_exact.tsv`: tightest downward/upward binary64 brackets for interval checks
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tests" / "oracles"

# Working precision for function evaluations (decimal digits).
WORK_PREC = 100
# High precision for π used in extreme Payne–Hanek range reduction (up to |x| ~ 1e308).
PI_PREC = 420


# ---------------------------------------------------------------------------
# Exact IEEE-754 bit encoding / decoding helpers
# ---------------------------------------------------------------------------


def f64_to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def bits_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def next_up_f64(x: float) -> float:
    return math.nextafter(x, math.inf)


def next_down_f64(x: float) -> float:
    return math.nextafter(x, -math.inf)


def next_up_f32(x: float) -> float:
    bits = f32_to_bits(x)
    if bits == 0x8000_0000:
        return bits_to_f32(1)
    if bits & 0x8000_0000:
        return bits_to_f32(bits - 1)
    return bits_to_f32(bits + 1)


def next_down_f32(x: float) -> float:
    bits = f32_to_bits(x)
    if bits == 0x0000_0000:
        return bits_to_f32(0x8000_0001)
    if bits & 0x8000_0000:
        return bits_to_f32(bits + 1)
    return bits_to_f32(bits - 1)


def float_bits_to_exact_fraction(bits: int, is_f64: bool) -> Fraction:
    """Convert a finite IEEE-754 binary64/binary32 bit pattern to an exact Fraction."""
    if is_f64:
        sign = (bits >> 63) & 1
        exp = (bits >> 52) & 0x7FF
        frac = bits & ((1 << 52) - 1)
        bias = 1023
        frac_bits = 52
    else:
        sign = (bits >> 31) & 1
        exp = (bits >> 23) & 0xFF
        frac = bits & ((1 << 23) - 1)
        bias = 127
        frac_bits = 23

    if exp == 0 and frac == 0:
        return Fraction(0)

    if exp == 0:
        mant = frac
        e2 = 1 - bias - frac_bits
    else:
        mant = (1 << frac_bits) | frac
        e2 = exp - bias - frac_bits

    val = Fraction(mant << e2, 1) if e2 >= 0 else Fraction(mant, 1 << (-e2))
    return -val if sign else val


def float_bits_to_exact_decimal(bits: int, is_f64: bool) -> Decimal:
    """Convert a finite IEEE-754 binary64/binary32 bit pattern to an exact Decimal."""
    if is_f64:
        sign = (bits >> 63) & 1
        exp = (bits >> 52) & 0x7FF
        frac = bits & ((1 << 52) - 1)
        bias = 1023
        frac_bits = 52
    else:
        sign = (bits >> 31) & 1
        exp = (bits >> 23) & 0xFF
        frac = bits & ((1 << 23) - 1)
        bias = 127
        frac_bits = 23

    if exp == 0 and frac == 0:
        return Decimal("-0") if sign else Decimal("0")

    if exp == 0:
        mant = frac
        e2 = 1 - bias - frac_bits
    else:
        mant = (1 << frac_bits) | frac
        e2 = exp - bias - frac_bits

    with localcontext() as ctx:
        ctx.prec = max(PI_PREC, 1200)
        if e2 >= 0:
            val = Decimal(mant * (1 << e2))
        else:
            # 2^(-k) = 5^k / 10^k is exact in base 10.
            k = -e2
            val = Decimal(mant * (5**k)).scaleb(-k)

    return val.copy_negate() if sign else val


def _encode_magnitude(sign: int, shift: int, n: int, is_f64: bool) -> int:
    """Encode a nonnegative magnitude `n * 2^shift` into IEEE-754 bits."""
    if is_f64:
        exp_bits, frac_bits, bias = 11, 52, 1023
        inf_bits = 0x7FF0_0000_0000_0000
        sign_bit = sign << 63
    else:
        exp_bits, frac_bits, bias = 8, 23, 127
        inf_bits = 0x7F80_0000
        sign_bit = sign << 31

    if n == 0:
        return sign_bit

    # Normalize carry from rounding up (e.g. n == 2^(frac_bits+1)).
    while n >= (1 << (frac_bits + 1)):
        n >>= 1
        shift += 1

    emin = 1 - bias
    emax = bias
    min_sub_exp = emin - frac_bits

    if shift == min_sub_exp and n < (1 << frac_bits):
        return sign_bit | n

    exp = shift + frac_bits
    if exp > emax:
        return sign_bit | inf_bits

    return sign_bit | ((exp + bias) << frac_bits) | (n & ((1 << frac_bits) - 1))


def fraction_to_ieee_bits(q: Fraction, is_f64: bool, neg_zero: bool = False, snap_eps_digits: int = 0) -> tuple[int, int, int]:
    """Return `(nearest_even, round_down, round_up)` IEEE-754 bit patterns for exact Fraction `q`."""
    if q == 0:
        z = (1 << 63) if (is_f64 and neg_zero) else ((1 << 31) if (not is_f64 and neg_zero) else 0)
        return (z, z, z)

    sign = 1 if q < 0 else 0
    q = abs(q)

    if is_f64:
        frac_bits, bias = 52, 1023
        max_bits = 0x7FEF_FFFF_FFFF_FFFF
        inf_bits = 0x7FF0_0000_0000_0000
        sign_bit = sign << 63
    else:
        frac_bits, bias = 23, 127
        max_bits = 0x7F7F_FFFF
        inf_bits = 0x7F80_0000
        sign_bit = sign << 31

    emin = 1 - bias
    emax = bias
    min_sub_exp = emin - frac_bits

    # Exact floor(log2(q)).
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if e >= 0:
        if q.numerator < (q.denominator << e):
            e -= 1
        elif q.numerator >= (q.denominator << (e + 1)):
            e += 1
    else:
        if (q.numerator << (-e)) < q.denominator:
            e -= 1
        elif (q.numerator << (-e - 1)) >= q.denominator:
            e += 1

    if e > emax:
        inf = sign_bit | inf_bits
        mx = sign_bit | max_bits
        if sign == 0:
            return (inf, mx, inf)
        return (inf, inf, mx)

    shift = max(e - frac_bits, min_sub_exp)
    if shift >= 0:
        num = q.numerator
        den = q.denominator << shift
    else:
        num = q.numerator << (-shift)
        den = q.denominator

    n, rem = divmod(num, den)

    # For Decimal approximations computed to 100+ digits, snap values within
    # 10^(-snap_eps_digits) ULP of an exact binary float back to the exact float.
    if snap_eps_digits > 0 and rem != 0:
        scale = 10**snap_eps_digits
        if rem * scale < den:
            rem = 0
        elif (den - rem) * scale < den:
            n += 1
            rem = 0

    twice_rem = rem << 1

    if twice_rem > den or (twice_rem == den and (n & 1) == 1):
        n_rne = n + 1
    else:
        n_rne = n

    n_floor = n
    n_ceil = n if rem == 0 else n + 1

    rne_bits = _encode_magnitude(sign, shift, n_rne, is_f64)
    if sign == 0:
        down_bits = _encode_magnitude(0, shift, n_floor, is_f64)
        up_bits = _encode_magnitude(0, shift, n_ceil, is_f64)
    else:
        down_bits = _encode_magnitude(1, shift, n_ceil, is_f64)
        up_bits = _encode_magnitude(1, shift, n_floor, is_f64)

    return (rne_bits, down_bits, up_bits)


def decimal_to_ieee_bits(val: Decimal, is_f64: bool, snap_eps_digits: int = 60) -> tuple[int, int, int]:
    """Return `(nearest_even, round_down, round_up)` IEEE-754 bit patterns for `val`.

    Uses exact `Fraction` arithmetic so there is zero double-rounding.
    """
    if val.is_nan():
        nan = 0x7FF8_0000_0000_0000 if is_f64 else 0x7FC0_0000
        return (nan, nan, nan)

    if val.is_infinite():
        if is_f64:
            inf = 0xFFF0_0000_0000_0000 if val < 0 else 0x7FF0_0000_0000_0000
        else:
            inf = 0xFF80_0000 if val < 0 else 0x7F80_0000
        return (inf, inf, inf)

    return fraction_to_ieee_bits(Fraction(val), is_f64, neg_zero=val.is_signed(), snap_eps_digits=snap_eps_digits)


# ---------------------------------------------------------------------------
# High-precision transcendental & special function implementations (80+ digits)
# ---------------------------------------------------------------------------


def _compute_atan_inv_int(k: int, prec: int) -> Decimal:
    """Compute atan(1 / k) to `prec` digits via alternating Taylor series."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        inv_k2 = Decimal(k * k)
        term = Decimal(1) / Decimal(k)
        total = term
        n = 1
        eps = Decimal(1).scaleb(-(prec + 6))
        while True:
            term = -term / inv_k2
            contrib = term / Decimal(2 * n + 1)
            if abs(contrib) < eps:
                break
            total += contrib
            n += 1
        return total


def _compute_pi(prec: int) -> Decimal:
    """Compute π to `prec` digits via Machin's formula: 4*(4*atan(1/5) - atan(1/239))."""
    with localcontext() as ctx:
        ctx.prec = prec + 16
        pi = Decimal(4) * (
            Decimal(4) * _compute_atan_inv_int(5, prec + 8)
            - _compute_atan_inv_int(239, prec + 8)
        )
    with localcontext() as ctx:
        ctx.prec = prec
        return +pi


PI_HIGH = _compute_pi(PI_PREC)
with localcontext() as _ctx:
    _ctx.prec = WORK_PREC + 20
    PI = +PI_HIGH
    HALF_PI = PI / Decimal(2)
    TWO_PI = PI * Decimal(2)
    LN2 = Decimal(2).ln()
    LN10 = Decimal(10).ln()
    SQRT2 = Decimal(2).sqrt()
    SQRT_PI = PI.sqrt()
    TWO_OVER_SQRT_PI = Decimal(2) / SQRT_PI
    HALF_LN_2PI = TWO_PI.ln() / Decimal(2)


def _bernoulli_even(max_k: int) -> list[Fraction]:
    """Compute exact Bernoulli numbers B_2, B_4, ..., B_{2*max_k} via Akiyama–Tanigawa."""
    m = 2 * max_k
    a = [Fraction(0)] * (m + 1)
    bs: list[Fraction] = []
    for n in range(m + 1):
        a[n] = Fraction(1, n + 1)
        for j in range(n, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        if n >= 2 and n % 2 == 0:
            bs.append(a[0])
    return bs


BERNOULLI_EVEN = _bernoulli_even(35)  # B_2 through B_70


def d_reduce_pi_half(x: Decimal) -> tuple[int, Decimal]:
    """Exact range reduction `x = k * (π/2) + r`, `|r| <= π/4`, supporting `|x| <= 1e308`."""
    if x == 0:
        return 0, Decimal(0)

    with localcontext() as ctx:
        ctx.prec = PI_PREC
        half_pi = PI_HIGH / Decimal(2)
        q = (x / half_pi).to_integral_value()
        r = x - q * half_pi
        k = int(q) & 3

    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 10
        return k, +r


def _sin_cos_small(r: Decimal) -> tuple[Decimal, Decimal]:
    """Taylor series for sin(r), cos(r) on `|r| <= π/4`."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 16
        r2 = r * r
        s = r
        c = Decimal(1)
        term_s = r
        term_c = Decimal(1)
        eps = Decimal(1).scaleb(-(WORK_PREC + 10))
        n = 1
        while True:
            term_c = -term_c * r2 / Decimal((2 * n - 1) * (2 * n))
            term_s = -term_s * r2 / Decimal((2 * n) * (2 * n + 1))
            c += term_c
            s += term_s
            if abs(term_c) < eps and abs(term_s) < eps:
                break
            n += 1
        return s, c


def d_sin_cos(x: Decimal) -> tuple[Decimal, Decimal]:
    if x == 0:
        return (x, Decimal(1))
    k, r = d_reduce_pi_half(x)
    s, c = _sin_cos_small(r)
    if k == 0:
        return (s, c)
    if k == 1:
        return (c, -s)
    if k == 2:
        return (-s, -c)
    return (-c, s)


def d_sin(x: Decimal) -> Decimal:
    return d_sin_cos(x)[0]


def d_cos(x: Decimal) -> Decimal:
    return d_sin_cos(x)[1]


def d_tan(x: Decimal) -> Decimal:
    if x == 0:
        return x
    s, c = d_sin_cos(x)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 12
        return s / c


def d_atan(x: Decimal) -> Decimal:
    """Arbitrary-precision atan(x) via argument halving + Taylor series."""
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        neg = x < 0
        ax = x.copy_abs()
        invert = ax > Decimal(1)
        if invert:
            ax = Decimal(1) / ax

        # Repeatedly apply half-angle identity: atan(t) = 2 * atan(t / (1 + sqrt(1 + t^2)))
        # until |t| < 2^-8 so Taylor series converges in ~20 terms.
        halvings = 0
        t = ax
        thresh = Decimal("0.004")
        while t > thresh:
            t = t / (Decimal(1) + (Decimal(1) + t * t).sqrt())
            halvings += 1

        t2 = t * t
        term = t
        total = t
        n = 1
        eps = Decimal(1).scaleb(-(WORK_PREC + 14))
        while True:
            term = -term * t2
            contrib = term / Decimal(2 * n + 1)
            total += contrib
            if abs(contrib) < eps:
                break
            n += 1

        res = total * Decimal(1 << halvings)
        if invert:
            res = HALF_PI - res
        return -res if neg else res


def d_asin(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        if x == Decimal(1):
            return HALF_PI
        if x == Decimal(-1):
            return -HALF_PI
        return d_atan(x / (Decimal(1) - x * x).sqrt())


def d_acos(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        if x == Decimal(1):
            return Decimal(0)
        if x == Decimal(-1):
            return PI
        if x == 0:
            return HALF_PI
        if x > 0:
            return d_atan((Decimal(1) - x * x).sqrt() / x)
        return PI - d_atan((Decimal(1) - x * x).sqrt() / (-x))


def d_atan2(y: Decimal, x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        if x > 0:
            return d_atan(y / x)
        if x < 0:
            if y >= 0:
                return d_atan(y / x) + PI
            return d_atan(y / x) - PI
        if y > 0:
            return HALF_PI
        if y < 0:
            return -HALF_PI
        return Decimal(0)


def d_exp(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return x.exp()


def d_exp2(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return (x * LN2).exp()


def d_exp_m1(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if abs(x) < Decimal("1e-5"):
            term = x
            total = x
            n = 2
            eps = Decimal(1).scaleb(-(WORK_PREC + 16))
            while True:
                term = term * x / Decimal(n)
                total += term
                if abs(term) < eps * abs(total):
                    break
                n += 1
            return total
        return x.exp() - Decimal(1)


def d_ln(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return x.ln()


def d_ln_1p(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if abs(x) < Decimal("1e-5"):
            # Series for ln(1+x) = 2 * atanh(x / (2 + x)) converges twice as fast.
            u = x / (Decimal(2) + x)
            u2 = u * u
            term = u
            total = u
            n = 1
            eps = Decimal(1).scaleb(-(WORK_PREC + 16))
            while True:
                term = term * u2
                contrib = term / Decimal(2 * n + 1)
                total += contrib
                if abs(contrib) < eps * abs(total):
                    break
                n += 1
            return Decimal(2) * total
        return (Decimal(1) + x).ln()


def d_log2(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return x.ln() / LN2


def d_log10(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return x.ln() / LN10


def d_sqrt(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 20
        return x.sqrt()


def d_cbrt(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        neg = x < 0
        ax = x.copy_abs()
        # Fast Newton seed via exp(ln/3) then quadratic convergence.
        y = (ax.ln() / Decimal(3)).exp()
        for _ in range(6):
            y = (Decimal(2) * y + ax / (y * y)) / Decimal(3)
        return y.copy_negate() if neg else y


def d_hypot(x: Decimal, y: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        return (x * x + y * y).sqrt()


def d_powf(x: Decimal, y: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if y == 0:
            return Decimal(1)
        return (y * x.ln()).exp()


def d_sinh(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if abs(x) < Decimal("1e-4"):
            x2 = x * x
            term = x
            total = x
            n = 1
            eps = Decimal(1).scaleb(-(WORK_PREC + 16))
            while True:
                term = term * x2 / Decimal((2 * n) * (2 * n + 1))
                total += term
                if abs(term) < eps * abs(total):
                    break
                n += 1
            return total
        ex = x.exp()
        return (ex - Decimal(1) / ex) / Decimal(2)


def d_cosh(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        ex = abs(x).exp()
        return (ex + Decimal(1) / ex) / Decimal(2)


def d_tanh(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if abs(x) > Decimal(120):
            return Decimal(1) if x > 0 else Decimal(-1)
        return d_sinh(x) / d_cosh(x)


def d_asinh(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        neg = x < 0
        ax = x.copy_abs()
        if ax < Decimal("1e-5"):
            u = ax + (ax * ax) / ((Decimal(1) + ax * ax).sqrt() + Decimal(1))
            res = d_ln_1p(u)
        else:
            res = (ax + (ax * ax + Decimal(1)).sqrt()).ln()
        return res.copy_negate() if neg else res


def d_acosh(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if x == Decimal(1):
            return Decimal(0)
        t = x - Decimal(1)
        if t < Decimal("1e-4"):
            return d_ln_1p(t + (t * (t + Decimal(2))).sqrt())
        return (x + (x * x - Decimal(1)).sqrt()).ln()


def d_atanh(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if abs(x) < Decimal("1e-5"):
            return Decimal("0.5") * d_ln_1p(Decimal(2) * x / (Decimal(1) - x))
        return Decimal("0.5") * ((Decimal(1) + x) / (Decimal(1) - x)).ln()


# ---------------------------------------------------------------------------
# Special functions (80+ digits)
# ---------------------------------------------------------------------------


def d_erf(x: Decimal) -> Decimal:
    if x == 0:
        return x
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        neg = x < 0
        ax = x.copy_abs()
        if ax > Decimal(15):
            res = Decimal(1) - d_erfc(ax)
            return res.copy_negate() if neg else res

        # Kummer series: erf(x) = (2/sqrt(π)) * x * exp(-x^2) * sum_{n>=0} (2x^2)^n / (2n+1)!!
        # All terms positive -> zero subtractive cancellation!
        two_x2 = Decimal(2) * ax * ax
        term = Decimal(1)
        total = term
        n = 1
        eps = Decimal(1).scaleb(-(WORK_PREC + 20))
        while True:
            term = term * two_x2 / Decimal(2 * n + 1)
            total += term
            if term < eps * total:
                break
            n += 1

        res = TWO_OVER_SQRT_PI * ax * (-(ax * ax)).exp() * total
        return -res if neg else res


def d_erfcx(x: Decimal) -> Decimal:
    """Scaled complementary error function `exp(x^2) * erfc(x)`."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        if x == 0:
            return Decimal(1)
        if x < Decimal(0):
            return (x * x).exp() * (Decimal(1) + d_erf(-x))
        if x < Decimal(6):
            return (x * x).exp() * (Decimal(1) - d_erf(x))

        # Continued fraction (Lentz) for sqrt(π) * erfcx(x):
        # erfcx(x) = (1/sqrt(π)) * (1 / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...)))))
        # Rewrite as (1/sqrt(π)) * (2x / (2x^2 + 1 - 1*2 / (2x^2 + 5 - 3*4 / (2x^2 + 9 - ...))))
        tiny = Decimal(1).scaleb(-(WORK_PREC + 40))
        eps = Decimal(1).scaleb(-(WORK_PREC + 20))
        b0 = Decimal(2) * x * x + Decimal(1)
        f = b0
        c = f
        d = Decimal(0)
        for m in range(1, 500):
            a_m = -Decimal((2 * m - 1) * (2 * m))
            b_m = b0 + Decimal(4 * m)
            d = b_m + a_m * d
            if d == 0:
                d = tiny
            c = b_m + a_m / c
            if c == 0:
                c = tiny
            d = Decimal(1) / d
            delta = c * d
            f *= delta
            if abs(delta - Decimal(1)) < eps:
                break

        return (Decimal(2) * x) / (SQRT_PI * f)


def d_erfc(x: Decimal) -> Decimal:
    if x == 0:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        if x < Decimal(0):
            return Decimal(1) + d_erf(-x)
        if x < Decimal(6):
            return Decimal(1) - d_erf(x)
        return (-(x * x)).exp() * d_erfcx(x)


def d_erfinv(y: Decimal) -> Decimal:
    if y == 0:
        return y
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        neg = y < 0
        ay = y.copy_abs()
        # Initial guess from exact series (tiny y), float bisection, or tail asymptotic.
        if ay < Decimal("1e-20"):
            x = (SQRT_PI / Decimal(2)) * ay
        elif ay < Decimal("0.99"):
            yf = float(ay)
            lo, hi = 0.0, 5.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if math.erf(mid) < yf:
                    lo = mid
                else:
                    hi = mid
            x = Decimal(str(0.5 * (lo + hi)))
        else:
            q = Decimal(1) - ay
            t = (-q.ln()).sqrt()
            x = t - (Decimal("0.5") * (t * SQRT_PI).ln()) / t

        eps = Decimal(1).scaleb(-(WORK_PREC + 10))
        for _ in range(30):
            if ay > Decimal("0.5"):
                # Solve erfc(x) = 1 - ay directly to avoid cancellation near 1.
                err = d_erfc(x) - (Decimal(1) - ay)
                deriv = -TWO_OVER_SQRT_PI * (-(x * x)).exp()
            else:
                err = d_erf(x) - ay
                deriv = TWO_OVER_SQRT_PI * (-(x * x)).exp()
            step = err / deriv
            x -= step
            if abs(step) <= eps * abs(x):
                break

        return x.copy_negate() if neg else x


def d_erfcinv(p: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 24
        if p == Decimal(1):
            return Decimal(0)
        if p > Decimal(1):
            return -d_erfcinv(Decimal(2) - p)
        if p >= Decimal("0.5"):
            return d_erfinv(Decimal(1) - p)

        # Solve erfc(x) = p for 0 < p < 0.5, including deep tails p ~ 1e-300.
        ln_p = p.ln()
        t = (-ln_p).sqrt()
        # Asymptotic seed: erfc(x) ~ exp(-x^2) / (sqrt(π) x) => x^2 + ln(sqrt(π) x) ≈ -ln(p)
        x = t - ((SQRT_PI * t).ln()) / (Decimal(2) * t)
        eps = Decimal(1).scaleb(-(WORK_PREC + 10))
        for _ in range(35):
            # Solve ln(erfc(x)) - ln(p) = 0; derivative is -2 / (sqrt(π) * erfcx(x)).
            ex = d_erfcx(x)
            ln_erfc = -(x * x) + ex.ln()
            err = ln_erfc - ln_p
            deriv = -TWO_OVER_SQRT_PI / ex
            step = err / deriv
            x -= step
            if abs(step) <= eps * max(Decimal(1), abs(x)):
                break
        return x


def _lgamma_pos(x: Decimal) -> Decimal:
    """Compute ln(Γ(x)) for x > 0 to 100+ digits via argument shift + Bernoulli Stirling."""
    if x == Decimal(1) or x == Decimal(2):
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        shift_prod = Decimal(1)
        z = x
        while z < Decimal(55):
            shift_prod *= z
            z += Decimal(1)

        inv_z = Decimal(1) / z
        inv_z2 = inv_z * inv_z
        power = inv_z
        stirling = Decimal(0)
        for idx, b2k in enumerate(BERNOULLI_EVEN):
            k = idx + 1
            coeff = Decimal(b2k.numerator) / Decimal(b2k.denominator * (2 * k) * (2 * k - 1))
            term = coeff * power
            stirling += term
            power *= inv_z2

        lg_z = (z - Decimal("0.5")) * z.ln() - z + HALF_LN_2PI + stirling
        return lg_z - shift_prod.ln()


def d_lgamma(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        if x > 0:
            return _lgamma_pos(x)
        # Euler reflection: ln|Γ(x)| = ln(π) - ln|sin(π x)| - lgamma(1 - x)
        # Compute |sin(π x)| accurately using fractional part of x.
        n = x.to_integral_value()
        frac = x - n
        s = abs(d_sin(PI * frac))
        return PI.ln() - s.ln() - _lgamma_pos(Decimal(1) - x)


def d_tgamma(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        if x > 0:
            return _lgamma_pos(x).exp()
        n = x.to_integral_value()
        frac = x - n
        s = d_sin(PI * frac)
        # sin(π * (n + frac)) = (-1)^n * sin(π * frac)
        if int(n) & 1:
            s = -s
        return PI / (s * _lgamma_pos(Decimal(1) - x).exp())


def d_ln_beta(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        return _lgamma_pos(a) + _lgamma_pos(b) - _lgamma_pos(a + b)


def d_normal_cdf(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        return Decimal("0.5") * d_erfc(-x / SQRT2)


def d_normal_inv_cdf(p: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 30
        if p == Decimal("0.5"):
            return Decimal(0)
        if p < Decimal("0.5"):
            return -SQRT2 * d_erfcinv(Decimal(2) * p)
        return SQRT2 * d_erfcinv(Decimal(2) * (Decimal(1) - p))


# ---------------------------------------------------------------------------
# Sample point grids (reproducible, deterministic, covering every regime)
# ---------------------------------------------------------------------------


def make_f64_trig_inputs() -> list[float]:
    pts = [
        bits_to_f64(1),
        bits_to_f64(17),
        math.ldexp(1.0, -1022),
        next_down_f64(math.ldexp(1.0, -1022)),
        1e-300,
        1e-16,
        1e-8,
        1e-4,
        0.1,
        0.5,
        math.pi / 4.0,
        next_down_f64(math.pi / 2.0),
        math.pi / 2.0,
        next_up_f64(math.pi / 2.0),
        1.0,
        2.0,
        math.pi,
        next_down_f64(math.pi),
        10.0,
        100.0,
        1e6,
        1e12,
        math.ldexp(1.0, 50),
        math.ldexp(1.0, 100),
        math.ldexp(1.0, 500),
        math.ldexp(1.0, 1000),
        1e300,
        1.7976931348623157e308,  # f64::MAX
    ]
    out: list[float] = []
    for v in pts:
        out.append(v)
        out.append(-v)
    return out


def make_f32_trig_inputs() -> list[float]:
    f32_max = bits_to_f32(0x7F7F_FFFF)
    f32_min_pos = bits_to_f32(0x0080_0000)
    pts = [
        bits_to_f32(1),
        bits_to_f32(17),
        next_down_f32(f32_min_pos),
        f32_min_pos,
        bits_to_f32(f32_to_bits(1e-20)),
        bits_to_f32(f32_to_bits(1e-7)),
        bits_to_f32(f32_to_bits(1e-3)),
        bits_to_f32(f32_to_bits(0.5)),
        bits_to_f32(f32_to_bits(math.pi / 4.0)),
        next_down_f32(bits_to_f32(f32_to_bits(math.pi / 2.0))),
        bits_to_f32(f32_to_bits(math.pi / 2.0)),
        bits_to_f32(f32_to_bits(1.0)),
        bits_to_f32(f32_to_bits(math.pi)),
        bits_to_f32(f32_to_bits(100.0)),
        bits_to_f32(f32_to_bits(1e6)),
        bits_to_f32(f32_to_bits(math.ldexp(1.0, 50))),
        bits_to_f32(f32_to_bits(math.ldexp(1.0, 100))),
        f32_max,
    ]
    out: list[float] = []
    for v in pts:
        out.append(v)
        out.append(-v)
    return out


def emit_math_table(path: Path, is_f64: bool) -> int:
    fmt = (lambda b: f"{b:016x}") if is_f64 else (lambda b: f"{b:08x}")
    to_bits = f64_to_bits if is_f64 else f32_to_bits
    from_bits = bits_to_f64 if is_f64 else bits_to_f32
    n_up = next_up_f64 if is_f64 else next_up_f32
    n_dn = next_down_f64 if is_f64 else next_down_f32

    min_pos = math.ldexp(1.0, -1022) if is_f64 else bits_to_f32(0x0080_0000)
    fmax = 1.7976931348623157e308 if is_f64 else bits_to_f32(0x7F7F_FFFF)
    sub1 = from_bits(1)
    sub7 = from_bits(7)

    def cast(v: float) -> float:
        return v if is_f64 else from_bits(to_bits(v))

    trig_xs = make_f64_trig_inputs() if is_f64 else make_f32_trig_inputs()

    unit_xs = [
        -1.0,
        n_up(cast(-1.0)),
        cast(-0.9999),
        cast(-0.75),
        cast(-0.5),
        cast(-0.1),
        cast(-1e-6),
        -min_pos,
        -sub1,
        sub1,
        min_pos,
        cast(1e-6),
        cast(0.1),
        cast(0.5),
        cast(0.75),
        cast(0.9999),
        n_dn(cast(1.0)),
        1.0,
    ]
    atanh_xs = [x for x in unit_xs if abs(x) < 1.0]

    exp_hi = 709.7 if is_f64 else 88.7
    exp_lo = -744.0 if is_f64 else -103.0
    exp_xs = [
        cast(exp_lo),
        cast(-708.0 if is_f64 else -87.0),
        cast(-10.0),
        cast(-1.0),
        cast(-0.35),
        cast(-1e-4),
        cast(-1e-7 if not is_f64 else -1e-14),
        -min_pos,
        -sub1,
        sub1,
        min_pos,
        cast(1e-7 if not is_f64 else 1e-14),
        cast(1e-4),
        cast(0.35),
        cast(1.0),
        cast(10.0),
        cast(100.0 if is_f64 else 50.0),
        cast(exp_hi),
    ]

    exp2_xs = [
        cast(-1073.0 if is_f64 else -148.0),
        cast(-1022.0 if is_f64 else -126.0),
        cast(-10.5),
        cast(-0.5),
        cast(-1e-6),
        -sub1,
        sub1,
        cast(1e-6),
        cast(0.5),
        cast(10.5),
        cast(1023.5 if is_f64 else 127.5),
    ]

    pos_xs = [
        sub1,
        sub7,
        n_dn(min_pos),
        min_pos,
        n_up(min_pos),
        cast(1e-20 if not is_f64 else 1e-200),
        cast(1e-6),
        cast(0.25),
        cast(0.5),
        n_dn(cast(1.0)),
        cast(1.0),
        n_up(cast(1.0)),
        cast(math.sqrt(2.0)),
        cast(2.0),
        cast(math.e),
        cast(10.0),
        cast(1000.0),
        cast(1e20 if not is_f64 else 1e200),
        n_dn(fmax),
        fmax,
    ]

    ln1p_xs = [
        n_up(cast(-1.0)),
        cast(-0.999),
        cast(-0.5),
        cast(-0.3),
        cast(-1e-5),
        cast(-1e-12 if is_f64 else -1e-7),
        -min_pos,
        -sub1,
        sub1,
        min_pos,
        cast(1e-12 if is_f64 else 1e-7),
        cast(1e-5),
        cast(0.3),
        cast(1.0),
        cast(100.0),
        cast(1e20 if not is_f64 else 1e200),
        fmax,
    ]

    hyp_xs = [
        cast(-709.0 if is_f64 else -88.0),
        cast(-20.0),
        cast(-1.0),
        cast(-0.1),
        cast(-1e-6),
        -min_pos,
        -sub1,
        sub1,
        min_pos,
        cast(1e-6),
        cast(0.1),
        cast(1.0),
        cast(20.0),
        cast(709.0 if is_f64 else 88.0),
    ]

    acosh_xs = [
        cast(1.0),
        n_up(cast(1.0)),
        cast(1.0001),
        cast(1.5),
        cast(2.0),
        cast(10.0),
        cast(1e6),
        cast(1e20 if not is_f64 else 1e150),
        fmax,
    ]

    asinh_xs = [
        -fmax,
        cast(-1e20 if not is_f64 else -1e150),
        cast(-10.0),
        cast(-1.0),
        cast(-1e-6),
        -sub1,
        sub1,
        cast(1e-6),
        cast(1.0),
        cast(10.0),
        cast(1e20 if not is_f64 else 1e150),
        fmax,
    ]

    cbrt_xs = pos_xs + [-x for x in pos_xs]

    unary_specs = [
        ("sin", trig_xs, d_sin),
        ("cos", trig_xs, d_cos),
        ("tan", trig_xs, d_tan),
        ("asin", unit_xs, d_asin),
        ("acos", unit_xs, d_acos),
        ("atan", asinh_xs, d_atan),
        ("sinh", hyp_xs, d_sinh),
        ("cosh", hyp_xs, d_cosh),
        ("tanh", hyp_xs, d_tanh),
        ("asinh", asinh_xs, d_asinh),
        ("acosh", acosh_xs, d_acosh),
        ("atanh", atanh_xs, d_atanh),
        ("exp", exp_xs, d_exp),
        ("exp2", exp2_xs, d_exp2),
        ("exp_m1", exp_xs, d_exp_m1),
        ("ln", pos_xs, d_ln),
        ("ln_1p", ln1p_xs, d_ln_1p),
        ("log2", pos_xs, d_log2),
        ("log10", pos_xs, d_log10),
        ("sqrt", pos_xs, d_sqrt),
        ("cbrt", cbrt_xs, d_cbrt),
    ]

    atan2_pairs = [
        (cast(1.0), cast(1.0)),
        (cast(1.0), cast(-1.0)),
        (cast(-1.0), cast(1.0)),
        (cast(-1.0), cast(-1.0)),
        (sub1, sub1),
        (min_pos, cast(1.0)),
        (cast(1.0), min_pos),
        (fmax, fmax),
        (-fmax, fmax),
        (fmax, -fmax),
        (cast(1e-10), cast(-1e10)),
        (cast(-1e-10), cast(-1e10)),
        (cast(3.0), cast(4.0)),
        (cast(-3.0), cast(-4.0)),
    ]

    hypot_pairs = [
        (cast(3.0), cast(4.0)),
        (sub1, sub1),
        (from_bits(3), from_bits(4)),
        (min_pos, min_pos),
        (cast(1e20 if not is_f64 else 1e200), cast(1e20 if not is_f64 else 1e200)),
        (cast(1e-20 if not is_f64 else 1e-200), cast(1e-20 if not is_f64 else 1e-200)),
        (cast(1e20 if not is_f64 else 1e200), cast(1e-20 if not is_f64 else 1e-200)),
        (cast(fmax / 2.0), cast(fmax / 2.0)),
    ]

    powf_pairs = [
        (cast(2.0), cast(0.5)),
        (cast(2.0), cast(-0.5)),
        (cast(0.5), cast(2.5)),
        (cast(1.0001), cast(1000.0)),
        (cast(0.9999), cast(1000.0)),
        (cast(10.0), cast(3.7)),
        (cast(10.0), cast(-3.7)),
        (cast(math.e), cast(10.25)),
        (cast(1e-10), cast(0.3)),
        (cast(1e10), cast(-0.3)),
        (sub1, cast(0.5)),
        (min_pos, cast(0.25)),
        (fmax, cast(0.5)),
        (cast(1.5), cast(50.0)),
        (cast(1.5), cast(-50.0)),
    ]

    binary_specs = [
        ("atan2", atan2_pairs, d_atan2),
        ("hypot", hypot_pairs, d_hypot),
        ("powf", powf_pairs, d_powf),
    ]

    rows: list[str] = [
        "# Generated by scripts/generate_oracles.py (80-digit exact Decimal -> IEEE-754 RNE)",
        "# func\targc\targ0_hex\targ1_hex\texpected_rne_hex",
    ]

    for name, xs, fn in unary_specs:
        seen: set[int] = set()
        for x in xs:
            b = to_bits(x)
            if b in seen:
                continue
            seen.add(b)
            dx = float_bits_to_exact_decimal(b, is_f64)
            res = fn(dx)
            rne, _, _ = decimal_to_ieee_bits(res, is_f64)
            rows.append(f"{name}\t1\t{fmt(b)}\t{fmt(0)}\t{fmt(rne)}")

    for name, pairs, fn in binary_specs:
        for a, b in pairs:
            ba, bb = to_bits(a), to_bits(b)
            da = float_bits_to_exact_decimal(ba, is_f64)
            db = float_bits_to_exact_decimal(bb, is_f64)
            res = fn(da, db)
            rne, _, _ = decimal_to_ieee_bits(res, is_f64)
            rows.append(f"{name}\t2\t{fmt(ba)}\t{fmt(bb)}\t{fmt(rne)}")

    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 2


def emit_special_table(path: Path, is_f64: bool) -> int:
    fmt = (lambda b: f"{b:016x}") if is_f64 else (lambda b: f"{b:08x}")
    to_bits = f64_to_bits if is_f64 else f32_to_bits
    from_bits = bits_to_f64 if is_f64 else bits_to_f32
    min_pos = math.ldexp(1.0, -1022) if is_f64 else bits_to_f32(0x0080_0000)
    sub1 = from_bits(1)

    def cast(v: float) -> float:
        return v if is_f64 else from_bits(to_bits(v))

    erf_xs = [
        cast(-6.0),
        cast(-3.5),
        cast(-1.5),
        cast(-1.0),
        cast(-0.5),
        cast(-1e-4),
        -min_pos,
        -sub1,
        sub1,
        min_pos,
        cast(1e-7 if not is_f64 else 1e-14),
        cast(1e-4),
        cast(0.1),
        cast(0.5),
        cast(0.8427),
        cast(1.0),
        cast(1.5),
        cast(2.0),
        cast(3.0),
        cast(4.5),
        cast(6.0),
    ]

    erfc_xs = [
        cast(-5.0),
        cast(-1.0),
        cast(-1e-5),
        cast(0.0),
        cast(1e-5),
        cast(0.5),
        cast(1.0),
        cast(2.0),
        cast(4.0),
        cast(6.0),
        cast(8.0),
        cast(9.5 if not is_f64 else 12.0),
        cast(10.0 if not is_f64 else 20.0),
        cast(10.0 if not is_f64 else 26.0),
    ]

    erfcx_xs = [
        cast(-2.0),
        cast(-0.5),
        cast(0.0),
        cast(1e-5),
        cast(0.5),
        cast(1.0),
        cast(3.0),
        cast(10.0),
        cast(50.0),
        cast(1000.0),
        cast(1e15 if not is_f64 else 1e100),
    ]

    erfinv_xs = [
        cast(-0.999999 if not is_f64 else -0.999999999999),
        cast(-0.99),
        cast(-0.5),
        cast(-1e-5),
        -min_pos,
        sub1,
        min_pos,
        cast(1e-5),
        cast(0.1),
        cast(0.5),
        cast(0.9),
        cast(0.999),
        cast(0.999999 if not is_f64 else 0.999999999999),
    ]

    erfcinv_xs = [
        cast(1e-35 if not is_f64 else 1e-300),
        cast(1e-20 if not is_f64 else 1e-100),
        cast(1e-10),
        cast(1e-4),
        cast(0.1),
        cast(0.5),
        cast(0.999),
        cast(1.0),
        cast(1.5),
        cast(1.999),
    ]

    lgamma_xs = [
        cast(-10.5),
        cast(-3.5),
        cast(-2.25),
        cast(-1.5),
        cast(-0.5),
        cast(-0.01),
        cast(1e-7 if not is_f64 else 1e-12),
        cast(0.01),
        cast(0.5),
        cast(0.999),
        cast(1.001),
        cast(1.461632),
        cast(1.999),
        cast(2.001),
        cast(3.5),
        cast(10.0),
        cast(50.0),
        cast(1000.0),
        cast(1e10),
    ]

    tgamma_xs = [
        cast(-10.5),
        cast(-3.5),
        cast(-2.5),
        cast(-1.5),
        cast(-0.5),
        cast(-0.1),
        cast(1e-5),
        cast(0.1),
        cast(0.5),
        cast(1.0),
        cast(1.5),
        cast(2.5),
        cast(5.0),
        cast(10.0),
        cast(20.0),
        cast(34.0 if not is_f64 else 100.0),
        cast(34.5 if not is_f64 else 170.5),
    ]

    normal_cdf_xs = [
        cast(-13.0 if not is_f64 else -37.0),
        cast(-8.0 if not is_f64 else -20.0),
        cast(-5.0),
        cast(-2.0),
        cast(-1.0),
        cast(-1e-5),
        cast(0.0),
        cast(1e-5),
        cast(1.0),
        cast(2.0),
        cast(5.0),
        cast(8.0),
    ]

    normal_inv_cdf_xs = [
        cast(1e-35 if not is_f64 else 1e-300),
        cast(1e-20 if not is_f64 else 1e-100),
        cast(1e-10),
        cast(1e-4),
        cast(0.01),
        cast(0.25),
        cast(0.499999 if not is_f64 else 0.499999999),
        cast(0.5),
        cast(0.500001 if not is_f64 else 0.500000001),
        cast(0.75),
        cast(0.99),
        cast(0.999999 if not is_f64 else 0.999999999999),
    ]

    ln_beta_pairs = [
        (cast(0.5), cast(0.5)),
        (cast(1.0), cast(1.0)),
        (cast(0.1), cast(0.2)),
        (cast(2.5), cast(3.5)),
        (cast(10.0), cast(20.0)),
        (cast(0.5), cast(100.0)),
        (cast(100.0), cast(200.0)),
        (cast(1e-5), cast(1e5)),
    ]

    unary_specs = [
        ("erf", erf_xs, d_erf),
        ("erfc", erfc_xs, d_erfc),
        ("erfcx", erfcx_xs, d_erfcx),
        ("erfinv", erfinv_xs, d_erfinv),
        ("erfcinv", erfcinv_xs, d_erfcinv),
        ("lgamma", lgamma_xs, d_lgamma),
        ("tgamma", tgamma_xs, d_tgamma),
        ("normal_cdf", normal_cdf_xs, d_normal_cdf),
        ("normal_inv_cdf", normal_inv_cdf_xs, d_normal_inv_cdf),
    ]

    rows: list[str] = [
        "# Generated by scripts/generate_oracles.py (80-digit exact Decimal -> IEEE-754 RNE)",
        "# func\targc\targ0_hex\targ1_hex\texpected_rne_hex",
    ]

    for name, xs, fn in unary_specs:
        seen: set[int] = set()
        for x in xs:
            b = to_bits(x)
            if b in seen:
                continue
            seen.add(b)
            dx = float_bits_to_exact_decimal(b, is_f64)
            res = fn(dx)
            rne, _, _ = decimal_to_ieee_bits(res, is_f64)
            rows.append(f"{name}\t1\t{fmt(b)}\t{fmt(0)}\t{fmt(rne)}")

    for a, b in ln_beta_pairs:
        ba, bb = to_bits(a), to_bits(b)
        da = float_bits_to_exact_decimal(ba, is_f64)
        db = float_bits_to_exact_decimal(bb, is_f64)
        res = d_ln_beta(da, db)
        rne, _, _ = decimal_to_ieee_bits(res, is_f64)
        rows.append(f"ln_beta\t2\t{fmt(ba)}\t{fmt(bb)}\t{fmt(rne)}")

    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 2


def emit_interval_exact_table(path: Path) -> int:
    """Emit tightest exact binary64 `[down, up]` enclosures for point inputs."""
    fmt = lambda b: f"{b:016x}"
    min_pos = math.ldexp(1.0, -1022)
    sub1 = bits_to_f64(1)

    unary_cases: list[tuple[str, list[float], object]] = [
        ("sqrt", [sub1, min_pos, 0.5, 2.0, 3.0, 1e100, 1e-100], d_sqrt),
        ("cbrt", [-1e100, -27.0, -2.0, -sub1, sub1, 2.0, 8.0, 1e100], d_cbrt),
        ("sin", [-1e20, -100.0, -1.5, -1e-10, sub1, 0.5, 1.0, math.pi, 1e6, math.ldexp(1.0, 100)], d_sin),
        ("cos", [-1e20, -100.0, -1.5, -1e-10, sub1, 0.5, 1.0, math.pi, 1e6, math.ldexp(1.0, 100)], d_cos),
        ("tan", [-1.5, -0.5, -1e-10, sub1, 0.5, 1.0, 1.5, 100.0], d_tan),
        ("asin", [-1.0, -0.75, -1e-10, sub1, 0.5, 0.9999, 1.0], d_asin),
        ("acos", [-1.0, -0.75, -1e-10, 0.0, 0.5, 0.9999, 1.0], d_acos),
        ("atan", [-1e100, -10.0, -1.0, -1e-10, sub1, 0.5, 1.0, 1e100], d_atan),
        ("sinh", [-100.0, -1.0, -1e-10, sub1, 0.5, 1.0, 100.0], d_sinh),
        ("cosh", [-100.0, -1.0, -1e-10, 0.0, 0.5, 1.0, 100.0], d_cosh),
        ("tanh", [-20.0, -1.0, -1e-10, sub1, 0.5, 1.0, 20.0], d_tanh),
        ("asinh", [-1e100, -10.0, -1.0, -1e-10, sub1, 0.5, 1.0, 1e100], d_asinh),
        ("acosh", [1.0, next_up_f64(1.0), 1.0001, 2.0, 100.0, 1e100], d_acosh),
        ("atanh", [-0.9999, -0.5, -1e-10, sub1, 0.5, 0.9999], d_atanh),
        ("exp", [-700.0, -10.0, -1.0, -1e-12, 0.0, 1e-12, 1.0, 10.0, 700.0], d_exp),
        ("exp_m1", [-100.0, -1.0, -1e-12, -sub1, sub1, 1e-12, 1.0, 100.0], d_exp_m1),
        ("exp2", [-1000.0, -10.5, -0.5, 0.0, 0.5, 10.5, 1000.0], d_exp2),
        ("ln", [sub1, min_pos, 0.5, 1.0, 2.0, math.e, 1e100], d_ln),
        ("ln_1p", [-0.999, -0.5, -1e-12, -sub1, sub1, 1e-12, 0.5, 100.0, 1e100], d_ln_1p),
        ("log2", [sub1, min_pos, 0.5, 1.0, 2.0, 3.0, 1e100], d_log2),
        ("log10", [sub1, min_pos, 0.5, 1.0, 10.0, 100.0, 1e100], d_log10),
    ]

    binary_exact_cases: list[tuple[str, list[tuple[float, float]], object]] = [
        ("add", [(1.0, 1e-16), (1.0, -1e-16), (1e300, 1e284), (sub1, sub1), (-1.0, 1e-20)], lambda a, b: a + b),
        ("sub", [(1.0, 1e-16), (1.0, -1e-16), (1e300, 1e284), (sub1, 2.0 * sub1)], lambda a, b: a - b),
        ("mul", [(1.0 + 1e-15, 1.0 - 1e-15), (1.0 / 3.0, 3.0), (1e-200, 1e-110), (1e200, 1e100)], lambda a, b: a * b),
        ("div", [(1.0, 3.0), (-1.0, 3.0), (1.0, 7.0), (1e-200, 1e110), (1e200, 1e-100)], lambda a, b: a / b),
    ]

    binary_decimal_cases: list[tuple[str, list[tuple[float, float]], object]] = [
        ("hypot", [(3.0, 4.0), (1.0, 1.0), (sub1, sub1), (1e200, 1e200), (1e-200, 1e-200)], d_hypot),
        ("atan2", [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0), (3.0, 4.0)], d_atan2),
        ("powf", [(2.0, 0.5), (3.0, 0.7), (0.5, -1.5), (10.0, 2.3)], d_powf),
    ]

    rows: list[str] = [
        "# Generated by scripts/generate_oracles.py (100-digit exact Decimal / Fraction -> tightest [down, up] binary64)",
        "# func\targc\targ0_hex\targ1_hex\texact_down_hex\texact_up_hex",
    ]

    for name, xs, fn in unary_cases:
        for x in xs:
            b = f64_to_bits(x)
            dx = float_bits_to_exact_decimal(b, True)
            res = fn(dx)
            _, dn, up = decimal_to_ieee_bits(res, True)
            rows.append(f"{name}\t1\t{fmt(b)}\t{fmt(0)}\t{fmt(dn)}\t{fmt(up)}")

    for name, pairs, fn in binary_exact_cases:
        for a, b in pairs:
            ba, bb = f64_to_bits(a), f64_to_bits(b)
            qa = float_bits_to_exact_fraction(ba, True)
            qb = float_bits_to_exact_fraction(bb, True)
            res = fn(qa, qb)
            _, dn, up = fraction_to_ieee_bits(res, True, snap_eps_digits=0)
            rows.append(f"{name}\t2\t{fmt(ba)}\t{fmt(bb)}\t{fmt(dn)}\t{fmt(up)}")

    for name, pairs, fn in binary_decimal_cases:
        for a, b in pairs:
            ba, bb = f64_to_bits(a), f64_to_bits(b)
            da = float_bits_to_exact_decimal(ba, True)
            db = float_bits_to_exact_decimal(bb, True)
            with localcontext() as ctx:
                ctx.prec = WORK_PREC + 24
                res = fn(da, db)
            _, dn, up = decimal_to_ieee_bits(res, True)
            rows.append(f"{name}\t2\t{fmt(ba)}\t{fmt(bb)}\t{fmt(dn)}\t{fmt(up)}")

    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 2


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {
        "math_f64.tsv": emit_math_table(OUT_DIR / "math_f64.tsv", True),
        "math_f32.tsv": emit_math_table(OUT_DIR / "math_f32.tsv", False),
        "special_f64.tsv": emit_special_table(OUT_DIR / "special_f64.tsv", True),
        "special_f32.tsv": emit_special_table(OUT_DIR / "special_f32.tsv", False),
        "interval_exact.tsv": emit_interval_exact_table(OUT_DIR / "interval_exact.tsv"),
    }
    for name, count in counts.items():
        size = (OUT_DIR / name).stat().st_size
        print(f"wrote {name}: {count} vectors ({size} bytes)")


if __name__ == "__main__":
    main()
