#!/usr/bin/env python3
"""Generate independent 100-digit mathematical oracles for BS07 Tier-2 special
functions and `broomstick-stats` probability distributions.

Uses only Python's standard library (`decimal`, `fractions`, `math`, `struct`)
and imports exact IEEE-754 bit rounding & Bernoulli helpers from `generate_oracles.py`.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import generate_oracles as base  # noqa: E402

ROOT = SCRIPT_DIR.parent
OUT_DIR = ROOT / "tests" / "oracles"

PREC = 140

with localcontext() as _ctx:
    _ctx.prec = PREC + 20
    PI = +base.PI_HIGH
    HALF_PI = PI / Decimal(2)
    TWO_PI = PI * Decimal(2)
    LN2 = Decimal(2).ln()
    SQRT2 = Decimal(2).sqrt()
    E_CONST = Decimal(1).exp()
    NEG_INV_E = -(Decimal(1) / E_CONST)

    # Euler-Mascheroni γ computed to 120 digits via Brent-McMillan / harmonic + Bernoulli:
    # gamma = H_N - ln(N) - 1/(2N) + sum_{k=1}^{30} B_{2k} / (2k * N^{2k}) with N = 100.
    _n = 100
    _h = sum((Decimal(1) / Decimal(k) for k in range(1, _n + 1)), Decimal(0))
    _inv_n2 = Decimal(1) / Decimal(_n * _n)
    _pw = _inv_n2
    _corr = Decimal(0)
    for _idx, _b2k in enumerate(base.BERNOULLI_EVEN):
        _k = _idx + 1
        _corr += (Decimal(_b2k.numerator) / Decimal(_b2k.denominator * 2 * _k)) * _pw
        _pw *= _inv_n2
    EULER_GAMMA = _h - Decimal(_n).ln() - Decimal(1) / Decimal(2 * _n) + _corr


def d_jn(n: int, x: Decimal) -> Decimal:
    """Exact power series for J_n(x) at 140+ digits (independent of Hankel asymptotic)."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        neg_n = n < 0
        order = abs(n)
        sign = Decimal(-1) if (neg_n and (order & 1)) else Decimal(1)
        if x < 0:
            if order & 1:
                sign = -sign
            x = x.copy_abs()
        if x == 0:
            return Decimal(1) if order == 0 else Decimal(0)

        half_x = x / Decimal(2)
        z = half_x * half_x
        fact_n = Decimal(math.factorial(order))
        term = (half_x**order) / fact_n
        total = term
        eps = Decimal(1).scaleb(-(PREC + 8))
        k = 1
        while True:
            term = -(term * z) / Decimal(k * (k + order))
            total += term
            if abs(term) < eps * max(Decimal(1), abs(total)):
                break
            k += 1
        return sign * total


def d_y0_y1(x: Decimal) -> tuple[Decimal, Decimal]:
    """Exact Neumann series for (Y_0(x), Y_1(x)) at 140+ digits."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        half_x = x / Decimal(2)
        z = half_x * half_x
        eps = Decimal(1).scaleb(-(PREC + 8))

        j0_t = Decimal(1)
        j0_s = Decimal(1)
        y0_s = Decimal(0)

        j1_t = Decimal(1)
        j1_s = Decimal(1)
        y1_s = Decimal(1)

        harmonic = Decimal(0)
        k = 1
        while True:
            j0_t = -(j0_t * z) / Decimal(k * k)
            j1_t = -(j1_t * z) / Decimal(k * (k + 1))
            harmonic += Decimal(1) / Decimal(k)
            j0_s += j0_t
            y0_s += j0_t * harmonic
            j1_s += j1_t
            y1_s += j1_t * (Decimal(2) * harmonic + Decimal(1) / Decimal(k + 1))
            if abs(j0_t) < eps * max(Decimal(1), abs(j0_s)):
                break
            k += 1

        j1 = half_x * j1_s
        l_hx = half_x.ln() + EULER_GAMMA
        two_over_pi = Decimal(2) / PI
        y0 = two_over_pi * (l_hx * j0_s - y0_s)
        y1 = two_over_pi * (l_hx * j1 - Decimal(1) / x - (half_x / Decimal(2)) * y1_s)
        return y0, y1


def d_yn(n: int, x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        neg_n = n < 0
        order = abs(n)
        sign = Decimal(-1) if (neg_n and (order & 1)) else Decimal(1)
        y0, y1 = d_y0_y1(x)
        if order == 0:
            return sign * y0
        if order == 1:
            return sign * y1
        ym1, yk = y0, y1
        for k in range(1, order):
            ym1, yk = yk, (Decimal(2 * k) / x) * yk - ym1
        return sign * yk


def d_in(n: int, x: Decimal) -> Decimal:
    """Exact positive power series for I_n(x) at 140+ digits."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        order = abs(n)
        sign = Decimal(-1) if (x < 0 and (order & 1)) else Decimal(1)
        ax = x.copy_abs()
        if ax == 0:
            return Decimal(1) if order == 0 else Decimal(0)
        half_x = ax / Decimal(2)
        z = half_x * half_x
        term = (half_x**order) / Decimal(math.factorial(order))
        total = term
        eps = Decimal(1).scaleb(-(PREC + 8))
        k = 1
        while True:
            term = (term * z) / Decimal(k * (k + order))
            total += term
            if term < eps * total:
                break
            k += 1
        return sign * total


def d_k0_k1(x: Decimal) -> tuple[Decimal, Decimal]:
    """Exact Neumann series for (K_0(x), K_1(x)) at 140+ digits (independent of CF2)."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        half_x = x / Decimal(2)
        z = half_x * half_x
        eps = Decimal(1).scaleb(-(PREC + 8))

        t0 = Decimal(1)
        i0 = Decimal(1)
        h0 = Decimal(0)

        t1 = Decimal(1)
        i1s = Decimal(1)
        h1 = Decimal(1)

        harmonic = Decimal(0)
        k = 1
        while True:
            t0 = (t0 * z) / Decimal(k * k)
            t1 = (t1 * z) / Decimal(k * (k + 1))
            harmonic += Decimal(1) / Decimal(k)
            i0 += t0
            h0 += t0 * harmonic
            i1s += t1
            h1 += t1 * (Decimal(2) * harmonic + Decimal(1) / Decimal(k + 1))
            if t0 < eps * i0:
                break
            k += 1

        i1 = half_x * i1s
        l_hx = half_x.ln() + EULER_GAMMA
        k0 = -l_hx * i0 + h0
        k1 = Decimal(1) / x + l_hx * i1 - (half_x / Decimal(2)) * h1
        return k0, k1


def d_kn(n: int, x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        order = abs(n)
        k0, k1 = d_k0_k1(x)
        if order == 0:
            return k0
        if order == 1:
            return k1
        km1, kk = k0, k1
        for k in range(1, order):
            km1, kk = kk, (Decimal(2 * k) / x) * kk + km1
        return kk


def d_digamma(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if x < 0:
            n = x.to_integral_value()
            frac = x - n
            s, c = base.d_sin_cos(PI * frac)
            return d_digamma(Decimal(1) - x) - PI * (c / s)
        z = x
        acc = Decimal(0)
        while z < Decimal(60):
            acc -= Decimal(1) / z
            z += Decimal(1)
        inv_z = Decimal(1) / z
        inv_z2 = inv_z * inv_z
        pw = inv_z2
        ser = Decimal(0)
        for idx, b2k in enumerate(base.BERNOULLI_EVEN):
            k = idx + 1
            ser += (Decimal(b2k.numerator) / Decimal(b2k.denominator * 2 * k)) * pw
            pw *= inv_z2
        return acc + z.ln() - inv_z / Decimal(2) - ser


def d_trigamma(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if x < 0:
            n = x.to_integral_value()
            frac = x - n
            s = base.d_sin(PI * frac)
            return (PI / s) ** 2 - d_trigamma(Decimal(1) - x)
        z = x
        acc = Decimal(0)
        while z < Decimal(60):
            acc += Decimal(1) / (z * z)
            z += Decimal(1)
        inv_z = Decimal(1) / z
        inv_z2 = inv_z * inv_z
        pw = inv_z2 * inv_z
        ser = Decimal(0)
        for b2k in base.BERNOULLI_EVEN:
            ser += (Decimal(b2k.numerator) / Decimal(b2k.denominator)) * pw
            pw *= inv_z2
        return acc + inv_z + inv_z2 / Decimal(2) + ser


def d_gammainc_pair(a: Decimal, x: Decimal) -> tuple[Decimal, Decimal]:
    """Compute `(P(a, x), Q(a, x))` to 100+ digits using high-precision series / CF."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if x == 0:
            return Decimal(0), Decimal(1)
        eps = Decimal(1).scaleb(-(PREC + 6))
        if x < a + Decimal(40):
            term = Decimal(1)
            total = Decimal(1)
            denom = a
            while True:
                denom += Decimal(1)
                term = (term * x) / denom
                total += term
                if term < eps * total:
                    break
            log_pref = a * x.ln() - x - base.d_lgamma(a + Decimal(1))
            p = (log_pref + total.ln()).exp()
            return p, Decimal(1) - p

        # Lentz CF for Q(a, x) when x is far above a.
        tiny = Decimal(1).scaleb(-(PREC + 40))
        b = x + Decimal(1) - a
        c = Decimal(1).scaleb(PREC + 30)
        d = Decimal(1) / b
        h = d
        for i in range(1, 2000):
            an = -Decimal(i) * (Decimal(i) - a)
            b += Decimal(2)
            d = an * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            d = Decimal(1) / d
            delta = d * c
            h *= delta
            if abs(delta - Decimal(1)) < eps:
                break
        log_pref = a * x.ln() - x - base.d_lgamma(a)
        q = (log_pref + h.ln()).exp()
        return Decimal(1) - q, q


def d_betainc(a: Decimal, b: Decimal, x: Decimal) -> Decimal:
    """Exact positive-term 2F1 series for I_x(a, b) (independent of Rust's Lentz CF)."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if x == 0:
            return Decimal(0)
        if x == 1:
            return Decimal(1)
        if x > Decimal("0.5"):
            return Decimal(1) - d_betainc(b, a, Decimal(1) - x)

        # I_x(a, b) = (x^a * (1-x)^b / (a * B(a, b))) * sum_{k>=0} ((a+b)_k / (a+1)_k) * x^k
        # All terms strictly positive for 0 < x <= 0.5 -> zero cancellation!
        eps = Decimal(1).scaleb(-(PREC + 6))
        term = Decimal(1)
        total = Decimal(1)
        ab = a + b
        k = 0
        while True:
            term = term * (ab + Decimal(k)) * x / (a + Decimal(k + 1))
            total += term
            if term < eps * total:
                break
            k += 1
        log_pref = a * x.ln() + b * (Decimal(1) - x).ln() - base.d_ln_beta(a, b) - a.ln()
        return (log_pref + total.ln()).exp()


def d_betaincinv(a: Decimal, b: Decimal, p: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 10
        if p == 0:
            return Decimal(0)
        if p == 1:
            return Decimal(1)
        lo, hi = Decimal(0), Decimal(1)
        # Bisect 30 times to bracket tightly, then Newton to 100+ digits.
        for _ in range(30):
            mid = (lo + hi) / Decimal(2)
            if d_betainc(a, b, mid) < p:
                lo = mid
            else:
                hi = mid
        x = (lo + hi) / Decimal(2)
        lb = base.d_ln_beta(a, b)
        eps = Decimal(1).scaleb(-105)
        for _ in range(40):
            fx = d_betainc(a, b, x)
            err = fx - p
            if err < 0:
                lo = max(lo, x)
            else:
                hi = min(hi, x)
            df = ((a - Decimal(1)) * x.ln() + (b - Decimal(1)) * (Decimal(1) - x).ln() - lb).exp()
            cand = x - err / df if df > 0 else (lo + hi) / Decimal(2)
            if cand <= lo or cand >= hi:
                cand = (lo + hi) / Decimal(2)
            step = abs(cand - x)
            x = cand
            if step <= eps * max(Decimal("1e-300"), abs(x)):
                break
        return x


def d_gammaincinv(a: Decimal, p: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 10
        lo, hi = Decimal(0), max(Decimal(1), a)
        while d_gammainc_pair(a, hi)[0] < p:
            hi *= Decimal(2)
        for _ in range(30):
            mid = (lo + hi) / Decimal(2)
            if d_gammainc_pair(a, mid)[0] < p:
                lo = mid
            else:
                hi = mid
        x = (lo + hi) / Decimal(2)
        lga = base.d_lgamma(a)
        eps = Decimal(1).scaleb(-105)
        for _ in range(40):
            fx = d_gammainc_pair(a, x)[0]
            err = fx - p
            if err < 0:
                lo = max(lo, x)
            else:
                hi = min(hi, x)
            df = ((a - Decimal(1)) * x.ln() - x - lga).exp()
            cand = x - err / df if df > 0 else (lo + hi) / Decimal(2)
            if cand <= lo or cand >= hi:
                cand = (lo + hi) / Decimal(2)
            step = abs(cand - x)
            x = cand
            if step <= eps * max(Decimal("1e-300"), abs(x)):
                break
        return x


def d_lambert_w0(z: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if z == 0:
            return Decimal(0)
        if z > Decimal(10):
            l1 = z.ln()
            l2 = l1.ln()
            w = l1 - l2 + l2 / l1
            eps = Decimal(1).scaleb(-110)
            for _ in range(30):
                f = w.ln() + w - l1
                fp = Decimal(1) / w + Decimal(1)
                step = f / fp
                w -= step
                if abs(step) <= eps * abs(w):
                    break
            return w
        if z < Decimal("-0.35"):
            p = (Decimal(2) * (E_CONST * z + Decimal(1))).sqrt()
            w = Decimal(-1) + p - p * p / Decimal(3)
        else:
            w = Decimal(str(math.log1p(float(z)) if float(z) > -0.5 else -0.5))
        eps = Decimal(1).scaleb(-110)
        for _ in range(40):
            ew = w.exp()
            f = w * ew - z
            fp = ew * (w + Decimal(1))
            step = f / fp
            w -= step
            if abs(step) <= eps * max(Decimal("1e-300"), abs(w)):
                break
        return w


def d_lambert_wm1(z: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if z < Decimal("-0.35"):
            p = -(Decimal(2) * (E_CONST * z + Decimal(1))).sqrt()
            w = Decimal(-1) + p - p * p / Decimal(3)
            eps = Decimal(1).scaleb(-110)
            for _ in range(40):
                ew = w.exp()
                f = w * ew - z
                fp = ew * (w + Decimal(1))
                step = f / fp
                w -= step
                if abs(step) <= eps * abs(w):
                    break
            return w
        ln_nz = (-z).ln()
        l2 = (-ln_nz).ln()
        w = ln_nz - l2 + l2 / ln_nz
        eps = Decimal(1).scaleb(-110)
        for _ in range(30):
            f = (-w).ln() + w - ln_nz
            fp = Decimal(1) / w + Decimal(1)
            step = f / fp
            w -= step
            if abs(step) <= eps * abs(w):
                break
        return w


def d_ellipk_ellipe(m: Decimal) -> tuple[Decimal, Decimal]:
    """Exact AGM + Gauss-Landen series for (K(m), E(m)) at 140 digits (independent of Carlson RD)."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if m == 0:
            return HALF_PI, HALF_PI
        if m < 0:
            om = Decimal(1) - m
            mp = (-m) / om
            kp, ep = d_ellipk_ellipe(mp)
            sq = om.sqrt()
            return kp / sq, sq * ep
        a = Decimal(1)
        b = (Decimal(1) - m).sqrt()
        c_sum = m / Decimal(2)
        pow2 = Decimal("0.5")
        eps = Decimal(1).scaleb(-(PREC + 4))
        for _ in range(30):
            c = (a - b) / Decimal(2)
            a_next = (a + b) / Decimal(2)
            b_next = (a * b).sqrt()
            pow2 *= Decimal(2)
            c_sum += pow2 * c * c
            a, b = a_next, b_next
            if abs(c) < eps:
                break
        k_val = HALF_PI / a
        e_val = k_val * (Decimal(1) - c_sum)
        return k_val, e_val


def d_carlson_rf(x: Decimal, y: Decimal, z: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        eps = Decimal(1).scaleb(-110)
        for _ in range(250):
            sx, sy, sz = x.sqrt(), y.sqrt(), z.sqrt()
            lam = sx * sy + sy * sz + sz * sx
            x = (x + lam) / Decimal(4)
            y = (y + lam) / Decimal(4)
            z = (z + lam) / Decimal(4)
            a = (x + y + z) / Decimal(3)
            if max(abs(a - x), abs(a - y), abs(a - z)) < eps * a:
                break
        return Decimal(1) / ((x + y + z) / Decimal(3)).sqrt()


def d_carlson_rd(x: Decimal, y: Decimal, z: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        s = Decimal(0)
        fac = Decimal(1)
        eps = Decimal(1).scaleb(-110)
        for _ in range(250):
            sx, sy, sz = x.sqrt(), y.sqrt(), z.sqrt()
            lam = sx * sy + sy * sz + sz * sx
            s += fac / (sz * (z + lam))
            fac /= Decimal(4)
            x = (x + lam) / Decimal(4)
            y = (y + lam) / Decimal(4)
            z = (z + lam) / Decimal(4)
            a = (x + y + Decimal(3) * z) / Decimal(5)
            if max(abs(a - x), abs(a - y), abs(a - z)) < eps * a:
                break
        a = (x + y + Decimal(3) * z) / Decimal(5)
        return Decimal(3) * s + fac / (a * a.sqrt())


def d_carlson_rc(x: Decimal, y: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if y > 0:
            if x == y:
                return Decimal(1) / x.sqrt()
            if x < y:
                d = (y - x).sqrt()
                return HALF_PI / d if x == 0 else base.d_atan(d / x.sqrt()) / d
            d = (x - y).sqrt()
            r = d / x.sqrt()
            return ((Decimal(1) + r) / (Decimal(1) - r)).ln() / (Decimal(2) * d)
        return (x / (x - y)).sqrt() * d_carlson_rc(x - y, -y)


def d_carlson_rj(x: Decimal, y: Decimal, z: Decimal, p: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        if p < 0:
            a, b, c = sorted([x, y, z])
            q = -p
            gamma = b + (c - b) * (b - a) / (b + q)
            return (
                (gamma - b) * d_carlson_rj(a, b, c, gamma)
                - Decimal(3) * d_carlson_rf(a, b, c)
                + Decimal(3) * d_carlson_rc(a * c / b, -q * gamma / b)
            ) / (b + q)
        s = Decimal(0)
        fac = Decimal(1)
        delta = (p - x) * (p - y) * (p - z)
        eps = Decimal(1).scaleb(-110)
        for _ in range(250):
            sx, sy, sz, sp = x.sqrt(), y.sqrt(), z.sqrt(), p.sqrt()
            d = (sp + sx) * (sp + sy) * (sp + sz)
            e = (fac**3) * delta / (d * d)
            s += (fac / d) * d_carlson_rc(Decimal(1), Decimal(1) + e)
            lam = sx * sy + sy * sz + sz * sx
            x = (x + lam) / Decimal(4)
            y = (y + lam) / Decimal(4)
            z = (z + lam) / Decimal(4)
            p = (p + lam) / Decimal(4)
            fac /= Decimal(4)
            a = (x + y + z + Decimal(2) * p) / Decimal(5)
            if max(abs(a - x), abs(a - y), abs(a - z), abs(a - p)) < eps * a:
                break
        a = (x + y + z + Decimal(2) * p) / Decimal(5)
        return Decimal(6) * s + fac / (a * a.sqrt())


def emit_special_tier2(path: Path) -> int:
    fmt = lambda b: f"{b:016x}"
    f2d = lambda x: base.float_bits_to_exact_decimal(base.f64_to_bits(x), True)
    rows = [
        "# Generated by scripts/generate_tier2_oracles.py (140-digit exact Decimal -> IEEE-754 RNE)",
        "# func\tn_int\targ0_hex\targ1_hex\targ2_hex\targ3_hex\texpected_rne_hex",
    ]

    def add(func: str, n: int, args: list[float], val: Decimal) -> None:
        padded = [base.f64_to_bits(a) for a in args] + [0] * (4 - len(args))
        rne, _, _ = base.decimal_to_ieee_bits(val, True)
        rows.append(
            f"{func}\t{n}\t{fmt(padded[0])}\t{fmt(padded[1])}\t{fmt(padded[2])}\t{fmt(padded[3])}\t{fmt(rne)}"
        )

    bessel_xs = [1e-6, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 21.5, 22.5, 35.0, 60.0]
    for x in bessel_xs:
        dx = f2d(x)
        add("j0", 0, [x], d_jn(0, dx))
        add("j1", 0, [x], d_jn(1, dx))
        y0, y1 = d_y0_y1(dx)
        add("y0", 0, [x], y0)
        add("y1", 0, [x], y1)

    for n, x in [(2, 0.5), (5, 1.0), (5, 10.0), (10, 5.0), (15, 20.0), (-3, 4.0), (20, 2.0)]:
        dx = f2d(x)
        add("jn", n, [x], d_jn(n, dx))
        add("yn", n, [x], d_yn(n, dx))

    mod_xs = [1e-6, 0.1, 0.5, 1.0, 1.9, 2.1, 5.0, 10.0, 24.5, 25.5, 50.0]
    for x in mod_xs:
        dx = f2d(x)
        with localcontext() as ctx:
            ctx.prec = PREC + 20
            emx = (-dx).exp()
            epx = dx.exp()
            i0 = d_in(0, dx)
            i1 = d_in(1, dx)
            k0, k1 = d_k0_k1(dx)
            add("i0", 0, [x], i0)
            add("i1", 0, [x], i1)
            add("i0e", 0, [x], i0 * emx)
            add("i1e", 0, [x], i1 * emx)
            add("k0", 0, [x], k0)
            add("k1", 0, [x], k1)
            add("k0e", 0, [x], k0 * epx)
            add("k1e", 0, [x], k1 * epx)

    for n, x in [(2, 0.5), (5, 1.0), (5, 10.0), (10, 3.0), (-4, 2.5), (12, 15.0)]:
        dx = f2d(x)
        add("i_n", n, [x], d_in(n, dx))
        add("kn", n, [x], d_kn(n, dx))

    for x in [-10.5, -3.25, -0.5, 0.01, 0.5, 1.0, 1.461632, 2.0, 5.5, 20.0, 100.0]:
        dx = f2d(x)
        add("digamma", 0, [x], d_digamma(dx))
        add("trigamma", 0, [x], d_trigamma(dx))

    for a, x in [
        (0.5, 0.2),
        (0.5, 3.0),
        (1.0, 2.0),
        (2.5, 1.0),
        (2.5, 6.0),
        (10.0, 8.0),
        (10.0, 15.0),
        (50.0, 45.0),
        (50.0, 60.0),
    ]:
        p, q = d_gammainc_pair(f2d(a), f2d(x))
        add("gammainc", 0, [a, x], p)
        add("gammaincc", 0, [a, x], q)

    for a, b, x in [
        (0.5, 0.5, 0.25),
        (0.5, 0.5, 0.75),
        (2.0, 3.0, 0.4),
        (5.0, 2.0, 0.8),
        (10.0, 15.0, 0.35),
        (0.25, 4.5, 0.05),
        (20.0, 30.0, 0.45),
    ]:
        add("betainc", 0, [a, b, x], d_betainc(f2d(a), f2d(b), f2d(x)))

    for a, b, p in [
        (0.5, 0.5, 0.25),
        (2.0, 3.0, 0.1),
        (2.0, 3.0, 0.9),
        (5.0, 2.0, 0.5),
        (10.0, 15.0, 0.025),
        (10.0, 15.0, 0.975),
        (0.5, 5.0, 0.01),
    ]:
        add("betaincinv", 0, [a, b, p], d_betaincinv(f2d(a), f2d(b), f2d(p)))

    for z in [-0.3678, -0.35, -0.1, -1e-8, 1e-8, 0.5, 1.0, math.e, 10.0, 1e6, 1e150]:
        add("lambert_w0", 0, [z], d_lambert_w0(f2d(z)))

    for z in [-0.3678, -0.35, -0.2, -0.05, -1e-6, -1e-50, -1e-200]:
        add("lambert_wm1", 0, [z], d_lambert_wm1(f2d(z)))

    for x, y, z in [(0.0, 1.0, 2.0), (1.0, 2.0, 3.0), (0.25, 0.5, 4.0), (2.0, 3.0, 4.0)]:
        add("carlson_rf", 0, [x, y, z], d_carlson_rf(f2d(x), f2d(y), f2d(z)))
        add("carlson_rd", 0, [x, y, z], d_carlson_rd(f2d(x), f2d(y), f2d(z)))

    for x, y, z, p in [
        (0.0, 1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0, 4.0),
        (1.0, 2.0, 4.0, -3.0),
        (0.0, 2.0, 4.0, -3.0),
    ]:
        add("carlson_rj", 0, [x, y, z, p], d_carlson_rj(f2d(x), f2d(y), f2d(z), f2d(p)))

    for m in [-10.0, -1.0, -0.25, 0.0, 0.1, 0.5, 0.9, 0.999, 0.999999]:
        kv, ev = d_ellipk_ellipe(f2d(m))
        add("ellipk", 0, [m], kv)
        add("ellipe", 0, [m], ev)

    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 2


def emit_stats_oracle(path: Path) -> int:
    fmt = lambda b: f"{b:016x}"
    f2d = lambda x: base.float_bits_to_exact_decimal(base.f64_to_bits(x), True)
    rows = [
        "# Generated by scripts/generate_tier2_oracles.py (140-digit exact Decimal -> IEEE-754 RNE)",
        "# dist\top\tp0_hex\tp1_hex\tx_hex\texpected_rne_hex",
    ]

    def add(dist: str, op: str, p0: float, p1: float, x: float, val: Decimal) -> None:
        rne, _, _ = base.decimal_to_ieee_bits(val, True)
        rows.append(
            f"{dist}\t{op}\t{fmt(base.f64_to_bits(p0))}\t{fmt(base.f64_to_bits(p1))}\t{fmt(base.f64_to_bits(x))}\t{fmt(rne)}"
        )

    with localcontext() as ctx:
        ctx.prec = PREC + 20

        # Normal(mu, sigma)
        for mu, sig in [(0.0, 1.0), (-2.5, 3.0)]:
            dmu, dsig = f2d(mu), f2d(sig)
            for x in [-5.0, -1.0, 0.0, 2.5, 7.0]:
                dx = f2d(x)
                z = (dx - dmu) / dsig
                pdf = (-(z * z) / Decimal(2)).exp() / (dsig * TWO_PI.sqrt())
                add("normal", "pdf", mu, sig, x, pdf)
                add("normal", "cdf", mu, sig, x, base.d_normal_cdf(z))
                add("normal", "sf", mu, sig, x, base.d_normal_cdf(-z))
            for p in [0.001, 0.025, 0.5, 0.975, 0.999]:
                add("normal", "quantile", mu, sig, p, dmu + dsig * base.d_normal_inv_cdf(f2d(p)))

        # StudentT(df)
        for df in [1.0, 2.0, 5.0, 10.0, 30.0]:
            ddf = f2d(df)
            half_df = ddf / Decimal(2)
            for x in [-3.0, -0.5, 0.0, 1.5, 4.0]:
                dx = f2d(x)
                pdf = (
                    -(base.d_ln_beta(half_df, Decimal("0.5")))
                    - Decimal("0.5") * ddf.ln()
                    - (ddf + Decimal(1)) / Decimal(2) * (Decimal(1) + dx * dx / ddf).ln()
                ).exp()
                xb = ddf / (ddf + dx * dx)
                tail = Decimal("0.5") * d_betainc(half_df, Decimal("0.5"), xb)
                cdf = (Decimal(1) - tail) if dx > 0 else (Decimal("0.5") if dx == 0 else tail)
                sf = tail if dx > 0 else (Decimal("0.5") if dx == 0 else Decimal(1) - tail)
                add("student_t", "pdf", df, 0.0, x, pdf)
                add("student_t", "cdf", df, 0.0, x, cdf)
                add("student_t", "sf", df, 0.0, x, sf)
            for p in [0.005, 0.025, 0.5, 0.975, 0.995]:
                dp = f2d(p)
                if dp == Decimal("0.5"):
                    q = Decimal(0)
                else:
                    tp = dp if dp < Decimal("0.5") else Decimal(1) - dp
                    xb = d_betaincinv(half_df, Decimal("0.5"), Decimal(2) * tp)
                    mag = (ddf * (Decimal(1) - xb) / xb).sqrt()
                    q = -mag if dp < Decimal("0.5") else mag
                add("student_t", "quantile", df, 0.0, p, q)

        # ChiSquared(df)
        for df in [1.0, 2.0, 5.0, 20.0]:
            ddf = f2d(df)
            hk = ddf / Decimal(2)
            for x in [0.5, 2.0, 10.0, 25.0]:
                dx = f2d(x)
                pdf = ((hk - Decimal(1)) * dx.ln() - dx / Decimal(2) - hk * LN2 - base.d_lgamma(hk)).exp()
                cdf, sf = d_gammainc_pair(hk, dx / Decimal(2))
                add("chi_squared", "pdf", df, 0.0, x, pdf)
                add("chi_squared", "cdf", df, 0.0, x, cdf)
                add("chi_squared", "sf", df, 0.0, x, sf)
            for p in [0.01, 0.05, 0.5, 0.95, 0.99]:
                q = Decimal(2) * d_gammaincinv(hk, f2d(p))
                add("chi_squared", "quantile", df, 0.0, p, q)

        # FDist(d1, d2)
        for d1, d2 in [(2.0, 5.0), (5.0, 10.0), (12.0, 20.0)]:
            dd1, dd2 = f2d(d1), f2d(d2)
            h1, h2 = dd1 / Decimal(2), dd2 / Decimal(2)
            for x in [0.25, 1.0, 3.5]:
                dx = f2d(x)
                pdf = (
                    h1 * dd1.ln()
                    + h2 * dd2.ln()
                    + (h1 - Decimal(1)) * dx.ln()
                    - (h1 + h2) * (dd1 * dx + dd2).ln()
                    - base.d_ln_beta(h1, h2)
                ).exp()
                y = (dd1 * dx) / (dd1 * dx + dd2)
                cdf = d_betainc(h1, h2, y)
                sf = d_betainc(h2, h1, dd2 / (dd1 * dx + dd2))
                add("f_dist", "pdf", d1, d2, x, pdf)
                add("f_dist", "cdf", d1, d2, x, cdf)
                add("f_dist", "sf", d1, d2, x, sf)
            for p in [0.05, 0.5, 0.95, 0.99]:
                y = d_betaincinv(h1, h2, f2d(p))
                q = (dd2 * y) / (dd1 * (Decimal(1) - y))
                add("f_dist", "quantile", d1, d2, p, q)

        # LogNormal(mu, sigma), Exponential(rate), Weibull(shape, scale)
        for x in [0.2, 1.0, 5.0]:
            dx = f2d(x)
            dmu, dsig = f2d(0.5), f2d(0.75)
            z = (dx.ln() - dmu) / dsig
            add("log_normal", "cdf", 0.5, 0.75, x, base.d_normal_cdf(z))
            add("log_normal", "sf", 0.5, 0.75, x, base.d_normal_cdf(-z))

            dr = f2d(1.5)
            add("exponential", "cdf", 1.5, 0.0, x, Decimal(1) - (-dr * dx).exp())
            add("exponential", "sf", 1.5, 0.0, x, (-dr * dx).exp())

            dk, dl = f2d(2.5), f2d(1.8)
            u_pow = (dx / dl) ** dk if dk == Decimal(2) else (dk * (dx / dl).ln()).exp()
            add("weibull", "cdf", 2.5, 1.8, x, Decimal(1) - (-u_pow).exp())
            add("weibull", "sf", 2.5, 1.8, x, (-u_pow).exp())

    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows) - 2


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n1 = emit_special_tier2(OUT_DIR / "special_tier2_f64.tsv")
    n2 = emit_stats_oracle(OUT_DIR / "stats_f64.tsv")
    print(f"wrote special_tier2_f64.tsv: {n1} vectors ({(OUT_DIR / 'special_tier2_f64.tsv').stat().st_size} bytes)")
    print(f"wrote stats_f64.tsv: {n2} vectors ({(OUT_DIR / 'stats_f64.tsv').stat().st_size} bytes)")


if __name__ == "__main__":
    main()
