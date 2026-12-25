"""Independent containment oracle: Python Fraction and directed Decimal.

Basic operations and roots use exact rationals and binary search over IEEE
encodings, independent of the kernel's quotient/significand algorithm. Trig
uses 1200-digit Decimal interval operations, pi=4(atan(1/2)+atan(1/3)) with
alternating-series tails, and a Taylor polynomial with a rationally checked
Lagrange remainder. Every reference result has a bound, not just extra digits.
Only Python's standard library is required. Output is deterministic.
"""
from decimal import Decimal as D, Context, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from pathlib import Path
import math
import random
import struct

ROOT = Path(__file__).parent
RNG = random.Random(502026)

def value(bits, precision):
    return struct.unpack('!f' if precision == 32 else '!d', bits.to_bytes(precision // 8, 'big'))[0]

def rounded_positive(x, precision, square=False):
    infinity = 0x7f800000 if precision == 32 else 0x7ff0000000000000
    low, high = 0, infinity
    while low + 1 < high:
        mid = (low + high) // 2
        v = F(value(mid, precision))
        if (v*v if square else v) <= x:
            low = mid
        else:
            high = mid
    v = F(value(low, precision))
    return low, low if (v*v if square else v) == x else high

def rounded(x, precision):
    sign = 1 << (precision-1)
    if x == 0:
        return sign, 0
    if x > 0:
        return canonical(*rounded_positive(x, precision),precision)
    low, high = rounded_positive(-x, precision)
    return canonical(high | sign, low | sign,precision)

def canonical(low,high,precision):
    sign=1 << (precision-1)
    return (sign if low & (sign-1)==0 else low,0 if high & (sign-1)==0 else high)

rows = ['# precision op a_bits b_bits lower_bits upper_bits', '# Exact Fraction results; directed endpoints found by exhaustive-order binary search.', '# Midpoint results use lower_bits: the exact average rounded downward once.']
for precision in [32, 64]:
    fraction = 23 if precision == 32 else 52
    inf = 0x7f800000 if precision == 32 else 0x7ff0000000000000
    sign = 1 << (precision-1)
    special = [0,1,2,3,(1 << fraction)-1,1 << fraction,(1 << fraction)+1, inf-1,inf-2]
    special += [(127 if precision == 32 else 1023) << fraction]
    pairs = [(a,b) for a in special for b in special]
    bias=127 if precision==32 else 1023
    for exponent in [1,2,bias,bias+1,2*bias]:
        for gap in [0,1,fraction-1,fraction,fraction+1,63,64,65,128]:
            if exponent-gap>=1:
                pairs.append(((exponent << fraction) | ((1 << fraction)-1),((exponent-gap) << fraction) | 1))
    pairs += [(RNG.randrange(inf),RNG.randrange(inf)) for _ in range(160)]
    for a,b in pairs:
        a |= sign if RNG.randrange(2) else 0
        b |= sign if RNG.randrange(2) else 0
        x,y = F(value(a,precision)),F(value(b,precision))
        for op,z in [('add',x+y),('sub',x-y),('mul',x*y),('midpoint',(x+y)/2)] + ([('div',x/y)] if y else []):
            lo,hi = rounded(z,precision)
            rows.append(f'{precision} {op} {a:x} {b:x} {lo:x} {hi:x}')
        if x >= 0:
            lo,hi = rounded_positive(x,precision,True)
            lo,hi = canonical(lo,hi,precision)
            rows.append(f'{precision} sqrt {a:x} 0 {lo:x} {hi:x}')
ROOT.joinpath('enclosure_reference.txt').write_text('\n'.join(rows)+'\n')



DOWN = Context(prec=1200,rounding=ROUND_FLOOR)
UP = Context(prec=1200,rounding=ROUND_CEILING)
def point(x): return (D(x),D(x))
def add(a,b): return (DOWN.add(a[0],b[0]),UP.add(a[1],b[1]))
def neg(a): return (a[1].copy_negate(),a[0].copy_negate())
def sub(a,b): return add(a,neg(b))
def mul(a,b):
    return (min(DOWN.multiply(x,y) for x in a for y in b),max(UP.multiply(x,y) for x in a for y in b))
def div(a,b):
    assert b[0]>0
    return (min(DOWN.divide(x,y) for x in a for y in b),max(UP.divide(x,y) for x in a for y in b))
def atan_inverse(q):
    x = div(point(1),point(q))
    x2 = mul(x,x)
    power = x
    total = point(0)
    for j in range(900):
        term = div(power,point(2*j+1))
        total = add(total,term if j%2==0 else neg(term))
        power = mul(power,x2)
    tail = div(power,point(1801))[1]
    return (total[0],UP.add(total[1],tail))
PI = mul(point(4),add(atan_inverse(2),atan_inverse(3)))
assert PI[1]-PI[0] < D('1e-440')
ROOT.joinpath('enclosure_pi_reference.txt').write_text('# Directed Decimal pi bounds; independent identity, alternating tails.\n'+str(PI[0])+'\n'+str(PI[1])+'\n')
# With |x|<=13, 319th-order Lagrange error is below 10^-280.
assert F(13)**319/F(math.factorial(319)) < F(1,10**280)
def trig(x,cosine):
    if x == 0:
        return point(1 if cosine else 0)
    period = mul(point(2),PI)
    quotient = DOWN.divide(x,period[0])
    turns = int(quotient.to_integral_value(rounding=ROUND_FLOOR))
    reduced = sub(point(x),mul(point(turns),period))
    assert reduced[0] > -1 and reduced[1] < 7
    power = point(1) if cosine else reduced
    total = power
    x2 = mul(reduced,reduced)
    for j in range(1,160):
        denominator = (2*j-1)*(2*j) if cosine else (2*j)*(2*j+1)
        power = neg(div(mul(power,x2),point(denominator)))
        total = add(total,power)
    magnitude=max(reduced[0].copy_abs(),reduced[1].copy_abs())
    power=point(1)
    base=(magnitude,magnitude)
    exponent=319
    while exponent:
        if exponent & 1: power=mul(power,base)
        base=mul(base,base)
        exponent >>= 1
    tail=div(power,point(math.factorial(319)))[1]
    total = add(total,(tail.copy_negate(),tail))
    return max(total[0],D(-1)),min(total[1],D(1))
rows = ['# precision op input_bits reference_lower_bits reference_upper_bits', '# 1200-digit directed Decimal intervals with proven series remainders.']
for precision in [32,64]:
    inf = 0x7f800000 if precision==32 else 0x7ff0000000000000
    inputs = [1,inf-1]
    for x in [0.,0.1,-0.1,1.,-1.,math.pi/2,math.pi,2*math.pi,1e20,-1e20]:
        inputs.append(int.from_bytes(struct.pack('!f' if precision==32 else '!d',x),'big'))
    for bits in inputs:
        x = D.from_float(value(bits,precision))
        for op,cosine in [('sin',False),('cos',True)]:
            lo,hi = trig(x,cosine)
            lower = rounded(F(lo),precision)[0]
            upper = rounded(F(hi),precision)[1]
            rows.append(f'{precision} {op} {bits:x} {lower:x} {upper:x}')
ROOT.joinpath('enclosure_trig_reference.txt').write_text('\n'.join(rows)+'\n')

def sqrt_iv(a):
    assert a[0] >= 0
    return (DOWN.sqrt(a[0]), UP.sqrt(a[1]))

def ln2_iv():
    inv3 = div(point(1), point(3))
    inv9 = div(point(1), point(9))
    power = inv3
    total = point(0)
    for j in range(500):
        total = add(total, div(power, point(2 * j + 1)))
        power = mul(power, inv9)
    # Positive geometric tail bounded by (9 / 8) * first omitted term.
    tail = mul(div(point(9), point(8)), div(power, point(1001)))[1]
    return mul(point(2), (total[0], UP.add(total[1], tail)))

LN2 = ln2_iv()
assert LN2[1] - LN2[0] < D('1e-440')

def exp_ref_frac(x_dec):
    if x_dec == 0:
        return F(1), F(1)
    k = int(round(float(x_dec) / math.log(2)))
    r = sub(point(x_dec), mul(point(k), LN2))
    assert r[0] > D('-0.4') and r[1] < D('0.4')
    power = point(1)
    total = point(1)
    for j in range(1, 201):
        power = div(mul(power, r), point(j))
        total = add(total, power)
    # Lagrange remainder for |r| < 0.4 after degree 200: 2 * 0.4^201 / 201! < 1e-450.
    tail = D('1e-440')
    assert F(2) * (F(2, 5) ** 201) / F(math.factorial(201)) < F(1, 10 ** 440)
    lo_dec, hi_dec = add(total, (tail.copy_negate(), tail))
    scale = F(1 << k) if k >= 0 else F(1, 1 << (-k))
    return F(lo_dec) * scale, F(hi_dec) * scale

def ln_ref_frac(val):
    assert val > 0.0
    if val == 1.0:
        return F(0), F(0)
    m, e = math.frexp(val)
    if m < 0.7071067811865476:
        m *= 2.0
        e -= 1
    m_iv = point(D.from_float(m))
    t = div(sub(m_iv, point(1)), add(m_iv, point(1)))
    assert t[0] > D('-0.18') and t[1] < D('0.18')
    t2 = mul(t, t)
    power = t
    total = t
    for j in range(1, 300):
        power = mul(power, t2)
        total = add(total, div(power, point(2 * j + 1)))
    # Remainder bounded by |t|^601 / (601 * (1 - t^2)) < 0.18^601 / 500 < 1e-440.
    assert (F(9, 50) ** 601) / F(500) < F(1, 10 ** 440)
    tail = D('1e-440')
    ln_m = mul(point(2), add(total, (tail.copy_negate(), tail)))
    lo_dec, hi_dec = add(ln_m, mul(point(e), LN2))
    return F(lo_dec), F(hi_dec)

def tan_ref_frac(x_dec):
    s = trig(x_dec, False)
    c = trig(x_dec, True)
    if c[0] > 0:
        lo_dec, hi_dec = div(s, c)
    else:
        assert c[1] < 0
        lo_dec, hi_dec = neg(div(s, neg(c)))
    return F(lo_dec), F(hi_dec)

def atan_unit_ref(u_iv):
    # Independent half-angle reduction: atan(u) = 2 * atan(u / (1 + sqrt(1 + u^2))).
    def half_angle(w):
        return div(w, add(point(1), sqrt_iv(add(point(1), mul(w, w)))))

    v = half_angle(half_angle(u_iv))
    assert v[0] >= 0 and v[1] < D('0.2')
    v2 = mul(v, v)
    power = v
    total = point(0)
    for j in range(321):
        term = div(power, point(2 * j + 1))
        total = add(total, term if j % 2 == 0 else neg(term))
        power = mul(power, v2)
    tail = div(power, point(643))[1]
    assert tail < D('1e-440')
    return mul(point(4), add(total, (tail.copy_negate(), tail)))

def atan_ref_frac(x_dec):
    if x_dec == 0:
        return F(0), F(0)
    if x_dec < 0:
        lo, hi = atan_ref_frac(x_dec.copy_negate())
        return -hi, -lo
    if x_dec <= 1:
        lo_dec, hi_dec = atan_unit_ref(point(x_dec))
    else:
        half_pi = div(PI, point(2))
        lo_dec, hi_dec = sub(half_pi, atan_unit_ref(div(point(1), point(x_dec))))
    return F(lo_dec), F(hi_dec)

assert abs(atan_ref_frac(D(1))[0] - F(PI[0]) / 4) < F(1, 10 ** 400)

elem_rows = [
    '# precision op input_bits reference_lower_bits reference_upper_bits',
    '# 1200-digit directed Decimal intervals with proven series remainders for certified elementary functions.',
]
for precision in [32, 64]:
    inf = 0x7f800000 if precision == 32 else 0x7ff0000000000000
    pack_fmt = '!f' if precision == 32 else '!d'
    to_bits = lambda v: int.from_bytes(struct.pack(pack_fmt, v), 'big')

    exp_inputs = [1, to_bits(-1e-6), to_bits(1e-6), to_bits(0.0), to_bits(0.5), to_bits(-0.5), to_bits(1.0), to_bits(-1.0), to_bits(10.0), to_bits(-10.0)]
    exp_inputs += [to_bits(80.0), to_bits(-80.0)] if precision == 32 else [to_bits(700.0), to_bits(-700.0)]
    for bits in exp_inputs:
        lo_f, hi_f = exp_ref_frac(D.from_float(value(bits, precision)))
        elem_rows.append(f'{precision} exp {bits:x} {rounded(lo_f, precision)[0]:x} {rounded(hi_f, precision)[1]:x}')

    ln_inputs = [1, to_bits(1e-20), to_bits(0.5), to_bits(1.0 - 1e-5), to_bits(1.0), to_bits(1.0 + 1e-5), to_bits(2.0), to_bits(10.0), to_bits(1e20), inf - 1]
    for bits in ln_inputs:
        lo_f, hi_f = ln_ref_frac(value(bits, precision))
        elem_rows.append(f'{precision} ln {bits:x} {rounded(lo_f, precision)[0]:x} {rounded(hi_f, precision)[1]:x}')

    tan_inputs = [1, to_bits(0.0), to_bits(1e-6), to_bits(-1e-6), to_bits(0.25), to_bits(-0.25), to_bits(1.0), to_bits(-1.0), to_bits(1.5), to_bits(-1.5), to_bits(3.0), to_bits(10.0)]
    for bits in tan_inputs:
        lo_f, hi_f = tan_ref_frac(D.from_float(value(bits, precision)))
        elem_rows.append(f'{precision} tan {bits:x} {rounded(lo_f, precision)[0]:x} {rounded(hi_f, precision)[1]:x}')

    atan_inputs = [1, to_bits(0.0), to_bits(1e-6), to_bits(-1e-6), to_bits(0.2), to_bits(-0.2), to_bits(0.5), to_bits(-0.5), to_bits(0.9), to_bits(1.0), to_bits(-1.0), to_bits(2.0), to_bits(-2.0), to_bits(1e10), inf - 1]
    for bits in atan_inputs:
        lo_f, hi_f = atan_ref_frac(D.from_float(value(bits, precision)))
        elem_rows.append(f'{precision} atan {bits:x} {rounded(lo_f, precision)[0]:x} {rounded(hi_f, precision)[1]:x}')

    # Additional certified elementary functions: exp2, log2, log10, sinh, cosh, tanh, asin, acos.
    exp2_inputs = [to_bits(-10.5), to_bits(-1.0), to_bits(-0.25), to_bits(0.0), to_bits(0.5), to_bits(3.0), to_bits(10.25)]
    for bits in exp2_inputs:
        x_dec = D.from_float(value(bits, precision))
        if x_dec == int(x_dec):
            k = int(x_dec)
            lo_f = hi_f = F(1 << k) if k >= 0 else F(1, 1 << (-k))
        else:
            x_ln2 = mul(point(x_dec), LN2)
            lo_f = exp_ref_frac(x_ln2[0])[0]
            hi_f = exp_ref_frac(x_ln2[1])[1]
        elem_rows.append(f'{precision} exp2 {bits:x} {rounded(lo_f, precision)[0]:x} {rounded(hi_f, precision)[1]:x}')

    ln10_lo_f, ln10_hi_f = ln_ref_frac(10.0)
    ln2_lo_f, ln2_hi_f = F(LN2[0]), F(LN2[1])
    for bits in [1, to_bits(0.25), to_bits(0.5), to_bits(1.0), to_bits(2.0), to_bits(3.0), to_bits(10.0), to_bits(100.0)]:
        v = value(bits, precision)
        m, e = math.frexp(v)
        lo_ln, hi_ln = ln_ref_frac(v)
        if m == 0.5:
            l2_lo = l2_hi = F(e - 1)
        else:
            l2_lo = lo_ln / ln2_lo_f if lo_ln < 0 else lo_ln / ln2_hi_f
            l2_hi = hi_ln / ln2_hi_f if hi_ln < 0 else hi_ln / ln2_lo_f
        if v == 1.0:
            l10_lo = l10_hi = F(0)
        elif v == 10.0:
            l10_lo = l10_hi = F(1)
        elif v == 100.0:
            l10_lo = l10_hi = F(2)
        else:
            l10_lo = lo_ln / ln10_lo_f if lo_ln < 0 else lo_ln / ln10_hi_f
            l10_hi = hi_ln / ln10_hi_f if hi_ln < 0 else hi_ln / ln10_lo_f
        elem_rows.append(f'{precision} log2 {bits:x} {rounded(l2_lo, precision)[0]:x} {rounded(l2_hi, precision)[1]:x}')
        elem_rows.append(f'{precision} log10 {bits:x} {rounded(l10_lo, precision)[0]:x} {rounded(l10_hi, precision)[1]:x}')

    for bits in [1, to_bits(0.0), to_bits(-1e-6), to_bits(1e-6), to_bits(-0.5), to_bits(0.5), to_bits(-2.0), to_bits(2.0), to_bits(10.0), to_bits(-10.0)]:
        x_dec = D.from_float(value(bits, precision))
        if x_dec == 0:
            sh_lo = sh_hi = th_lo = th_hi = F(0)
            ch_lo = ch_hi = F(1)
        elif x_dec.copy_abs() < D('1e-20'):
            u = F(x_dec.copy_abs())
            u2 = u * u
            u3 = u2 * u
            sh_lo, sh_hi = u + u3 / 6, u + u3 / 5
            ch_lo, ch_hi = F(1) + u2 / 2, F(1) + u2 / 2 + u2 * u2 / 20
            th_lo, th_hi = u - u3 / 3, u - u3 / 4
            if x_dec < 0:
                sh_lo, sh_hi = -sh_hi, -sh_lo
                th_lo, th_hi = -th_hi, -th_lo
        else:
            e_lo, e_hi = exp_ref_frac(x_dec)
            sh_lo = (e_lo - F(1) / e_lo) / 2
            sh_hi = (e_hi - F(1) / e_hi) / 2
            ax_lo, ax_hi = exp_ref_frac(x_dec.copy_abs())
            ch_lo = (ax_lo + F(1) / ax_lo) / 2
            ch_hi = (ax_hi + F(1) / ax_hi) / 2
            two_x = UP.multiply(x_dec, D(2))
            assert two_x == DOWN.multiply(x_dec, D(2))
            e2_lo, e2_hi = exp_ref_frac(two_x)
            th_lo = (e2_lo - 1) / (e2_lo + 1)
            th_hi = (e2_hi - 1) / (e2_hi + 1)
        elem_rows.append(f'{precision} sinh {bits:x} {rounded(sh_lo, precision)[0]:x} {rounded(sh_hi, precision)[1]:x}')
        elem_rows.append(f'{precision} cosh {bits:x} {rounded(ch_lo, precision)[0]:x} {rounded(ch_hi, precision)[1]:x}')
        elem_rows.append(f'{precision} tanh {bits:x} {rounded(th_lo, precision)[0]:x} {rounded(th_hi, precision)[1]:x}')

    for bits in [1, to_bits(-1.0), to_bits(-0.9), to_bits(-0.5), to_bits(-1e-6), to_bits(0.0), to_bits(1e-6), to_bits(0.5), to_bits(0.9), to_bits(1.0)]:
        x_dec = D.from_float(value(bits, precision))
        if x_dec == 0:
            as_lo = as_hi = F(0)
            ac_lo, ac_hi = F(PI[0]) / 2, F(PI[1]) / 2
        elif x_dec == 1:
            as_lo, as_hi = F(PI[0]) / 2, F(PI[1]) / 2
            ac_lo = ac_hi = F(0)
        elif x_dec == -1:
            as_lo, as_hi = -F(PI[1]) / 2, -F(PI[0]) / 2
            ac_lo, ac_hi = F(PI[0]), F(PI[1])
        else:
            root = sqrt_iv(sub(point(1), mul(point(x_dec), point(x_dec))))
            ratio_as = div(point(x_dec), root)
            as_lo = atan_ref_frac(ratio_as[0])[0]
            as_hi = atan_ref_frac(ratio_as[1])[1]
            if x_dec > 0:
                ratio_ac = div(root, point(x_dec))
                ac_lo = atan_ref_frac(ratio_ac[0])[0]
                ac_hi = atan_ref_frac(ratio_ac[1])[1]
            else:
                ratio_ac = div(root, point(x_dec.copy_negate()))
                a_lo = atan_ref_frac(ratio_ac[0])[0]
                a_hi = atan_ref_frac(ratio_ac[1])[1]
                ac_lo = F(PI[0]) - a_hi
                ac_hi = F(PI[1]) - a_lo
        elem_rows.append(f'{precision} asin {bits:x} {rounded(as_lo, precision)[0]:x} {rounded(as_hi, precision)[1]:x}')
        elem_rows.append(f'{precision} acos {bits:x} {rounded(ac_lo, precision)[0]:x} {rounded(ac_hi, precision)[1]:x}')

ROOT.joinpath('enclosure_elem_reference.txt').write_text('\n'.join(elem_rows) + '\n')
print('Wrote exact arithmetic and bounded high-precision trig and elementary fixtures.')
