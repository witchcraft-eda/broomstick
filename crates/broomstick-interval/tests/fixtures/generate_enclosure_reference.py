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
print('Wrote exact arithmetic and bounded high-precision trig fixtures.')
