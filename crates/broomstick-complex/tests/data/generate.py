"""Generate reference data with Python and mpmath 1.3.0. Cargo tests need no Python."""

from pathlib import Path
from struct import pack, unpack

from mpmath import mp

mp.dps = 100
# All inputs are exactly representable in both precisions.
points = [(0.75, -1.25), (-0.5, 0.125), (1.5, 0.375), (-2.0, -0.75)]
methods = {
    name: getattr(mp, name)
    for name in (
        "sin", "cos", "tan", "asin", "acos", "atan",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "ln", "log10", "sqrt",
    )
}
methods.update(
    exp2=lambda z: 2**z,
    exp_m1=mp.expm1,
    ln_1p=mp.log1p,
    log2=lambda z: mp.log(z, 2),
    cbrt=lambda z: z ** (mp.mpf(1) / 3),
    recip=lambda z: 1 / z,
    powi=lambda z: z**-3,
    powf=lambda z: z**1.25,
    powc=lambda z: z ** mp.mpc(-0.75, 0.5),
)

cases = [(name, x, y) for x, y in points for name in methods]
for sign in [-1, 1]:
    small = sign * 2.0**-40
    for k in (25, 26, 55, 90, 127):
        cases.append(("exp2", 0.5, sign * 2.0**k))
    for name in ("asin", "acos", "acosh", "atanh", "sqrt", "ln"):
        cases.extend([(name, 1, small), (name, -2, small)])
    for name in ("atan", "asinh"):
        cases.extend([(name, small, 1), (name, small, -2)])
    for name in ("exp_m1", "ln_1p"):
        cases.extend([(name, 0, small), (name, small, 2.0**-30)])
    # x = y²/2 cancels the leading real terms in exp(x + iy) - 1.
    for k in (14, 27):
        cases.append(("exp_m1", 2.0**(-2*k - 1), sign * 2.0**-k))
    for name in ("sqrt", "ln", "cbrt", "recip"):
        cases.extend([(name, 2.0**100, sign * 2.0**99), (name, 2.0**-100, sign * 2.0**-99)])

with Path(__file__).with_name("elementary.txt").open("w", encoding="ascii", newline="\n") as out:
    for name, x, y in cases:
        value = methods[name](mp.mpc(x, y))
        print(name, x, y, mp.nstr(value.real, 25), mp.nstr(value.imag, 25), file=out)

# Large powers of inputs near the unit circle amplify rounding errors while
# remaining finite. Use the same exact binary inputs at both precisions.
u, v = unpack("ff", pack("ff", 0.6, 0.8))
powers = [
    (1, 2.0**-27, 2**30),
    (1, 2.0**-27, -(2**30)),
    (1, 2.0**-13, 2**30),
    (1, 2.0**-13, -(2**30)),
    (2.0**-27, -1, -(2**31)),
    (-1, 2.0**-27, 2**31 - 1),
    (u, v, 1024),
    (u, v, -1024),
    (-v, u, 2**30 - 1),
    (u, -v, -(2**30 - 1)),
    (1 + 2.0**-23, 0, 2**23),
    (0, 1 + 2.0**-23, -(2**23 + 1)),
    # Integral exponents beyond i32 are supplied through powf.
    (1, 2.0**-27, 2**31),
    (1, 2.0**-27, -(2**54)),
    (1, 2.0**-31, 2**64),
    (1, 2.0**-120, -(2**120)),
]
with Path(__file__).with_name("powi.txt").open("w", encoding="ascii", newline="\n") as out:
    for x, y, n in powers:
        value = mp.mpc(x, y) ** n
        print(x, y, n, mp.nstr(value.real, 25), mp.nstr(value.imag, 25), file=out)
