"""Convert Chebyshev coefficients and split the Bernstein interval exactly."""
from fractions import Fraction as F


def split(a0, a1, a2):
    a, b, c = a0 - a1 + a2, a0 - 3*a2, a0 + a1 + a2
    l, r = (a+b)/2, (b+c)/2
    m = (l+r)/2
    return (a, b, c), (a, l, m), (m, r, c)


for a0 in (2, 1):
    for name, row in zip(("all", "left", "right"), split(a0, 0, F(1, 2))):
        print(name, *row)
