"""Classify cells from tensor-product coefficients alone."""
from fractions import Fraction as F


def bounds(a, b, c, d):
    values = [F(3, 2) + q + h for q in (a*a, a*b, b*b) for h in (c, d)]
    return min(values), max(values)


def label(lo, hi):
    if -1 <= lo <= hi <= 1:
        return "I"
    return "." if hi < -1 or lo > 1 else "?"


def grid(n):
    x = [F(2*i, n) - 1 for i in range(n+1)]
    return ["".join(label(*bounds(x[i], x[i+1], x[j], x[j+1]))
                    for i in range(n)) for j in reversed(range(n))]


if __name__ == "__main__":
    for n in (4, 8):
        rows = grid(n)
        print(*rows, sep="\n")
        print(*("".join(rows).count(ch) for ch in "I.?"))
