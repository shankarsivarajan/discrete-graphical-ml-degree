"""Polynomials in t = (1 - z)/z with integer coefficients (numpy object arrays, index = power of t)."""
import math

import numpy as np

ONE = np.array([1], dtype=object)
ZERO = np.array([0], dtype=object)


def padd(a, b):
    r = np.zeros(max(len(a), len(b)), dtype=object)
    r[:len(a)] += a
    r[:len(b)] += b
    return r


def pmul(a, b):
    r = np.zeros(len(a) + len(b) - 1, dtype=object)
    for i, x in enumerate(a):
        if x:
            r[i:i + len(b)] += x * b
    return r


def to_law(tot, base):
    """z^base * sum_k tot[k] ((1 - z)/z)^k, as the law {value: weight}."""
    law = {}
    for k, ck in enumerate(tot):
        if not ck:
            continue
        for j in range(k + 1):
            v = base - k + j
            law[v] = law.get(v, 0) + int(ck) * math.comb(k, j) * (-1) ** j
    return {v: w for v, w in sorted(law.items()) if w}
