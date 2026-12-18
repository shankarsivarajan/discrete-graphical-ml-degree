"""Proposition 8.3 and the models after it: the two main pieces of (4), pattern (D,D,D).

GHZ: (1/2) int over v1, v2 != 1, v1 != v2, and boundary points beta in prod_i Conf_2(P^1 - {1, v1, v2}) of
(6 - P + L - C)^d, corners on Z_N when x1 x2 x3 = v1 v2. Each boundary point is in C*, at 0 or at infinity; each case is
a central toric arrangement in the coordinates (v1, v2, finite boundary points) (Proposition 7.2).
W: int over omega != 0, 1 and beta in prod_i Conf_2(P^1 - {0, 1, omega}) of (5 - P + L - C)^d, corners on Z_N when
x1 + x2 + x3 = 1 + omega or at least two coordinates are infinite; each case is an affine arrangement (Proposition 7.4).
"""
import itertools

import numpy as np

from ..engines.affine import chi_law_affine
from ..engines.toric import chi_law


def ghz_case(states):
    """states: for the points (b1, b1', b2, b2', b3, b3'), 'C' (in C*), '0' or 'I' (infinity)."""
    for i in range(3):
        if states[2 * i] == states[2 * i + 1] != 'C':
            return None                                  # the two boundary points of a factor are distinct
    var = {}
    nv = 2                                               # coordinates v1, v2
    for k, s in enumerate(states):
        if s == 'C':
            var[k] = nv
            nv += 1

    def ch(d):
        v = [0] * nv
        for j, e in d.items():
            v[j] += e
        return v

    A = [ch({0: 1}), ch({1: 1}), ch({0: 1, 1: -1})]      # v1, v2 != 1, v1 != v2
    kinds = ['e'] * 3
    for k, j in var.items():                             # boundary points avoid the zeros 1, v1, v2
        A += [ch({j: 1}), ch({j: 1, 0: -1}), ch({j: 1, 1: -1})]
        kinds += ['e'] * 3
    for i in range(3):
        if states[2 * i] == states[2 * i + 1] == 'C':
            A.append(ch({var[2 * i]: 1, var[2 * i + 1]: -1}))
            kinds.append('e')
    P = sum(1 for s in states if s != 'C')
    L = sum(1 for i, j in itertools.combinations(range(3), 2) for a in (2 * i, 2 * i + 1)
            for b in (2 * j, 2 * j + 1) if {states[a], states[b]} == {'0', 'I'})
    C = 0
    for c in itertools.product((0, 1), (2, 3), (4, 5)):
        ss = {states[k] for k in c}
        if ss == {'C'}:                                  # x1 x2 x3 = v1 v2
            d = {0: -1, 1: -1}
            for k in c:
                d[var[k]] = d.get(var[k], 0) + 1
            A.append(ch(d))
            kinds.append('c')
        elif {'0', 'I'} <= ss:
            C += 1
    return np.array(A, dtype=np.int64), kinds, 6 - P + L - C


def w_case(states):
    """states: for the six boundary points, 'F' (finite) or 'I' (infinity)."""
    for i in range(3):
        if states[2 * i] == states[2 * i + 1] == 'I':
            return None
    var = {}
    nv = 1                                               # coordinate omega
    for k, s in enumerate(states):
        if s == 'F':
            var[k] = nv
            nv += 1

    def hp(d, b):
        v = [0] * (nv + 1)
        for j, e in d.items():
            v[j] += e
        v[-1] = b
        return v

    H = [hp({0: 1}, 0), hp({0: 1}, 1)]                   # omega != 0, 1
    kinds = ['e', 'e']
    for k, j in var.items():                             # boundary points avoid 0, 1, omega
        H += [hp({j: 1}, 0), hp({j: 1}, 1), hp({j: 1, 0: -1}, 0)]
        kinds += ['e'] * 3
    for i in range(3):
        if states[2 * i] == states[2 * i + 1] == 'F':
            H.append(hp({var[2 * i]: 1, var[2 * i + 1]: -1}, 0))
            kinds.append('e')
    P = sum(1 for s in states if s == 'I')
    L = sum(1 for i, j in itertools.combinations(range(3), 2) for a in (2 * i, 2 * i + 1)
            for b in (2 * j, 2 * j + 1) if states[a] == states[b] == 'I')
    C = 0
    for c in itertools.product((0, 1), (2, 3), (4, 5)):
        ninf = sum(1 for k in c if states[k] == 'I')
        if ninf == 0:                                    # x1 + x2 + x3 = 1 + omega
            d = {0: -1}
            for k in c:
                d[var[k]] = 1
            H.append(hp(d, 1))
            kinds.append('c')
        elif ninf >= 2:
            C += 1
    return np.array(H, dtype=np.int64), kinds, 5 - P + L - C


def _add(t, law, m=1):
    for g, w in law.items():
        t[g] = t.get(g, 0) + m * w


def ghz_law(log=None):
    """The GHZ piece, before the factor 1/2, as a sum over the 3^6 boundary cases."""
    total = {}
    cases = 0
    for states in itertools.product('C0I', repeat=6):
        m = ghz_case(states)
        if m is None:
            continue
        cases += 1
        _add(total, chi_law(*m))
    if log:
        log(f"GHZ: {cases} boundary cases")
    return {g: w for g, w in sorted(total.items()) if w}, cases


def w_law(log=None):
    total = {}
    cases = 0
    for states in itertools.product('FI', repeat=6):
        m = w_case(states)
        if m is None:
            continue
        cases += 1
        _add(total, chi_law_affine(*m))
    if log:
        log(f"W: {cases} boundary cases")
    return {g: w for g, w in sorted(total.items()) if w}, cases
