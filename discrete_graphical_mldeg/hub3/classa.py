"""Proposition 8.4: the pattern (D,D,P12) (orbit of 9 patterns), with the factor where tau, sigma share a zero first.

GHZ part (x1 x2 x3 = 1, special points 0 and infinity), one parameter r != 1: zeros {inf, 1} in factor 1,
{0, 1, 1/r} in factor 2, {0, 1, r} in factor 3; gamma = 6 - P + L - C (Lemma 6.2).
W part (x1 + x2 + x3 = 0, special point infinity), no parameter: zeros {inf, 1} in factor 1, {0, -1, inf} in factors 2
and 3; gamma = 5 - C (Lemma 6.3; no boundary point can be at infinity).
`ghz_brute` and `w_brute` count the same models over F_p (used only by the independent checks).
"""
import itertools

import numpy as np

from ..engines.affine import chi_law_affine
from ..engines.toric import chi_law

INF = 'I'


def ghz_models():
    """(states, A, kinds, base) per boundary case; coordinates r (index 0), then the boundary points in C*."""
    for states in itertools.product('C0', 'C0', 'CI', 'CI', 'CI', 'CI'):
        if any(states[2 * i] == states[2 * i + 1] != 'C' for i in range(3)):
            continue
        var = {}
        nv = 1
        for k, s in enumerate(states):
            if s == 'C':
                var[k] = nv
                nv += 1

        def ch(d):
            v = [0] * nv
            for j, e in d.items():
                v[j] += e
            return v

        A = [ch({0: 1})]                                  # r != 1
        kinds = ['e']
        for k, j in var.items():
            f = k // 2
            A.append(ch({j: 1}))                          # x != 1
            kinds.append('e')
            if f == 1:
                A.append(ch({j: 1, 0: 1}))                # x r != 1
                kinds.append('e')
            if f == 2:
                A.append(ch({j: 1, 0: -1}))               # x != r
                kinds.append('e')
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
            if ss == {'C'}:
                A.append(ch({var[k]: 1 for k in c}))
                kinds.append('c')
            elif {'0', 'I'} <= ss:
                C += 1
        yield "".join(states), np.array(A, dtype=np.int64), kinds, 6 - P + L - C


def w_model():
    def hp(d, b):
        v = [0] * 7
        for j, e in d.items():
            v[j] += e
        v[-1] = b
        return v

    H, kinds = [], []
    for j in range(6):
        if j // 2 == 0:
            H.append(hp({j: 1}, 1))
            kinds.append('e')
        else:
            H += [hp({j: 1}, 0), hp({j: 1}, -1)]
            kinds += ['e', 'e']
    for i in range(3):
        H.append(hp({2 * i: 1, 2 * i + 1: -1}, 0))
        kinds.append('e')
    for c in itertools.product((0, 1), (2, 3), (4, 5)):
        H.append(hp({k: 1 for k in c}, 0))
        kinds.append('c')
    return np.array(H, dtype=np.int64), kinds, 5


def laws():
    ghz = {}
    for _, A, kinds, base in ghz_models():
        for k, v in chi_law(A, kinds, base).items():
            ghz[k] = ghz.get(k, 0) + v
    w = chi_law_affine(*w_model())
    tot = dict(ghz)
    for k, v in w.items():
        tot[k] = tot.get(k, 0) + v
    clean = lambda d: {g: x for g, x in sorted(d.items()) if x}
    return clean(ghz), clean(w), clean(tot)


def ghz_brute(p):
    inv = lambda x: pow(x, p - 2, p)
    res = {}
    pts_all = list(range(p)) + [INF]
    for r in range(2, p):
        allowed = [[x for x in pts_all if x not in (INF, 1)],
                   [x for x in pts_all if x not in (0, 1, inv(r))],
                   [x for x in pts_all if x not in (0, 1, r)]]
        prs = [[(a, b) for a in al for b in al if a != b] for al in allowed]
        sp = lambda x: 0 if x == 0 else (1 if x == INF else None)
        for H in itertools.product(*prs):
            P = sum(1 for h in H for x in h if sp(x) is not None)
            L = sum(1 for i, j in itertools.combinations(range(3), 2) for x in H[i] for y in H[j]
                    if {sp(x), sp(y)} == {0, 1})
            C = 0
            for c in itertools.product(*H):
                s = {sp(x) for x in c}
                if s == {None}:
                    C += (c[0] * c[1] * c[2]) % p == 1
                elif {0, 1} <= s:
                    C += 1
            g = 6 - P + L - C
            res[g] = res.get(g, 0) + 1
    return res


def w_brute(p):
    res = {}
    al = [[x for x in range(p) if x != 1], [x for x in range(p) if x not in (0, p - 1)],
          [x for x in range(p) if x not in (0, p - 1)]]
    prs = [[(a, b) for a in a_ for b in a_ if a != b] for a_ in al]
    for H in itertools.product(*prs):
        C = sum(1 for c in itertools.product(*H) if sum(c) % p == 0)
        res[5 - C] = res.get(5 - C, 0) + 1
    return res
