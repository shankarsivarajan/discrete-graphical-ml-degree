"""Used only by the independent checks. F_p counts of {(sigma, rho) in the coincidence stratum with pattern
(pat_1, pat_2, pat_3) : gamma(1 + sigma + rho) = g}. Per factor the pattern says which of the three terms (1 = tau = 1,
2 = sigma, 3 = rho) share the factor's linear form: D (all distinct), P12 (q_sigma = 1), P13 (q_rho = 1),
P23 (q_sigma = q_rho != 1), A (all equal). Patterns are grouped into orbits under factor and term permutations.
"""
import itertools
import numpy as np
from ..gamma222 import gamma, segre

LABELS = ['D', 'P12', 'P13', 'P23', 'A']
DIM = {'D': 2, 'P12': 1, 'P13': 1, 'P23': 1, 'A': 0}

def act(perm_terms, lab):
    if lab in ('D', 'A'): return lab
    a, b = int(lab[1]), int(lab[2]); a, b = sorted((perm_terms[a - 1], perm_terms[b - 1]))
    return f"P{a}{b}"

def orbits():
    seen = {}; out = []
    for pat in itertools.product(LABELS, repeat=3):
        if pat in seen: continue
        orb = set()
        for fp in itertools.permutations(range(3)):
            for tp in itertools.permutations((1, 2, 3)):
                orb.add(tuple(act(tp, pat[fp[i]]) for i in range(3)))
        for q in orb: seen[q] = pat
        out.append((pat, len(orb)))
    return out

def pairs(lab, p):
    F = np.arange(1, p, dtype=np.int64)
    qs, qr = (a.ravel() for a in np.meshgrid(F, F, indexing="ij"))
    m = {'D': (qs != 1) & (qr != 1) & (qs != qr), 'P12': (qs == 1) & (qr != 1), 'P13': (qr == 1) & (qs != 1),
         'P23': (qs == qr) & (qs != 1), 'A': (qs == 1) & (qr == 1)}[lab]
    return qs[m], qr[m]

def count(pat, p):
    F = np.arange(1, p, dtype=np.int64)
    P = [pairs(l, p) for l in pat]
    res = {}
    # outer loop over (c_sigma, c_rho, factor-1 pair); inner vectorised over factors 2, 3
    i2, i3 = (a.ravel() for a in np.meshgrid(np.arange(len(P[1][0])), np.arange(len(P[2][0])), indexing="ij"))
    q2s, q2r, q3s, q3r = P[1][0][i2], P[1][1][i2], P[2][0][i3], P[2][1][i3]
    one = np.ones_like(q2s)
    for cs in F:
        for k in range(len(P[0][0])):
            q1s, q1r = P[0][0][k], P[0][1][k]
            Ts = segre(cs * one, q1s * one, q2s, q3s, p)
            for cr in F:
                T = (1 + Ts + segre(cr * one, q1r * one, q2r, q3r, p)) % p
                g = gamma(T, p)
                for v, c in zip(*np.unique(g, return_counts=True)):
                    res[int(v)] = res.get(int(v), 0) + int(c)
    return res
