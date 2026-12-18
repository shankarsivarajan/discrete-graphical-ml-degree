"""Proposition 7.3: chi-laws of a general function of the set of characters equal to 1, on a central toric arrangement.

Characters l in L (integer vectors of length n). A function F of S(x) = {l in L : x^l = 1} is integrated by summing,
over the torsion points P with rank S(P) = n, the local sum  sum over flats F of the matroid of S(P) of mu(F, S(P)) f(F)
(Lemma 7.1). F may return None on sets that are excluded from the domain. Exact arithmetic (sympy, fractions).
"""
import itertools
from fractions import Fraction

import sympy as sp


def torsion_points(S, n):
    """All a in (Q/Z)^n with l . a in Z for every l in S (S of rank n)."""
    for comb in itertools.combinations(range(len(S)), n):
        B = sp.Matrix([S[r] for r in comb])
        if B.det() != 0:
            break
    Binv = B.inv()
    det = abs(int(B.det()))
    pts = set()
    for z in itertools.product(range(det), repeat=n):
        a = Binv * sp.Matrix(z)
        a = tuple(Fraction(int(sp.numer(x)), int(sp.denom(x))) % 1 for x in a)
        if all(sum(Fraction(l[j]) * a[j] for j in range(n)).denominator == 1 for l in S):
            pts.add(a)
    return pts


def closure(Sidx, Ridx, L):
    if not Sidx:
        return frozenset(j for j in Ridx if not any(L[j]))
    r = sp.Matrix([L[j] for j in Sidx]).rank()
    return frozenset(j for j in Ridx if sp.Matrix([L[k] for k in Sidx] + [L[j]]).rank() == r)


def mobius_to_top(Ridx, L):
    """{flat: mu(flat, top)} for the matroid of the vectors L[j], j in Ridx."""
    Ridx = tuple(Ridx)
    flats = {closure((), Ridx, L)}
    frontier = set(flats)
    while frontier:
        new = set()
        for fl in frontier:
            for j in Ridx:
                if j not in fl:
                    c = closure(tuple(fl) + (j,), Ridx, L)
                    if c not in flats:
                        new.add(c)
        flats |= new
        frontier = new
    top = frozenset(Ridx)
    mu = {top: 1}
    for fl in sorted(flats, key=len, reverse=True):
        if fl != top:
            mu[fl] = -sum(mu[g] for g in mu if fl < g)
    return mu


def chi_law_flats(L, n, F):
    """{value: chi(F = value)} over (C*)^n; F(set of indices into L) -> int or None."""
    pts = set()
    for S in itertools.combinations(range(len(L)), n):
        if sp.Matrix([L[j] for j in S]).rank() == n:
            pts |= torsion_points([L[j] for j in S], n)
    law = {}
    for a in pts:
        R = tuple(j for j in range(len(L)) if sum(Fraction(L[j][k]) * a[k] for k in range(n)).denominator == 1)
        for fl, m in mobius_to_top(R, L).items():
            g = F(fl)
            if g is not None:
                law[g] = law.get(g, 0) + m
    return {g: w for g, w in sorted(law.items()) if w}
