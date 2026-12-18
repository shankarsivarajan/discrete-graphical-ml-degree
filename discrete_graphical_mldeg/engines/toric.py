"""Proposition 7.2: chi-laws over strata of a central toric arrangement, in exact integer arithmetic.

Torus (C*)^n, characters x^{a_j} (rows of an integer matrix A), each of kind 'e' (exclusion) or 'c' (counted). For x in
the torus let S(x) = {j : x^{a_j} = 1}; the integrand is f = [S has no exclusion] z^(base - #counted in S), and chi_law
returns {value: chi(f = z^value)}.

Writing f(S) = sum_{K subset S} z^base prod_{j in K} w_j with w = -1 (exclusion) or t = (1 - z)/z (counted), and using
that a subtorus coset has chi = 0 unless it is a point,
    int f dchi = z^base sum over torsion points p with rank S(p) = n of Z(S(p)),
    Z(S) = sum_{K subset S, rank K = n} prod_{j in K} w_j,
computed by deletion and contraction on primitive integer vectors (parallel classes merged, memoised). Every relevant
point lies in V(B) for a basis B, so its order divides N = lcm |det B|, and we enumerate (Z/N)^n. Determinants and ranks
are computed with python-flint over Z.
"""
import itertools
import math

import numpy as np
from flint import fmpz_mat

from .poly import ONE, ZERO, padd, pmul, to_law


def irank(rows, n):
    rows = [list(map(int, r)) for r in rows]
    if not rows or n == 0:
        return 0
    return fmpz_mat(len(rows), n, [x for r in rows for x in r]).rank()


def idet(rows):
    n = len(rows)
    return int(fmpz_mat(n, n, [int(x) for r in rows for x in r]).det())


def prim(v):
    """Primitive, sign-normalised integer vector (the zero vector stays zero)."""
    g = 0
    for x in v:
        g = math.gcd(g, x)
    if g == 0:
        return tuple(v)
    v = [x // g for x in v]
    s = next(x for x in v if x)
    return tuple(-x for x in v) if s < 0 else tuple(v)


def basis_lcm(A, n):
    dets = set()
    for B in itertools.combinations(range(len(A)), n):
        d = abs(idet([A[j] for j in B]))
        if d:
            dets.add(d)
    return (math.lcm(*dets) if dets else 1), sorted(dets)


class Spanning:
    """Weighted spanning-set sums Z(S), all linear algebra over Z."""

    def __init__(self, A, kinds, n):
        self.A = [tuple(int(x) for x in row) for row in A]
        self.kinds = kinds
        self.n = n
        self.memo = {}

    def Z(self, S):
        self.memo.clear()
        w = [np.array([-1], dtype=object) if self.kinds[j] == 'e' else np.array([0, 1], dtype=object) for j in S]
        elems = [(frozenset([j]), prim(self.A[j]), wj) for j, wj in zip(S, w)]
        return self._rec(self.n, elems, frozenset())

    @staticmethod
    def _contract(r, v):
        """Image of v in Z^d / <r> as a vector of Z^(d-1): eliminate the first nonzero coordinate of r."""
        p = next(i for i, x in enumerate(r) if x)
        u = [r[p] * v[i] - v[p] * r[i] for i in range(len(r))]
        del u[p]
        return prim(u)

    def _rec(self, dim, elems, contracted):
        factor = ONE
        live = []
        for ids, r, w in elems:
            if not any(r):                        # loop
                factor = pmul(factor, padd(ONE, w))
                if not any(factor):
                    return ZERO
            else:
                live.append((ids, r, w))
        merged = {}
        for ids, r, w in live:                    # parallel class: weight (1 + w)(1 + w') - 1
            if r in merged:
                ids2, w2 = merged[r]
                merged[r] = (ids2 | ids, padd(pmul(padd(ONE, w), padd(ONE, w2)), -ONE))
            else:
                merged[r] = (ids, w)
        merged = [(ids, r, w) for r, (ids, w) in merged.items() if any(w)]
        if dim == 0:
            tot = ONE
            for _, _, w in merged:
                tot = pmul(tot, padd(ONE, w))
            return pmul(factor, tot)
        if len(merged) < dim or irank([r for _, r, _ in merged], dim) < dim:
            return ZERO
        key = (contracted, frozenset(e[0] for e in merged))
        if key in self.memo:
            return pmul(factor, self.memo[key])
        if len(merged) == dim:
            out = ONE
            for _, _, w in merged:
                out = pmul(out, w)
        else:
            ids, r, w = merged[0]
            rest = merged[1:]
            coloop = irank([x[1] for x in rest], dim) < dim
            rest_c = [(i2, self._contract(r, r2), w2) for i2, r2, w2 in rest]
            out = pmul(w, self._rec(dim - 1, rest_c, contracted | ids))
            if not coloop:
                out = padd(out, self._rec(dim, rest, contracted))
        self.memo[key] = out
        return pmul(factor, out)


def chi_law(A, kinds, base, verbose=False):
    """A: integer array (m, n); kinds: 'e'/'c' per row. Returns {value: weight}."""
    kinds = list(kinds)
    A = np.asarray(A, dtype=np.int64)
    n = A.shape[1] if A.ndim == 2 else 0
    A = A.reshape(len(kinds), n)
    zero = [j for j in range(len(kinds)) if not np.any(A[j])]
    if any(kinds[j] == 'e' for j in zero):
        return {}
    base -= sum(1 for j in zero if kinds[j] == 'c')
    keep = [j for j in range(len(kinds)) if np.any(A[j])]
    A = A[keep]
    kinds = [kinds[j] for j in keep]
    if n == 0:
        return {base: 1}
    if not kinds or irank(A.tolist(), n) < n:
        return {}
    N, dets = basis_lcm(A.tolist(), n)
    if verbose:
        print(f"        n={n} m={len(kinds)} dets={dets} N={N} points={N ** n}", flush=True)
    assert N * int(np.abs(A).sum(1).max()) < 2 ** 62          # |Y @ A.T| < N * max row l1-norm: no int64 overflow
    counts = {}
    total = N ** n
    step = max(1, 2_000_000 // n)
    for start in range(0, total, step):
        idx = np.arange(start, min(total, start + step), dtype=np.int64)
        Y = np.stack([(idx // N ** k) % N for k in range(n)], axis=1)
        hit = (Y @ A.T) % N == 0
        ok = hit.sum(1) >= n
        rows, mult = np.unique(hit[ok], axis=0, return_counts=True)
        for row, c in zip(rows, mult):
            k = row.tobytes()
            r0, c0 = counts.get(k, (row, 0))
            counts[k] = (r0, c0 + int(c))
    sp = Spanning(A, kinds, n)
    tot = ZERO
    for row, c in counts.values():
        S = np.flatnonzero(row).tolist()
        if irank(A[S].tolist(), n) < n:
            continue
        tot = padd(tot, c * sp.Z(S))
    return to_law(tot, base)


def brute_law(A, kinds, base):
    """The same quantity by summing over all subsets K (small cases only), #V(K) = gcd of the maximal minors."""
    A = np.asarray(A, dtype=np.int64)
    m, n = A.shape
    tot = {}
    for r in range(n, m + 1):
        for K in itertools.combinations(range(m), r):
            if irank(A[list(K)].tolist(), n) < n:
                continue
            g = 0
            for B in itertools.combinations(K, n):
                g = math.gcd(g, abs(idet(A[list(B)].tolist())))
            ne = sum(1 for j in K if kinds[j] == 'e')
            nc = r - ne
            for j in range(nc + 1):
                v = base - nc + j
                tot[v] = tot.get(v, 0) + g * (-1) ** ne * math.comb(nc, j) * (-1) ** j
    return {v: w for v, w in sorted(tot.items()) if w}
