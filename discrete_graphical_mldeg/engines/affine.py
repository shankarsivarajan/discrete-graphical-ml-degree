"""Proposition 7.4: chi-laws over strata of an affine hyperplane arrangement in C^n.

Hyperplanes a_j . x = b_j (rows (a_j | b_j) of an integer matrix H), kinds 'e'/'c', integrand as in toric.py. Every
nonempty affine subspace has chi = 1, so
    int f dchi = z^base sum_{K consistent} prod_{j in K} w_j,
computed by deletion and restriction, memoised on (flat, remaining set). The linear algebra is over F_varpi,
varpi = 536870909; this equals the sum over Q when no nonzero minor of (A | b) vanishes mod varpi, which `record`
lets the caller certify by Hadamard's inequality.
"""
import itertools

import numpy as np

from .poly import ONE, ZERO, padd, pmul, to_law

P = 536870909          # < 2^29, so int64 dot products of length <= 16 cannot overflow

# Every arrangement passed to chi_law_affine is recorded as (n, max row l2-norm^2 of (A | b), max |entry|).
RECORD = []


def _inv(a, p=P):
    return pow(int(a) % p, p - 2, p)


class Affine:
    def __init__(self, H, kinds, p=P):
        self.p = p
        self.H = np.asarray(H, dtype=np.int64) % p
        self.kinds = kinds
        self.n = self.H.shape[1] - 1
        self.memo = {}

    def run(self):
        x0 = np.zeros(self.n, dtype=np.int64)
        B = np.eye(self.n, dtype=np.int64)
        elems = [(frozenset([j]), np.array([-1], dtype=object) if self.kinds[j] == 'e'
                  else np.array([0, 1], dtype=object)) for j in range(len(self.kinds))]
        return self._rec(x0, B, elems)

    def _restricted(self, j, x0, B):
        a = self.H[j, :-1]
        b = self.H[j, -1]
        ap = (a @ B) % self.p if B.shape[1] else np.zeros(0, dtype=np.int64)
        return ap, (b - a @ x0) % self.p

    def _flat_key(self, x0, B):
        A = self.H[:, :-1]
        b = self.H[:, -1]
        on = ~(((A @ B) % self.p).any(axis=1)) & ((A @ x0 - b) % self.p == 0)
        return np.packbits(on).tobytes() + bytes([B.shape[1]])

    def _rec(self, x0, B, elems):
        p = self.p
        factor = ONE
        live = []
        for ids, w in elems:
            ap, bp = self._restricted(next(iter(ids)), x0, B)
            if not ap.any():
                if bp == 0:                              # contains the flat
                    factor = pmul(factor, padd(ONE, w))
                    if not any(factor):
                        return ZERO
                # else: disjoint from the flat, dropped
            else:
                k = int(np.flatnonzero(ap)[0])
                s = _inv(ap[k], p)
                live.append((ids, w, tuple(((ap * s) % p).tolist()) + ((bp * s) % p,)))
        groups = {}
        for ids, w, key in live:                         # identical hyperplanes on this flat
            if key in groups:
                i2, w2 = groups[key]
                groups[key] = (i2 | ids, padd(pmul(padd(ONE, w), padd(ONE, w2)), -ONE))
            else:
                groups[key] = (ids, w)
        items = sorted(((ids, w, key) for key, (ids, w) in groups.items() if any(w)), key=lambda e: min(e[0]))
        mkey = (self._flat_key(x0, B), frozenset(e[0] for e in items))
        if mkey in self.memo:
            return pmul(factor, self.memo[mkey])
        if not items:
            out = ONE
        else:
            ids, w, key = items[0]
            rest = [(i, w2) for i, w2, _ in items[1:]]
            out = self._rec(x0, B, rest)                 # deletion
            ap = np.array(key[:-1], dtype=np.int64)      # restriction to ap . y = bp, ap[k] = 1
            bp = key[-1]
            k = int(np.flatnonzero(ap)[0])
            others = [l for l in range(len(ap)) if l != k]
            M = np.zeros((len(ap), len(others)), dtype=np.int64)
            for c, l in enumerate(others):
                M[l, c] = 1
                M[k, c] = (-ap[l]) % p
            y0 = np.zeros(len(ap), dtype=np.int64)
            y0[k] = bp
            out = padd(out, pmul(w, self._rec((x0 + B @ y0) % p, (B @ M) % p, rest)))
        self.memo[mkey] = out
        return pmul(factor, out)


def chi_law_affine(H, kinds, base, p=P):
    H = np.asarray(H, dtype=np.int64)
    if len(kinds) == 0:
        return {base: 1}
    RECORD.append((int(H.shape[1] - 1), int((H ** 2).sum(1).max()), int(np.abs(H).max())))
    return to_law(Affine(H, list(kinds), p).run(), base)


def brute_law_affine(H, kinds, base):
    """Sum over all consistent subsets K, with ranks over Q (small cases only)."""
    from flint import fmpq_mat
    H = [list(map(int, r)) for r in H]
    m = len(kinds)
    n = len(H[0]) - 1
    tot = np.zeros(m + 1, dtype=object)

    def rk(rows, c):
        return fmpq_mat(len(rows), c, [x for r in rows for x in r]).rank() if rows else 0

    for r in range(m + 1):
        for K in itertools.combinations(range(m), r):
            if K and rk([H[j][:-1] for j in K], n) != rk([H[j] for j in K], n + 1):
                continue
            ne = sum(1 for j in K if kinds[j] == 'e')
            tot[r - ne] += (-1) ** ne
    return to_law(tot, base)
