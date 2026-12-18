"""Proposition 8.5: the remaining patterns (D,P12,P12), (P12,P12,P13), (D,P12,P13), (P12,P13,P23), (P12,P12,P12).

Terms 1 = tau, 2 = sigma, 3 = rho. A GHZ model has normal form x1 x2 x3 = 1 (special points 0, infinity); per factor it
lists the zeros (constants 0 / 'I' or monomials in the parameters), the gauge-fixed boundary points, and the number of
free boundary points, and gamma = 6 - P + L - C. A W model has normal form x1 + x2 + x3 = 0 (special point infinity),
affine zeros and gauge points, and gamma = 5 - P + L - C. Monomials are dicts {parameter: exponent}; affine forms are
dicts {parameter: coefficient, 'c': constant}. (D,P12,P12) also has the biseparable piece of item (2) (`bisep_chi`).
Item (6): `lambda2_model` is the two-term model whose law is Lambda_2; the pattern contributes -Lambda_2.
`brute` and `bisep_brute` count the same models over F_p (used only by the independent checks).
"""
import itertools

import numpy as np

from ..engines.affine import chi_law_affine
from ..engines.toric import chi_law

I = 'I'
MODELS = {
    # (D, P12, P12): tau + sigma = R' rank one (zeros 0), rho zeros inf; tau, sigma split R' in factor 1.
    ('D', 'P12', 'P12'): dict(kind='GHZ', params=1, pexcl=[{0: 1}],
        zeros=[[{}, {0: 1}, I], [0, I], [0, I]], fixed=[[], [{}], []]),
    # (P12, P12, P13): R' = tau + sigma zeros 0 in f1, f2; tau, rho share f3 at inf; sigma's f3 zero gauged to 1.
    ('P12', 'P12', 'P13'): dict(kind='GHZ', params=0, pexcl=[],
        zeros=[[0, I], [0, I], [I, {}]], fixed=[[{}], [], []]),
    # (D, P12, P13): f1 {tau 1, sigma inf, rho 0}, f2 {tau=sigma inf, rho 1}, f3 {tau=rho 0, sigma 1}.
    ('D', 'P12', 'P13'): dict(kind='GHZ', params=0, pexcl=[],
        zeros=[[{}, I, 0], [I, {}], [0, {}]], fixed=[[], [], []]),
    # (P12, P13, P23): W; tau = x3 - a, sigma = x2 - b, rho = x1 - c, a + b + c = 0, gauge a = b = c = 0,
    # scaling gauge: one factor-1 boundary point = 1. Zeros f1 {tau=sigma inf, rho 0}, f2 {tau=rho inf, sigma 0},
    # f3 {sigma=rho inf, tau 0}.
    ('P12', 'P13', 'P23'): dict(kind='W', params=0, pexcl=[],
        zeros=[[I, {'c': 0}], [I, {'c': 0}], [I, {'c': 0}]], fixed=[[{'c': 1}], [], []]),
}


# ---------------------------------------------------------------- brute force over F_p
def mono_val(m, par, p):
    v = 1
    for j, e in m.items(): v = v * pow(par[j], e % (p - 1), p) % p
    return v

def aff_val(a, par, p):
    return (a.get('c', 0) + sum(c * par[j] for j, c in a.items() if j != 'c')) % p

def brute(model, p):
    kind = model['kind']; res = {}
    val = (lambda z, par: z if z in (0, I) else mono_val(z, par, p)) if kind == 'GHZ' else \
          (lambda z, par: z if z == I else aff_val(z, par, p))
    for par in itertools.product(range(1, p), repeat=model['params']):
        if any(mono_val(m, par, p) == 1 for m in model['pexcl']): continue
        P1 = list(range(p)) + [I]
        choices = []
        for i in range(3):
            zs = {val(z, par) for z in model['zeros'][i]}
            fx = [val(z, par) for z in model['fixed'][i]]
            nfree = 2 - len(fx)
            allowed = [x for x in P1 if x not in zs]
            opts = []
            for free in itertools.permutations(allowed, nfree):
                pts = tuple(fx) + free
                if len(set(pts)) == 2 and not (set(pts) & zs): opts.append(pts)
            choices.append(opts)
        for H in itertools.product(*choices):
            g = gamma_formula(kind, H, p); res[g] = res.get(g, 0) + 1
    return res

def gamma_formula(kind, H, p):
    if kind == 'GHZ':
        sp = lambda x: 0 if x == 0 else (1 if x == I else None)
        P = sum(1 for h in H for x in h if sp(x) is not None)
        L = sum(1 for i, j in itertools.combinations(range(3), 2) for x in H[i] for y in H[j] if {sp(x), sp(y)} == {0, 1})
        C = 0
        for c in itertools.product(*H):
            s = {sp(x) for x in c}
            if s == {None}: C += (c[0] * c[1] * c[2]) % p == 1
            elif {0, 1} <= s: C += 1
        return 6 - P + L - C
    P = sum(1 for h in H for x in h if x == I)
    L = sum(1 for i, j in itertools.combinations(range(3), 2) for x in H[i] for y in H[j] if x == I and y == I)
    C = 0
    for c in itertools.product(*H):
        n = sum(1 for x in c if x == I)
        C += n >= 2 or (n == 0 and sum(c) % p == 0)
    return 5 - P + L - C

def bisep_brute(p):
    """(D,P12,P12), R' and rho share factor 1: gamma = 2 - k; f1 boundary: Conf_2(P^1 - 3 points); f2 gauge a2 = 1."""
    res = {}
    for b2 in range(2, p):
        for a3 in range(1, p):
            for b3 in range(1, p):
                if a3 == b3: continue
                k = sum(1 for x in (1, b2) for y in (a3, b3) if x * y % p == 1)
                res[2 - k] = res.get(2 - k, 0) + (p - 2) * (p - 3)
    return res

# ---------------------------------------------------------------- exact chi via the engines
def chi_model(model):
    kind = model['kind']; npar = model['params']; total = {}
    nfree = [2 - len(model['fixed'][i]) for i in range(3)]
    specials = ['0', 'I'] if kind == 'GHZ' else ['I']
    opts = []
    for i in range(3):
        zs = model['zeros'][i]
        sp_ok = [s for s in specials if (0 if s == '0' else I) not in zs]
        opts.append([st for st in itertools.product(['C'] + sp_ok, repeat=nfree[i])])
    for st in itertools.product(*opts):
        # points: list per factor of ('fix', z) | ('var', idx) | ('0',) | ('I',)
        nv = npar; pts = []
        for i in range(3):
            row = [('fix', z) for z in model['fixed'][i]]
            for s in st[i]:
                if s == 'C': row.append(('var', nv)); nv += 1
                else: row.append((s,))
            pts.append(row)
        if any(len({r[0] for r in row if r[0] in ('0', 'I')}) < sum(1 for r in row if r[0] in ('0', 'I')) for row in pts):
            continue  # two boundary points at the same special point
        law = (case_ghz if kind == 'GHZ' else case_w)(model, pts, nv)
        for g, w in law.items(): total[g] = total.get(g, 0) + w
    return {g: w for g, w in sorted(total.items()) if w}

def _vec(nv, d):
    v = [0] * nv
    for j, e in d.items(): v[j] += e
    return v

def case_ghz(model, pts, nv):
    A, kinds = [], []
    for m in model['pexcl']: A.append(_vec(nv, m)); kinds.append('e')
    mono = lambda r: {r[1]: 1} if r[0] == 'var' else dict(r[1])
    for i in range(3):
        cs = [r for r in pts[i] if r[0] in ('var', 'fix')]
        for r in cs:
            if r[0] == 'var':
                for z in model['zeros'][i]:
                    if z in (0, I): continue
                    d = {r[1]: 1}
                    for j, e in z.items(): d[j] = d.get(j, 0) - e
                    A.append(_vec(nv, d)); kinds.append('e')
        if len(cs) == 2 and any(r[0] == 'var' for r in cs):
            d = mono(cs[0])
            for j, e in mono(cs[1]).items(): d[j] = d.get(j, 0) - e
            A.append(_vec(nv, d)); kinds.append('e')
    sp = lambda r: 0 if r[0] == '0' else (1 if r[0] == 'I' else None)
    P = sum(1 for row in pts for r in row if sp(r) is not None)
    L = sum(1 for i, j in itertools.combinations(range(3), 2) for x in pts[i] for y in pts[j] if {sp(x), sp(y)} == {0, 1})
    Cc = 0
    for c in itertools.product(*pts):
        s = {sp(r) for r in c}
        if s == {None}:
            d = {}
            for r in c:
                for j, e in mono(r).items(): d[j] = d.get(j, 0) + e
            A.append(_vec(nv, d)); kinds.append('c')
        elif {0, 1} <= s: Cc += 1
    A = np.array(A, dtype=np.int64).reshape(len(kinds), nv)
    return chi_law(A, kinds, 6 - P + L - Cc)

def case_w(model, pts, nv):
    H, kinds = [], []
    aff = lambda r: {r[1]: 1, 'c': 0} if r[0] == 'var' else dict(r[1])
    def hp(d):    # d: affine form == 0
        v = [0] * (nv + 1)
        for j, e in d.items():
            if j == 'c': v[-1] -= e
            else: v[j] += e
        return v
    for i in range(3):
        cs = [r for r in pts[i] if r[0] in ('var', 'fix')]
        for r in cs:
            if r[0] == 'var':
                for z in model['zeros'][i]:
                    if z == I: continue
                    d = {r[1]: 1, 'c': -z.get('c', 0)}
                    for j, e in z.items():
                        if j != 'c': d[j] = d.get(j, 0) - e
                    H.append(hp(d)); kinds.append('e')
        if len(cs) == 2 and any(r[0] == 'var' for r in cs):
            a, b = aff(cs[0]), aff(cs[1]); d = dict(a)
            for j, e in b.items(): d[j] = d.get(j, 0) - e
            H.append(hp(d)); kinds.append('e')
    P = sum(1 for row in pts for r in row if r[0] == 'I')
    L = sum(1 for i, j in itertools.combinations(range(3), 2) for x in pts[i] for y in pts[j] if x[0] == 'I' and y[0] == 'I')
    Cc = 0
    for c in itertools.product(*pts):
        n = sum(1 for r in c if r[0] == 'I')
        if n == 0:
            d = {'c': 0}
            for r in c:
                for j, e in aff(r).items(): d[j] = d.get(j, 0) + e
            if all(v == 0 for j, v in d.items() if j != 'c'):
                Cc += d['c'] == 0          # constant corner
            else:
                H.append(hp(d)); kinds.append('c')
        elif n >= 2: Cc += 1
    H = np.array(H, dtype=np.int64).reshape(len(kinds), nv + 1)
    if nv == 0: return {5 - P + L - Cc: 1}
    return chi_law_affine(H, kinds, 5 - P + L - Cc)

def bisep_chi():
    A = [[1, 0, 0], [0, 1, -1]]; kinds = ['e', 'e']          # b2 != 1, a3 != b3   (vars b2, a3, b3)
    for x in ({}, {0: 1}):
        for y in ({1: 1}, {2: 1}):
            d = {**x}; d.update(y); A.append(_vec(3, d)); kinds.append('c')
    law = chi_law(np.array(A), kinds, 2)
    return {g: 2 * w for g, w in law.items()}               # chi(Conf_2(P^1 - 3 points)) = 2


def lambda2_model():
    """Item (6): terms s1 s2 s3 and -u1 u2 u3 of GHZ, boundary in (C*)^2 per factor, one point of factors 1 and 2 fixed
    at 1. Coordinates (b1', b2', b3, b3'); exclusions b1' != 1, b2' != 1, b3 != b3'; corners with x1 x2 x3 = 1 counted;
    gamma = 6 - C."""
    A = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1]]
    kinds = ['e'] * 3
    for c1 in (None, 0):
        for c2 in (None, 1):
            for c3 in (2, 3):
                v = [0] * 4
                for c in (c1, c2, c3):
                    if c is not None:
                        v[c] += 1
                A.append(v)
                kinds.append('c')
    return np.array(A, dtype=np.int64), kinds, 6


def laws():
    """{pattern: law of one pattern} for the five patterns of Proposition 8.5, and Lambda_2."""
    out = {}
    for pat, m in MODELS.items():
        law = chi_model(m)
        if pat == ('D', 'P12', 'P12'):
            for g, w in bisep_chi().items():
                law[g] = law.get(g, 0) + w
        out[pat] = {g: w for g, w in sorted(law.items()) if w}
    lam = chi_law(*lambda2_model())
    out[('P12', 'P12', 'P12')] = {g: -w for g, w in lam.items()}
    return out, lam
