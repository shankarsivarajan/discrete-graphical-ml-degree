"""Independent checks described in the paper. None of them is used in a proof.

Point counts over F_p are evidence only: a polynomial fit of counts recovers an Euler characteristic only when the
stratum is polynomial-count, which is not proved here.
"""
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
INF = None


def fit_at_1(pts):
    """Value at q = 1 of the interpolating polynomial through the points (p, count)."""
    s = Fraction(0)
    for i, (xi, yi) in enumerate(pts):
        w = Fraction(yi)
        for j, (xj, _) in enumerate(pts):
            if j != i:
                w *= Fraction(1 - xj, xi - xj)
        s += w
    return s


# ------------------------------------------------------------------ Lemmas 6.2 and 6.3 on random tensors
def _coeffs(z, b, bp, p):
    """The form s - z u in the coordinate t with t = 0 at b and t = infinity at bp (homogeneous points)."""
    (bs, bu), (cs, cu) = b, bp
    det = (bu * cs - cu * bs) % p
    inv = pow(det, p - 2, p)
    return (bu * z - bs) * inv % p, (cs - cu * z) * inv % p


def _hom(x, p):
    return (1, 0) if x is INF else (x % p, 1)


def _tensor(Z, mu, bd, p):
    T = np.zeros((2, 2, 2), dtype=np.int64)
    for k in range(3):
        cs = [_coeffs(Z[k][i], _hom(bd[i][0], p), _hom(bd[i][1], p), p) for i in range(3)]
        for x in itertools.product((0, 1), repeat=3):
            T[x] = (T[x] + mu[k] * cs[0][x[0]] * cs[1][x[1]] * cs[2][x[2]]) % p
    return T


def ghz_random(trials=4000, p=1009, seed=3):
    """Lemma 6.2: decompositions z_ki = alpha_i v_k of Proposition 8.3(1), random boundary points (some special, some
    forced onto corners of Z_N); gamma from gamma222 against 6 - P + L - C. Returns (tested, mismatches)."""
    from .gamma222 import gamma
    inv = lambda a: pow(a % p, p - 2, p)
    rng = random.Random(seed)
    bad = tested = 0
    for _ in range(trials):
        v = [rng.randrange(1, p) for _ in range(3)]
        if len(set(v)) < 3:
            continue
        a1, a2 = rng.randrange(1, p), rng.randrange(1, p)
        al = [a1, a2, inv(a1 * a2 * v[0] * v[1] * v[2])]
        mu = [v[1] * v[2] * (v[2] - v[1]), v[2] * v[0] * (v[0] - v[2]), v[0] * v[1] * (v[1] - v[0])]
        s = inv(sum(mu))
        mu = [m * s % p for m in mu]
        pool = [0, INF] + [rng.randrange(1, p) for _ in range(3)]
        bd = []
        for i in range(3):
            while True:
                x, y = rng.choice(pool + [rng.randrange(1, p)]), rng.choice(pool + [rng.randrange(1, p)])
                if x != y and all(x != al[i] * vk % p and y != al[i] * vk % p for vk in v):
                    break
            bd.append((x, y))
        if rng.random() < 0.5:
            x1, x2 = bd[0][0], bd[1][0]
            if x1 not in (0, INF) and x2 not in (0, INF):
                x3 = inv(x1 * x2)
                if x3 != bd[2][1] and all(x3 != al[2] * vk % p for vk in v):
                    bd[2] = (x3, bd[2][1])
        Z = [[al[i] * v[k] % p for i in range(3)] for k in range(3)]
        T = _tensor(Z, mu, bd, p)
        H = [[_hom(b, p) for b in bd[i]] for i in range(3)]
        sp_ = lambda h: 0 if h[0] == 0 else (1 if h[1] == 0 else None)
        P = sum(1 for i in range(3) for h in H[i] if sp_(h) is not None)
        L = sum(1 for i, j in itertools.combinations(range(3), 2) for h in H[i] for g in H[j]
                if {sp_(h), sp_(g)} == {0, 1})
        C = sum(1 for c in itertools.product(*H) if (c[0][0] * c[1][0] * c[2][0] - c[0][1] * c[1][1] * c[2][1]) % p == 0)
        tested += 1
        bad += int(gamma(T[..., None], p)[0]) != 6 - P + L - C
    return tested, bad


def w_random(trials=4000, p=1009, seed=5):
    """Lemma 6.3: decompositions of Proposition 8.3(2), random boundary points; gamma against 5 - P + L - C."""
    from .gamma222 import gamma
    inv = lambda a: pow(a % p, p - 2, p)
    rng = random.Random(seed)
    bad = tested = 0
    for _ in range(trials):
        w = [rng.randrange(p) for _ in range(3)]
        if len(set(w)) < 3:
            continue
        a = [rng.randrange(p) for _ in range(2)]
        a.append((-sum(a) - sum(w)) % p)
        Z = [[(a[i] + w[k]) % p for i in range(3)] for k in range(3)]
        mu = [inv((w[k] - w[(k + 1) % 3]) * (w[k] - w[(k + 2) % 3])) for k in range(3)]
        pool = [INF, INF] + [rng.randrange(p) for _ in range(2)]
        bd = []
        for i in range(3):
            while True:
                x = rng.choice(pool + [rng.randrange(p)])
                y = rng.choice(pool + [rng.randrange(p)])
                if x != y and all(x != Z[k][i] and y != Z[k][i] for k in range(3)):
                    break
            bd.append([x, y])
        if rng.random() < 0.5 and bd[0][0] is not INF and bd[1][0] is not INF:
            x3 = (-bd[0][0] - bd[1][0]) % p
            if x3 != bd[2][1] and all(x3 != Z[k][2] for k in range(3)):
                bd[2][0] = x3
        T = _tensor(Z, mu, bd, p)
        P = sum(1 for i in range(3) for b in bd[i] if b is INF)
        L = sum(1 for i, j in itertools.combinations(range(3), 2) for b in bd[i] for c in bd[j]
                if b is INF and c is INF)
        C = 0
        for c in itertools.product(*bd):
            ninf = sum(1 for b in c if b is INF)
            C += ninf >= 2 or (ninf == 0 and sum(c) % p == 0)
        tested += 1
        bad += int(gamma(T[..., None], p)[0]) != 5 - P + L - C
    return tested, bad


# ------------------------------------------------------------------ models of Propositions 8.4, 8.5 over F_p
def model_counts(p):
    """{pattern: (model count, stratum count)} for (D,D,P12) and items (1)-(5) of Proposition 8.5."""
    from .hub3 import classa, low
    from .hub3.strata import count
    out = {}
    g, w = classa.ghz_brute(p), classa.w_brute(p)
    out["D,D,P12"] = ({k: g.get(k, 0) + w.get(k, 0) for k in set(g) | set(w)}, count(('P12', 'D', 'D'), p))
    for pat, m in low.MODELS.items():
        got = low.brute(m, p)
        if pat == ('D', 'P12', 'P12'):
            for k, v in low.bisep_brute(p).items():
                got[k] = got.get(k, 0) + v
        out[",".join(pat)] = (got, count(pat, p))
    return out


# ------------------------------------------------------------------ polynomial fits of stratum counts
def stratum_counts(recount=False, log=None):
    path = DATA / "strata_counts.json"
    recs = json.loads(path.read_text())
    if recount:
        from .hub3.strata import DIM, count
        new = []
        for r in recs:
            pat = tuple(r["pattern"])
            res = count(tuple(sorted(pat, key=lambda l: DIM[l])), r["p"])
            new.append({**r, "counts": {str(k): v for k, v in sorted(res.items())}})
            if log:
                log(f"recounted {pat} at p = {r['p']}")
        recs = new
    return recs


def fitted_laws(recs):
    """{pattern: (orbit, law, stable)}: the fit at q = 1 through all primes, and stability under dropping one end."""
    by = {}
    for r in recs:
        by.setdefault(tuple(r["pattern"]), (r["orbit"], r["dim"], {}))[2][r["p"]] = r["counts"]
    out = {}
    for pat, (orb, dim, byp) in by.items():
        primes = sorted(byp)
        law, stable = {}, len(primes) >= dim + 2
        for g in sorted({int(k) for c in byp.values() for k in c}):
            pts = [(p, byp[p].get(str(g), 0)) for p in primes]
            v, v1, v2 = fit_at_1(pts), fit_at_1(pts[1:]), fit_at_1(pts[:-1])
            stable &= v == v1 == v2 and v.denominator == 1
            if v:
                law[g] = int(v)
        out[pat] = (orb, law, stable, primes)
    return out


# ------------------------------------------------------------------ Lambda_2 by Proposition 7.3
def lambda2_flats():
    """Lambda_2 as the hub-2 slice law of K_{2,3}(2,d; 2,2,2) restricted to m_i = 2 (all q_i != 1)."""
    from . import hub2
    from .engines.flats import chi_law_flats
    n, L, info = hub2.characters([2, 2, 2])
    F0 = hub2.gamma_of([2, 2, 2], info)
    eqs = {j for j, t in enumerate(info) if t[0] == "eq"}
    return chi_law_flats(L, n, lambda R: None if set(R) & eqs else F0(R))


# ------------------------------------------------------------------ K_4: point counts of TTT_0 and TTG_0
def k4_counts(p):
    """#TTT_0(F_p) and #TTG_0(F_p) from the definitions, with the fits of Remark 9.7:
    #TTT_0 = p^2 - 12p + 36 + chi_{-3}(p) + T(p), T(p) = a_p(E)^2 - (1 + chi_{-3}(p)) p, E: y^2 = x^3 + 1."""
    xs = np.arange(1, p, dtype=np.int64)
    E = int(sum(((xs * 0 + y) ** 2 - xs ** 3 - 1) % p == 0 for y in range(p)).sum()) \
        + sum(1 for y in range(p) if (y * y - 1) % p == 0) + 1
    ap = p + 1 - E
    chi3 = 1 if p % 3 == 1 else -1
    T = ap * ap - (1 + chi3) * p
    ttt = ttg = 0
    for c in range(2, p):
        x = np.arange(1, p, dtype=np.int64)
        ok = ((1 + x) % p != 0) & ((1 + c * x) % p != 0) & ((c * x * x - 1) % p != 0)
        x = x[ok]
        y = (-(1 + x) * np.array([pow(int(v), p - 2, p) for v in (1 + c * x) % p], dtype=np.int64)) % p
        ha, hb = c * x * x % p, c * y * y % p                 # h = P / iota(P) = c (x^2, y^2), type T
        code = ha * p + hb
        assert len(np.unique(code)) == len(code)
        H = np.sort(code)
        inv_a = np.array([pow(int(v), p - 2, p) for v in ha], dtype=np.int64)
        inv_b = np.array([pow(int(v), p - 2, p) for v in hb], dtype=np.int64)
        prod = ((ha[:, None] * ha[None, :]) % p) * p + (hb[:, None] * hb[None, :]) % p
        ttt += int(np.isin(prod, H).sum())
        ra = (ha[None, :] * inv_a[:, None]) % p                 # g2 / g1
        rb = (hb[None, :] * inv_b[:, None]) % p
        notB = (ra != 1) & (rb != 1)
        notT = ~np.isin(ra * p + rb, H)
        ttg += int((notB & notT).sum())                        # g1 != g2 is implied by notB
    return ttt, 3 * ttg, p * p - 12 * p + 36 + chi3 + T, 3 * p ** 3 - 42 * p * p + 207 * p - 351 - 3 * chi3 - 3 * T
