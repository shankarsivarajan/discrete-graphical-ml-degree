"""Table 2 and Theorem 8.1: the laws of the pieces of (4), summed with their orbit sizes."""
from .. import hub2
from ..engines import affine
from . import classa, low, main, typea

PATTERNS = ["D,D,P12", "D,P12,P12", "P12,P12,P13", "D,P12,P13", "P12,P13,P23", "P12,P12,P12"]


def pieces(log=None):
    """{name: law of one pattern} for the rows of Table 2, computed by the methods of Propositions 8.3-8.6."""
    out = {}
    ghz, n_ghz = main.ghz_law(log)
    assert all(w % 2 == 0 for w in ghz.values())
    out["DDD-GHZ"] = {g: w // 2 for g, w in ghz.items()}          # the factor 1/2 of Proposition 8.3
    out["DDD-W"], n_w = main.w_law(log)
    _, _, out["D,D,P12"] = classa.laws()
    lows, lam = low.laws()
    for pat, lw in lows.items():
        out[",".join(pat)] = lw
    d2 = hub2.mldeg([3, 2], 2)
    out["type-A"], c232, pair, triple = typea.law(d2)
    extra = {"ghz_cases": n_ghz, "w_cases": n_w, "lambda2": lam, "c232_d2": d2, "c232": c232, "pair": pair,
             "triple": triple}
    return out, extra


def total(pieces_, orbits):
    tot = {}
    for name, lw in pieces_.items():
        for g, w in lw.items():
            tot[g] = tot.get(g, 0) + orbits[name] * w
    return {g: w for g, w in sorted(tot.items()) if w}


def hadamard_bound():
    """Proposition 7.4's certificate for every affine arrangement computed so far: (max n, max entry, bound)."""
    n = max(r[0] for r in affine.RECORD)
    bound = max(r[1] ** ((r[0] + 1) / 2) for r in affine.RECORD)   # (row norm)^(n+1)
    return n, max(r[2] for r in affine.RECORD), max(r[1] for r in affine.RECORD), bound
