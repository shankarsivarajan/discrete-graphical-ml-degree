"""Command line: maximum likelihood degrees from the laws of the paper, and the verification of those laws.

    python -m discrete_graphical_mldeg hub2 X1,...,XN [d]   K_{2,N}(2,d; X_1..X_N): the formula in d, or its value (Table 1 rows are
                                            stored; other middles are computed by Proposition 7.3, small N only)
    python -m discrete_graphical_mldeg hub3 [d]             K_{2,3}(3,d) with binary middles (Theorem 8.1)
    python -m discrete_graphical_mldeg k4 e [X]             K_4(X; e,2,2) for e = 2, 3 (Theorems 9.3, 9.4)
    python -m discrete_graphical_mldeg table [d1 d2]        all the stored families for d (or X) = d1..d2 (default 1..6)
    python -m discrete_graphical_mldeg verify [T ...]       recompute the laws by the methods of the proofs (default: all)
    python -m discrete_graphical_mldeg check [T ...]        the independent checks described in the paper (default: all)
    python -m discrete_graphical_mldeg list                 the targets of verify and check, with the statements and running times

Option: --recount (check fp-fits: recompute the stored point counts first, about 15 minutes).
"""
import json
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def stored():
    def ints(d):
        return {int(k): v for k, v in d.items() if not k.startswith("_")}
    raw = json.loads((DATA / "laws.json").read_text())
    hub2 = {tuple(int(a) for a in k.split(",")): ints(v) for k, v in raw["hub2"].items() if not k.startswith("_")}
    h3 = raw["hub3"]
    hub3 = {"pieces": {k: (v["orbit"], ints(v["law"])) for k, v in h3["pieces"].items()},
            "lambda2": ints(h3["lambda2"]), "c232": ints(h3["c232"]), "total": ints(h3["total"]),
            "values": ints(h3["values"])}
    k = raw["k4"]
    k4 = {"W2": ints(k["W2"]), "W3": ints(k["W3"]), "strata": {s: tuple(v) for s, v in k["strata"].items()},
          "values2": ints(k["values2"]), "values3": ints(k["values3"])}
    return hub2, hub3, k4


def formula(law, sign, var):
    """sign * sum_s law[s] s^var for var >= 1, as a string (the term s = 0 vanishes)."""
    out = []
    for s, w in sorted(law.items(), reverse=True):
        a = sign * w
        if s == 0 or a == 0:
            continue
        body = f"{abs(a)}" if s == 1 else (f"{s}^{var}" if abs(a) == 1 else f"{abs(a)}*{s}^{var}")
        out.append(("-" if a < 0 else "+", body))
    text = " ".join(f"{sg} {b}" for sg, b in out)
    return text[2:] if text.startswith("+ ") else "-" + text[2:]


def value(law, sign, d):
    return sign * sum(w * s ** d for s, w in law.items())


# ------------------------------------------------------------------ verification
class Report:
    def __init__(self):
        self.results = []

    def check(self, label, ok, detail=""):
        self.results.append(bool(ok))
        print(f"  {'ok  ' if ok else 'FAIL'}  {label}" + ("" if ok or not detail else f"\n        {detail}"),
              flush=True)

    @staticmethod
    def log(msg):
        print(f"        {msg}", flush=True)


def v_engines(c, log, o):
    import numpy as np
    from .engines.affine import brute_law_affine, chi_law_affine
    from .engines.flats import chi_law_flats
    from .engines.toric import brute_law, chi_law
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(200):
        n = int(rng.integers(1, 4))
        m = int(rng.integers(n, n + 5))
        A = rng.integers(-1, 2, size=(m, n))
        A[rng.random((m, n)) < 0.1] *= 2
        kinds = ['e' if rng.random() < 0.5 else 'c' for _ in range(m)]
        bad += chi_law(A, kinds, 6) != brute_law(A, kinds, 6)
    c("Proposition 7.2: the toric engine equals the sum over all subsets, 200 random arrangements", bad == 0,
      f"{bad} mismatches")
    bad = 0
    for _ in range(60):
        n = int(rng.integers(1, 5))
        m = int(rng.integers(1, 11))
        H = rng.integers(-1, 2, size=(m, n + 1))
        H = H[np.any(H[:, :-1], axis=1)]
        if len(H) == 0:
            continue
        kinds = ['e' if rng.random() < 0.5 else 'c' for _ in range(len(H))]
        bad += chi_law_affine(H, kinds, 5) != brute_law_affine(H, kinds, 5)
    c("Proposition 7.4: the affine engine (over F_varpi) equals the sum over all consistent subsets (over Q), "
      "60 random arrangements", bad == 0, f"{bad} mismatches")
    bad = 0
    for _ in range(40):
        n = int(rng.integers(1, 3))
        m = int(rng.integers(n, n + 4))
        A = rng.integers(-1, 2, size=(m, n))
        kinds = ['e' if rng.random() < 0.5 else 'c' for _ in range(m)]
        L = [tuple(int(x) for x in r) for r in A]

        def F(R, kinds=kinds):
            return None if any(kinds[j] == 'e' for j in R) else 6 - sum(1 for j in R if kinds[j] == 'c')
        bad += chi_law_flats(L, n, F) != chi_law(A, kinds, 6)
    c("Proposition 7.3: the flat-lattice engine agrees with Proposition 7.2 on its integrands, 40 random "
      "arrangements", bad == 0, f"{bad} mismatches")


def v_hub2(c, log, o):
    from . import hub2
    H2, _, _ = stored()
    for Xs, law in H2.items():
        t = time.time()
        got, n = hub2.law(list(Xs))
        sign = (-1) ** (1 + sum(X - 1 for X in Xs))
        c(f"Table 1, row {Xs}: law of gamma (Proposition 5.1, Proposition 7.3, {time.time() - t:.0f} s)", got == law,
          f"got {got}")
        log(f"mldeg = {formula(got, sign, 'd')};  d = 2, 3, 4: {[value(got, sign, d) for d in (2, 3, 4)]}")
        c(f"Table 1, row {Xs}: sum of the law is 0 (dim Phi'_H = {n} > 0)", sum(got.values()) == 0)
        c(f"Table 1, row {Xs}: d = 1 gives 1", value(got, sign, 1) == 1)


def v_hub3(c, log, o):
    from .engines.affine import P
    from .hub3 import assemble
    _, H3, _ = stored()
    t = time.time()
    pieces, extra = assemble.pieces(log)
    log(f"({time.time() - t:.0f} s)")
    c("Proposition 8.3(1): GHZ main piece, 343 boundary cases (Proposition 7.2), with the factor 1/2",
      extra["ghz_cases"] == 343 and pieces["DDD-GHZ"] == H3["pieces"]["DDD-GHZ"][1], f"got {pieces['DDD-GHZ']}")
    c("Proposition 8.3(2): W main piece, 27 boundary cases (Proposition 7.4)",
      extra["w_cases"] == 27 and pieces["DDD-W"] == H3["pieces"]["DDD-W"][1], f"got {pieces['DDD-W']}")
    c("Proposition 8.4: pattern (D,D,P12), GHZ and W parts", pieces["D,D,P12"] == H3["pieces"]["D,D,P12"][1],
      f"got {pieces['D,D,P12']}")
    for name, item in [("D,P12,P12", "(1), (2)"), ("P12,P12,P13", "(3)"), ("D,P12,P13", "(4)"),
                       ("P12,P13,P23", "(5)")]:
        c(f"Proposition 8.5{item}: pattern ({name})", pieces[name] == H3["pieces"][name][1], f"got {pieces[name]}")
    c("Proposition 8.5(6): Lambda_2 by the two-term model (Proposition 7.2), pattern (P12,P12,P12) = -Lambda_2",
      extra["lambda2"] == H3["lambda2"] and pieces["P12,P12,P12"] == H3["pieces"]["P12,P12,P12"][1],
      f"got {extra['lambda2']}")
    c("Proposition 8.6: mldeg C(2,2,3,2) = 37, recomputed as row (2,3) of Table 1 at d = 2", extra["c232_d2"] == 37)
    c("Proposition 8.6: law {0: 17, 1: -35, 2: 18} on U_1, {1: 1, 0: -1} on the double and triple intersections",
      extra["c232"] == H3["c232"] and extra["pair"] == {0: -1, 1: 1} and extra["triple"] == {0: -1, 1: 1})
    c("Proposition 8.6: type A contributes 54 * 2^d - 107", pieces["type-A"] == H3["pieces"]["type-A"][1],
      f"got {pieces['type-A']}")
    n, entry, norm2, bound = assemble.hadamard_bound()
    c(f"Proposition 7.4 applies: every affine arrangement has n <= {n}, entries in {{-1, 0, 1}}, at most {norm2} "
      f"nonzero entries per row, so all minors are at most {round(bound)} < varpi = {P}",
      n <= 7 and entry == 1 and norm2 <= 5 and bound < P)
    sums = {k: sum(v.values()) for k, v in pieces.items()}
    c("Section 8.5: each law sums to 0 except the main pieces, whose sums 8 and -8 cancel",
      sums["DDD-GHZ"] == 8 and sums["DDD-W"] == -8 and all(s == 0 for k, s in sums.items() if not k.startswith("DDD")),
      f"sums {sums}")
    orbits = {k: v[0] for k, v in H3["pieces"].items()}
    tot = assemble.total(pieces, orbits)
    c("Table 2 and Theorem 8.1: omega = sum of the pieces with their orbit sizes", tot == H3["total"], f"got {tot}")
    log(f"mldeg K_2,3(3,d) = {formula(tot, 1, 'd')}")
    vals = {d: value(tot, 1, d) for d in (1, 2, 3)}
    c(f"Theorem 8.1: d = 1, 2, 3 give {list(vals.values())}", vals == H3["values"])


def v_k4(c, log, o):
    from . import k4
    _, _, K4 = stored()
    W2 = k4.W2()
    c("Theorem 9.3: W_2 from the c = 1 and c != 1 parts, Lemma 9.2", W2 == K4["W2"], f"got {W2}")
    c(f"Theorem 9.3: X = 1..4 give {[k4.mldeg(W2, X) for X in range(1, 5)]}",
      {X: k4.mldeg(W2, X) for X in range(1, 5)} == K4["values2"])
    log(f"mldeg K_4(X;2,2,2) = {formula(W2, -1, 'X')}")
    S, aux = k4.strata()
    c("Lemma 9.5: [BBG]_c = 10, [BTG]_c = 28 (24 at c = -1), [BGG]_c = -48 (-44 at c = -1)",
      aux["bbg"] == 10 and aux["btg"] == (28, 24) and aux["bgg"] == (-48, -44))
    c("Lemma 9.5: chi(I) = 24, tangent incidence = -24, chi of the k = 3 locus = -2",
      aux["incidence"] == 24 and aux["tangent_incidence"] == -24 and aux["k3"] == -2)
    c("Lemma 9.6 (arithmetic): chi(M) = -20, type-B part 16, chi(TTT_0) = 28, chi(TTG_0) = -192",
      aux["M"] == -20 and aux["typeB"] == 16 and S["TTT0"][1] == 28 and S["TTG0"][1] == -192)
    for name, (g, x) in K4["strata"].items():
        c(f"Lemma 9.5: stratum {name}: gamma = {g}, chi = {x}", S[name] == (g, x), f"got {S[name]}")
    W3, c1, k2 = k4.W3()
    c("Theorem 9.4: c = 1 part {1:1, 2:-6, 3:4, 4:9, 6:-12, 9:4}", c1 == {1: 1, 2: -6, 3: 4, 4: 9, 6: -12, 9: 4})
    c("Theorem 9.4: k = 2 part {4:6, 5:12, 6:-15}", k2 == {4: 6, 5: 12, 6: -15})
    c("Theorem 9.4: W_3, with sum 0 = chi((C*)^5)", W3 == K4["W3"] and sum(W3.values()) == 0, f"got {W3}")
    log(f"mldeg K_4(X;3,2,2) = {formula(W3, -1, 'X')}")
    c(f"Theorem 9.4: X = 1..5 give {[k4.mldeg(W3, X) for X in range(1, 6)]}",
      {X: k4.mldeg(W3, X) for X in range(1, 6)} == K4["values3"])


def v_n3(c, log, o):
    from . import n3
    minus, plus = n3.tangency_factorizations()
    c("Lemma 9.6: for eps = -1 the condition is (u-1)(u x1 - 1)(u x3 - 1)(u^2 x1 x3 - 1)", minus)
    c("Lemma 9.6: for eps = +1 the condition is (u+1) F_u", plus)
    for k, ok in n3.restrictions().items():
        c(f"Lemma 9.6: restriction of F_u to {k} as stated (up to units for u notin {{0, +-1}})", ok)
    c("Lemma 9.6: the six values -1, 1/u, -1/u^2, -1/u, 0, oo are distinct for u notin {0, +-1}",
      n3.removed_points_distinct())
    t = time.time()
    el = n3.eliminants()
    log(f"Groebner bases ({time.time() - t:.0f} s): " + "; ".join(f"chart {k}: {v}" for k, v in el.items()))
    c("Lemma 9.6: in each chart the elimination ideal is generated by u^a (u-1)^2 (u+1)^2 (u-2)(2u-1)",
      all(n3.eliminant_ok(v) for v in el.values()))
    for u0, (prod_ok, smooth, npts, kept) in n3.reducible_fibers().items():
        c(f"Lemma 9.6: u = {u0}: F_u factors as stated into two smooth (1,1) curves meeting in {npts} points, "
          "not removed", prod_ok and smooth and npts == 2 and kept)


VERIFY = {
    "engines": ("Propositions 7.2, 7.3, 7.4: the three engines against sums over all subsets", "10 seconds", v_engines),
    "hub2": ("Proposition 5.1, Table 1: K_2,N(2,d) by the flat lattice (Proposition 7.3)", "3 minutes", v_hub2),
    "hub3": ("Propositions 8.3-8.6, Table 2, Theorem 8.1: K_2,3(3,d)", "5 minutes", v_hub3),
    "k4": ("Theorems 9.3, 9.4, Lemma 9.5: the arithmetic of the strata and the laws W_2, W_3", "seconds", v_k4),
    "n3": ("Lemma 9.6: factorizations, removed points, Groebner elimination, reducible fibers", "seconds", v_n3),
}


# ------------------------------------------------------------------ independent checks
def c_boundary(c, log, o):
    from . import checks
    n, bad = checks.ghz_random()
    c(f"Lemma 6.2: gamma = 6 - P + L - C on {n} random GHZ configurations over F_1009", bad == 0, f"{bad} mismatches")
    n, bad = checks.w_random()
    c(f"Lemma 6.3: gamma = 5 - P + L - C on {n} random W configurations over F_1009", bad == 0, f"{bad} mismatches")


def c_fp_models(c, log, o):
    from . import checks
    for p in (7, 11):
        for pat, (model, orig) in checks.model_counts(p).items():
            c(f"Section 8.5: p = {p}, the model of ({pat}) has the point counts of its stratum, value by value",
              model == orig, f"model {dict(sorted(model.items()))} stratum {dict(sorted(orig.items()))}")


def c_fp_fits(c, log, o):
    from . import checks
    _, H3, _ = stored()
    fits = checks.fitted_laws(checks.stratum_counts(o["recount"], log))
    typeA = {}
    for pat, (orb, law, stable, primes) in fits.items():
        name = ",".join(pat)
        c(f"Section 8.5: ({name}), orbit {orb}: fit through p = {primes[0]}..{primes[-1]} is integral and stable "
          "under dropping either end", stable)
        if "A" in pat:
            for g, w in law.items():
                typeA[g] = typeA.get(g, 0) + orb * w
        else:
            c(f"Section 8.5: ({name}): fitted law equals Table 2", law == H3["pieces"][name][1], f"fit {law}")
    typeA = {g: w for g, w in sorted(typeA.items()) if w}
    c("Section 8.5: the orbits with a factor of type A sum to the last row of Table 2",
      typeA == H3["pieces"]["type-A"][1], f"fit {typeA}")


def c_lambda2(c, log, o):
    from . import checks
    _, H3, _ = stored()
    lam = checks.lambda2_flats()
    c("Proposition 8.5(6): Lambda_2 also by Proposition 7.3, as the hub-2 slice of K_2,3 restricted to m_i = 2",
      lam == H3["lambda2"], f"got {lam}")


def c_k4_counts(c, log, o):
    from sympy import primerange
    from . import checks
    bad = []
    primes = list(primerange(17, 410))
    for p in primes:
        ttt, ttg, ttt_fit, ttg_fit = checks.k4_counts(p)
        if ttt != ttt_fit or ttg != ttg_fit:
            bad.append(p)
    c(f"Remark 9.7: #TTT_0(F_p) = p^2 - 12p + 36 + chi_-3(p) + T(p) for the {len(primes)} primes 17 <= p <= 409 "
      "(and the analogous fit for TTG_0)", not bad, f"fails at {bad}")


def c_values(c, log, o):
    from math import comb, factorial
    from . import hub2
    H2, H3, K4 = stored()
    tot = H3["total"]
    c("Section 8: d = 1 gives 1 (delete the vertex with one state; a tree, [SivarajanSP])", value(tot, 1, 1) == 1)
    c("Section 8: d = 2 gives 1261 = mldeg K_2,3(2,3), row (2,2,2) of Table 1 at d = 3",
      value(tot, 1, 2) == 1261 == value(H2[(2, 2, 2)], (-1) ** (1 + 3), 3))
    c("Section 9: K_4(1;3,2,2) = 7, the triangle (3,2,2) [SivarajanSP]", value(K4["W3"], -1, 1) == 7)
    c("Section 9: K_4(2;3,2,2) = K_4(3;2,2,2) = 411 by Theorem 9.3",
      value(K4["W3"], -1, 2) == value(K4["W2"], -1, 3) == 411)

    def stir(n, k):
        return sum((-1) ** (k - j) * comb(k, j) * j ** n for j in range(k + 1)) // factorial(k)

    def c4(J, K, L):       # [SivarajanSP, Thm. 6.1]
        return sum((-1) ** (J + L + s + t + pi) * stir(J, s) * stir(L, t) * comb(s, pi) * comb(t, pi) * factorial(pi)
                   * factorial(s + t - pi - 1) * ((s - 1) * (t - 1) + 1 - pi) ** K
                   for s in range(1, J + 1) for t in range(1, L + 1) for pi in range(min(s, t) + 1))
    for Xs, law in H2.items():
        sign = (-1) ** (1 + sum(X - 1 for X in Xs))
        if len(Xs) == 2:
            ok = all(value(law, sign, d) == c4(Xs[0], d, Xs[1]) for d in range(1, 8))
            c(f"Section 5: row {Xs} of Table 1 is the four-cycle C(2,{Xs[0]},d,{Xs[1]}) of [SivarajanSP, Thm. 6.1], "
              "d = 1..7", ok)
        c(f"Section 5: row {Xs} at d = 2 equals 3(N-1) prod Q_i - 3 e_N-1(Q) + 4 [SivarajanSP, Cor. 7.8]",
          value(law, sign, 2) == hub2.binary_hub_formula(list(Xs)))


CHECK = {
    "boundary": ("Section 8.5: Lemmas 6.2 and 6.3 against a direct computation of gamma on random tensors",
                 "seconds", c_boundary),
    "fp-models": ("Section 8.5: the models of Propositions 8.4 and 8.5(1)-(5) have the point counts of their strata, "
                  "p = 7, 11", "1 minute", c_fp_models),
    "fp-fits": ("Section 8.5: the laws of twelve orbits from polynomial fits of point counts, 7 <= p <= 31 (stored; "
                "--recount: 15 minutes)", "seconds", c_fp_fits),
    "lambda2": ("Proposition 8.5(6): Lambda_2 by Proposition 7.3", "10 seconds", c_lambda2),
    "k4-counts": ("Remark 9.7: point counts of TTT_0 and TTG_0 for 17 <= p <= 409", "1 minute", c_k4_counts),
    "values": ("Sections 5, 8, 9: the values stated as consistency checks, and Table 1 against [SivarajanSP]",
               "seconds", c_values),
}


def run(kind, names, opts):
    table = VERIFY if kind == "verify" else CHECK
    names = names or list(table)
    unknown = [n for n in names if n not in table]
    if unknown:
        sys.exit(f"unknown {kind} target(s) {', '.join(unknown)}; see `python -m discrete_graphical_mldeg list`")
    rep = Report()
    t0 = time.time()
    for name in names:
        what, _, fn = table[name]
        print(f"{kind} {name}: {what}", flush=True)
        t = time.time()
        fn(rep.check, rep.log, opts)
        print(f"        ({time.time() - t:.0f} s)", flush=True)
    n, ok = len(rep.results), sum(rep.results)
    print(f"{ok}/{n} {'checks' if kind == 'check' else 'statements'} passed ({time.time() - t0:.0f} s)")
    return ok == n


# ------------------------------------------------------------------ lookups
def show_hub2(Xs, d):
    H2, _, _ = stored()
    sign = (-1) ** (1 + sum(X - 1 for X in Xs))
    key = tuple(sorted(Xs))
    if key in H2:
        law, src = H2[key], "Table 1"
    else:
        from . import hub2
        law, _ = hub2.law(list(key))
        src = "computed by Propositions 5.1 and 7.3"
    name = f"K_2,{len(Xs)}(2,d; {','.join(map(str, Xs))})"
    if d is None:
        print(f"mldeg {name} = {formula(law, sign, 'd')}   (d >= 1)\n  law {law} ({src})")
    else:
        print(f"mldeg {name.replace('d;', f'{d};')} = {value(law, sign, d)}\n  ({src} and equation (2))")


def show_hub3(d):
    _, H3, _ = stored()
    if d is None:
        print(f"mldeg K_2,3(3,d) = {formula(H3['total'], 1, 'd')}   (d >= 1; Theorem 8.1)")
    else:
        print(f"mldeg K_2,3(3,{d}) = {value(H3['total'], 1, d)}   (Theorem 8.1)")


def show_k4(e, X):
    _, _, K4 = stored()
    if e not in (2, 3):
        sys.exit("only e = 2 (Theorem 9.3) and e = 3 (Theorem 9.4) are known")
    W = K4["W2"] if e == 2 else K4["W3"]
    thm = "Theorem 9.3" if e == 2 else "Theorem 9.4"
    if X is None:
        print(f"mldeg K_4(X;{e},2,2) = {formula(W, -1, 'X')}   (X >= 1; {thm})")
    else:
        print(f"mldeg K_4({X};{e},2,2) = {value(W, -1, X)}   ({thm})")


def show_table(d1, d2):
    H2, H3, K4 = stored()
    rows = [(f"K_2,{len(Xs)}(2,d; {','.join(map(str, Xs))})", law, (-1) ** (1 + sum(X - 1 for X in Xs)))
            for Xs, law in H2.items()]
    rows += [("K_2,3(3,d)", H3["total"], 1), ("K_4(d;2,2,2)", K4["W2"], -1), ("K_4(d;3,2,2)", K4["W3"], -1)]
    width = max(len(str(value(law, s, d2))) for _, law, s in rows) + 2
    print(f"{'model':24s}" + "".join(f"{'d = ' + str(d):>{width}}" for d in range(d1, d2 + 1)))
    for name, law, s in rows:
        print(f"{name:24s}" + "".join(f"{value(law, s, d):>{width}d}" for d in range(d1, d2 + 1)))


def show_list():
    for kind, table in (("verify", VERIFY), ("check", CHECK)):
        print(f"python -m discrete_graphical_mldeg {kind} TARGET")
        for name, (what, tm, _) in table.items():
            print(f"  {name:10s} {tm:>12s}   {what}")
        print()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {"recount": "--recount" in argv}
    argv = [a for a in argv if a != "--recount"]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    num = lambda i: int(rest[i]) if len(rest) > i else None
    if cmd == "hub2" and rest:
        Xs = [int(a) for a in rest[0].split(",")]
        if min(Xs) < 2:
            sys.exit("the middle vertices must have at least 2 states")
        show_hub2(Xs, num(1))
    elif cmd == "hub3":
        show_hub3(num(0))
    elif cmd == "k4" and rest:
        show_k4(num(0), num(1))
    elif cmd == "table":
        d1, d2 = (num(0), num(1)) if len(rest) == 2 else (1, 6)
        show_table(d1, d2)
    elif cmd == "list":
        show_list()
    elif cmd in ("verify", "check"):
        sys.exit(0 if run(cmd, rest, opts) else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
