"""Lemma 9.6: the stratum TTT_0 via the closed curves E_u of bidegree (2,2) in P^1 x P^1.

Exact sympy computations over Q(u): the factorizations of the tangency condition for eps = -1 and eps = +1, the
restrictions of F_u to the excluded values (the 12 removed points), the elimination of x, z from F_u = F_u,x = F_u,z = 0
in the four affine charts (the only computer step of the proof), and the two reducible fibers u = 2, 1/2.
"""
import itertools

import sympy as sp

u, x, z, X, Z = sp.symbols('u x z X Z')
F = sp.expand(u**4*x**2*z**2 + u**3*x**2*z + u**3*x*z**2 + (2*u**3 - 2*u**2 + 2*u)*x*z + u*x + u*z + 1)
R = [sp.Integer(-1), -1/u**2, 1/u, -1/u]                 # finite nonzero excluded values of x and z
RP = [-1/u, -1/u**3, 1/u**2, -1/u**2]                    # finite nonzero excluded values of x z
SPECIAL = u * (u - 1) * (u + 1)


def tangency_factorizations():
    """(1 + u^2 x1)(1 + u^2 x3)(1 + u x1 x3) + eps u (1 + x1)(1 + x3)(1 + u^3 x1 x3), eps = -1 and +1."""
    lhs = lambda eps: (1 + u**2*x)*(1 + u**2*z)*(1 + u*x*z) + eps*u*(1 + x)*(1 + z)*(1 + u**3*x*z)
    minus = sp.expand(lhs(-1) - (u - 1)*(u*x - 1)*(u*z - 1)*(u**2*x*z - 1)) == 0
    plus = sp.expand(lhs(1) - (u + 1)*F) == 0
    return minus, plus


def is_unit_times(expr, target, var):
    """expr = (a unit for u notin {0, +-1}) * target, as polynomials in var."""
    q = sp.cancel(sp.together(expr) / target)
    if q.has(var):
        return False
    num, den = sp.fraction(sp.factor(q))
    return all(sp.rem(SPECIAL**8, g, u) == 0 or not g.has(u) for g, _ in sp.factor_list(num)[1] + sp.factor_list(den)[1]) \
        and q != 0


def restrictions():
    """The restrictions stated in the proof, each checked up to a unit."""
    stated = {sp.Integer(-1): (u*z - 1)*(u**2*z + 1), -1/u**2: (z + 1)*(u*z - 1), 1/u: (z + 1)*(u**2*z + 1),
              -1/u: z, sp.Integer(0): u*z + 1}
    out = {}
    for r, target in stated.items():
        out[f"x = {r}"] = is_unit_times(sp.numer(sp.together(F.subs(x, r))), target, z)
    out["x = oo (leading coefficient)"] = is_unit_times(sp.Poly(F, x).LC(), u**3*z*(u*z + 1), z)
    for rp in RP:                                        # on x z = r', only roots among the listed points
        f = sp.factor(sp.together(sp.expand(F.subs(z, rp / x) * x**2)))
        roots = {s for s in sp.solve(sp.numer(f), x)}
        ok = sp.numer(f) != 0 and all(any(sp.simplify(s - c) == 0 for c in [0] + R) for s in roots)
        out[f"x z = {rp}"] = ok
    return out


def removed_points_distinct():
    vals = [sp.Integer(-1), 1/u, -1/u**2, -1/u, sp.Integer(0)]
    for a, b in itertools.combinations(vals, 2):
        num = sp.numer(sp.together(a - b))
        if num == 0 or any(sp.rem(SPECIAL, g, u) != 0 for g, _ in sp.factor_list(num)[1] if g.has(u)):
            return False
    return True


def eliminants():
    """For each chart, the generators of the elimination ideal in Q[u] (lex Groebner basis)."""
    res = {}
    for ix, iz in itertools.product([0, 1], repeat=2):
        G = F.subs(x, 1 / X) * X**2 if ix else F.subs(x, X)
        G = G.subs(z, 1 / Z) * Z**2 if iz else G.subs(z, Z)
        G = sp.expand(G)
        B = sp.groebner([G, sp.diff(G, X), sp.diff(G, Z)], X, Z, u, order='lex')
        res[(ix, iz)] = [sp.factor(g) for g in B.exprs if not g.has(X) and not g.has(Z)]
    return res


def eliminant_ok(gens):
    """A single generator u^a (u-1)^2 (u+1)^2 (u-2)(2u-1), up to a constant."""
    if len(gens) != 1:
        return False
    g = sp.Poly(gens[0], u)
    core = sp.Poly((u - 1)**2*(u + 1)**2*(u - 2)*(2*u - 1), u)
    q, r = sp.div(g, core)
    return r.is_zero and len(q.terms()) == 1


def reducible_fibers():
    out = {}
    for u0, facs, scale in [(sp.Integer(2), [4*x*z + 2*x + 1, 4*x*z + 2*z + 1], 1),
                            (sp.Rational(1, 2), [x*z + 2*x + 4, x*z + 2*z + 4], 16)]:
        prod_ok = sp.expand(scale * F.subs(u, u0) - facs[0] * facs[1]) == 0
        smooth = all(sp.Matrix([[sp.Poly(f, x, z).coeff_monomial(x*z), sp.Poly(f, x, z).coeff_monomial(x)],
                                [sp.Poly(f, x, z).coeff_monomial(z), sp.Poly(f, x, z).coeff_monomial(1)]]).det() != 0
                     for f in facs)
        sols = sp.solve(facs, [x, z], dict=True)
        excl = [sp.Integer(0)] + [r.subs(u, u0) for r in R]
        exclp = [sp.Integer(0)] + [r.subs(u, u0) for r in RP]
        kept = all(not any(sp.simplify(s[x] - e) == 0 or sp.simplify(s[z] - e) == 0 for e in excl)
                   and not any(sp.simplify(s[x] * s[z] - e) == 0 for e in exclp) for s in sols)
        out[str(u0)] = (prod_ok, smooth, len(sols), kept)
    return out
