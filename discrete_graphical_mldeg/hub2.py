"""Section 5: K_{2,N} with hubs of sizes 2 and d, middles X_1..X_N; slice at the hub of size d.

Coordinates on Phi'_H: c (coordinate 0) and q_{ik}, k = 1..X_i - 1 (q_{i0} = 1). By Proposition 5.1,
    gamma = (N - 1) e_N(m) - e_{N-1}(m) + 2 - Pi,
where m_i is the number of distinct q_{ik} and Pi the number of distinct tuples (p_i) in prod_i P_i with prod p_i = c.
gamma depends on the set of characters q_{ik}/q_{ik'} and c^{-1} prod_i q_{i tau_i} equal to 1, so its law is computed
by Proposition 7.3, and mldeg = (-1)^(1 + sum(X_i - 1)) sum_s omega(s) s^d (equation (2)).
"""
import itertools
from math import prod

from .engines.flats import chi_law_flats


def esym(ms, k):
    return sum(prod(c) for c in itertools.combinations(ms, k))


def characters(Xs):
    off = [1 + sum(X - 1 for X in Xs[:i]) for i in range(len(Xs))]
    n = 1 + sum(X - 1 for X in Xs)

    def qvec(i, k):
        v = [0] * n
        if k:
            v[off[i] + k - 1] = 1
        return v

    L, info = [], []
    for i, X in enumerate(Xs):
        for k, k2 in itertools.combinations(range(X), 2):
            L.append(tuple(a - b for a, b in zip(qvec(i, k2), qvec(i, k))))
            info.append(("eq", i, k, k2))
    for tau in itertools.product(*[range(X) for X in Xs]):
        v = [0] * n
        v[0] = -1
        for i, k in enumerate(tau):
            v = [a + b for a, b in zip(v, qvec(i, k))]
        L.append(tuple(v))
        info.append(("tup", tau))
    return n, L, info


def gamma_of(Xs, info):
    """Proposition 5.1 as a function of the set R of characters equal to 1."""
    N = len(Xs)

    def F(R):
        par = {}

        def find(x):
            while par.get(x, x) != x:
                x = par[x]
            return x

        for j in R:
            if info[j][0] == "eq":
                _, i, k, k2 = info[j]
                a, b = find((i, k)), find((i, k2))
                if a != b:
                    par[a] = b
        ms = [len({find((i, k)) for k in range(X)}) for i, X in enumerate(Xs)]
        Pi = len({tuple(find((i, k)) for i, k in enumerate(info[j][1])) for j in R if info[j][0] == "tup"})
        return (N - 1) * prod(ms) - esym(ms, N - 1) + 2 - Pi

    return F


def law(Xs):
    n, L, info = characters(Xs)
    return chi_law_flats(L, n, gamma_of(Xs, info)), n


def mldeg(Xs, d, omega=None):
    if omega is None:
        omega, _ = law(Xs)
    return (-1) ** (1 + sum(X - 1 for X in Xs)) * sum(w * s ** d for s, w in omega.items())


def binary_hub_formula(Xs):
    """mldeg at d = 2 from [SivarajanSP, Cor. 7.8]: 3(N-1) prod Q_i - 3 e_{N-1}(Q) + 4, Q_i = 2^X_i - 1."""
    Q = [2 ** X - 1 for X in Xs]
    return 3 * (len(Xs) - 1) * prod(Q) - 3 * esym(Q, len(Xs) - 1) + 4
