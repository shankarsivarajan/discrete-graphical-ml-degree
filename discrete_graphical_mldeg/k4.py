"""Section 9: K_4(X; e, 2, 2) for e = 2 (Theorem 9.3) and e = 3 (Theorem 9.4, Lemma 9.5).

mldeg K_4(X; e, 2, 2) = -sum_s W_e(s) s^X (equation (6)). Every number below is an exact Euler characteristic taken from
the proofs; this module redoes their arithmetic (the deductions of TGG_0 and GGG_0 from the incidences, the fiber
counts over c, and the assembly), so a typo in any printed number shows up as a failed check. The one computer-algebra
step (Lemma 9.6) is in n3.py.
"""
from collections import Counter

CHI_C_MINUS_01 = -1            # chi(C* - {1})
CHI_C_MINUS_0PM1 = -2          # chi(C - {0, 1, -1})
CHI_B = -2                     # Lemma 9.2: chi(B)
CHI_D = -4                     # Lemma 9.2(3): chi(D_c)
CHI_G = 5                      # Lemma 9.2(3): chi of type G


def mldeg(W, X):
    return -sum(v * s ** X for s, v in W.items())


def W2():
    """Proof of Theorem 9.3."""
    W = Counter()
    for ka, xa in {1: 1, 2: -1}.items():                 # c = 1: each coordinate of g_1 equals 1 or not
        for kb, xb in {1: 1, 2: -1}.items():
            W[ka * kb] += xa * xb
    W[2] += CHI_C_MINUS_01                               # c != 1, g_1 = 1
    for s, f in [(4, CHI_B), (5, CHI_D), (6, CHI_G)]:    # c != 1, types B, T, G
        W[s] += CHI_C_MINUS_01 * f
    return {s: v for s, v in sorted(W.items()) if v}


def strata():
    """Lemma 9.5: (gamma, chi) of the twelve strata of the k = 3 locus, from the fiber computations in its proof."""
    S = {}
    S["BBB"] = (6, CHI_C_MINUS_01 * (2 * (-1) * (-2)))                       # [BBB]_c = 4
    bbt_c = 2 * CHI_D
    S["BBT"] = (7, 3 * bbt_c * CHI_C_MINUS_01)
    btt_c, btt_m1 = -12, -8                                                  # 8 (or 6) points removed from P^1, twice
    assert btt_c == 2 * (2 - 8) and btt_m1 == 2 * (2 - 6)
    S["BTT"] = (8, 3 * (btt_c * CHI_C_MINUS_0PM1 + btt_m1))
    bbstar = CHI_B * (CHI_B - 1)
    bbg_c = bbstar - 4 - bbt_c                                               # [BBG] = [BB*] - [BBB] - [BBT]
    S["BBG"] = (8, 3 * bbg_c * CHI_C_MINUS_01)
    btstar = CHI_B * CHI_D
    btg_c, btg_m1 = btstar - bbt_c - btt_c, btstar - bbt_c - btt_m1
    S["BTG"] = (9, 6 * (btg_c * CHI_C_MINUS_0PM1 + btg_m1))
    bstarstar = CHI_B * (0 - 1 - 1)                                          # chi(B) chi((C*)^2 - {1, g_1})
    bgg_c = bstarstar - bbstar - btstar - bbg_c - btg_c
    bgg_m1 = bstarstar - bbstar - btstar - bbg_c - btg_m1
    S["BGG"] = (10, 3 * (bgg_c * CHI_C_MINUS_0PM1 + bgg_m1))
    S["TTT0"] = (9, -12 * CHI_C_MINUS_0PM1 + 2 + 2)                         # Lemma 9.6
    chi_M = CHI_C_MINUS_01 * (-4) * (-5)
    typeB = (-12) * CHI_C_MINUS_0PM1 + (-8)
    S["TTG0"] = (10, 3 * (chi_M - typeB - S["TTT0"][1]))                     # Lemma 9.6
    S["TGG1"] = (10, 3 * (CHI_D * CHI_D) * CHI_C_MINUS_01)
    incidence = (-1) * (-2) * (-3) * (-4)                                    # chi(I) = TGG_1 + GGG_1
    S["GGG1"] = (11, incidence - S["TGG1"][1])
    nT = {"BBT": 1, "BTT": 2, "TTT0": 3, "BTG": 1, "TTG0": 2, "TGG1": 1}
    tangent_incidence = 3 * (CHI_C_MINUS_01 * CHI_D * (-2))                  # 3 * (-8)
    S["TGG0"] = (11, tangent_incidence - sum(nT[k] * S[k][1] for k in nT))
    k3_locus = CHI_C_MINUS_01 * (0 - 1) * (0 - 2)                            # chi of the k = 3 locus
    S["GGG0"] = (12, k3_locus - sum(v for _, v in S.values()))
    return S, {"btt": (btt_c, btt_m1), "bbg": bbg_c, "btg": (btg_c, btg_m1), "bgg": (bgg_c, bgg_m1), "M": chi_M,
               "typeB": typeB, "incidence": incidence, "tangent_incidence": tangent_incidence, "k3": k3_locus}


def W3():
    """Proof of Theorem 9.4: c = 1, then c != 1 with k <= 2, then the strata of Lemma 9.5."""
    W = Counter()
    ck = {1: 1, 2: -3, 3: 2}
    c1 = Counter()
    for ka, xa in ck.items():
        for kb, xb in ck.items():
            c1[ka * kb] += xa * xb
    W.update(c1)
    W[2] += CHI_C_MINUS_01                                                    # k = 1
    k2 = Counter({4: 3 * CHI_B * CHI_C_MINUS_01, 5: 3 * CHI_D * CHI_C_MINUS_01, 6: 3 * CHI_G * CHI_C_MINUS_01})
    W.update(k2)
    S, _ = strata()
    for s, v in S.values():
        W[s] += v
    clean = lambda c: {s: v for s, v in sorted(c.items()) if v}
    return clean(W), clean(c1), clean(k2)
