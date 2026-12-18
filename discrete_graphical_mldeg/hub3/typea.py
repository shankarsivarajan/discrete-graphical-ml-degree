"""Proposition 8.6: the patterns with a factor of type A contribute 54 * 2^d - 107.

On U_1 the integral is mldeg C(2,3,2,d), whose law is {0: w0, 1: w1, 2: w2} with w0 + w1 + w2 = 0, fixed by the values
1 (d = 1) and mldeg C(2,2,3,2) = 37 (d = 2). The paper takes 37 from [SivarajanSP, Table 1]; here it is recomputed as
K_{2,2}(2,2; 3,2), the row (2,3) of Table 1 at d = 2 (Proposition 5.1). The laws on U_1 cap U_2 and on the triple
intersection are those of the indicator of {1 + c + c' != 0} (and of {1 + c q + c' q' != 0}, which after the change of
coordinates y = c q, y' = c' q' is the same arrangement), computed by Proposition 7.4.
"""
from fractions import Fraction

import numpy as np

from ..engines.affine import chi_law_affine


def c232_law(value_d2):
    """{0: w0, 1: w1, 2: w2} with w0 + w1 + w2 = 0, w1 + 2 w2 = 1, w1 + 4 w2 = value_d2."""
    w2 = Fraction(value_d2 - 1, 2)
    w1 = 1 - 2 * w2
    w0 = -w1 - w2
    assert w2.denominator == 1
    return {0: int(w0), 1: int(w1), 2: int(w2)}


def nonzero_indicator_law(n_forms):
    """Law of gamma = [all of n_forms forms 1 + y + y' are nonzero] on ((C*)^2)^n_forms, by Proposition 7.4."""
    nv = 2 * n_forms
    H, kinds = [], []
    for j in range(nv):                      # coordinates in C*
        row = [0] * (nv + 1)
        row[j] = 1
        H.append(row)
        kinds.append('e')
    for f in range(n_forms):                 # y + y' = -1 counted
        row = [0] * (nv + 1)
        row[2 * f] = row[2 * f + 1] = 1
        row[-1] = -1
        H.append(row)
        kinds.append('c')
    law = chi_law_affine(np.array(H), kinds, n_forms)      # value n_forms - #(forms vanishing)
    one = law.get(n_forms, 0)
    return {g: w for g, w in {0: sum(law.values()) - one, 1: one}.items() if w}


def law(value_d2):
    c232 = c232_law(value_d2)
    pair = nonzero_indicator_law(2)          # U_1 cap U_2: (c, c') and (q3, q3')
    triple = nonzero_indicator_law(1)        # U_1 cap U_2 cap U_3: (c, c')
    tot = {}
    for lw, m in ((c232, 3), (pair, -3), (triple, 1)):
        for g, w in lw.items():
            tot[g] = tot.get(g, 0) + m * w
    return {g: w for g, w in sorted(tot.items()) if w}, c232, pair, triple
