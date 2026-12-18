"""Used only by the independent checks. Exact gamma(T) = -chi({f_T != 0} in (C*)^3) for 2x2x2 tensors, f_T = sum_x T_x t^x1 r^x2 s^x3, evaluated over F_p
(char p large) with no point counting: gamma = -chi(C_A) - chi(C_B) + chi(C_A cap C_B), f = A(t,r) + s B(t,r).
Write A = L0(t) + r L1(t), B = M0(t) + r M1(t), R = L0 M1 - L1 M0. Projecting to t:
  chi(C_A)      = chi{t in C*: L0 L1 != 0}            (0 if L0 or L1 is identically 0)
  chi(C_A cap B) = chi{t in C*: L0 L1 != 0, R(t) = 0} + #{t in C*: L0 = L1 = 0, M0 M1 != 0}   (A not identically 0)
Roots of R are counted over the algebraic closure through the discriminant, so no field extension is needed.
T is an int array of shape (2,2,2,M) (vectorised over the last axis)."""
import numpy as np


def _lin_root(a0, a1, p):
    """Root in F_p^* of a0 + a1 t, and a mask saying whether it exists."""
    ok = (a0 != 0) & (a1 != 0)
    inv = np.where(a1 != 0, pow_vec(a1, p - 2, p), 0)
    return (-a0 * inv) % p, ok


def pow_vec(a, e, p):
    a = a % p; r = np.ones_like(a); b = a.copy()
    while e:
        if e & 1: r = r * b % p
        b = b * b % p; e >>= 1
    return r


def _chi_pair(a0, a1, b0, b1, p):
    """chi{t in C*: (a0+a1 t)(b0+b1 t) != 0}; 0 if either factor is identically zero. Also returns the roots."""
    za, oka = _lin_root(a0, a1, p); zb, okb = _lin_root(b0, b1, p)
    n = oka.astype(np.int64) + okb - (oka & okb & (za == zb))
    dead = ((a0 == 0) & (a1 == 0)) | ((b0 == 0) & (b1 == 0))
    return np.where(dead, 0, -n), (za, oka), (zb, okb)


def gamma(T, p):
    T = T % p
    L0 = (T[0, 0, 0], T[1, 0, 0]); L1 = (T[0, 1, 0], T[1, 1, 0])
    M0 = (T[0, 0, 1], T[1, 0, 1]); M1 = (T[0, 1, 1], T[1, 1, 1])
    chiA, (z0, ok0), (z1, ok1) = _chi_pair(*L0, *L1, p)
    chiB, _, _ = _chi_pair(*M0, *M1, p)
    Azero = (L0[0] == 0) & (L0[1] == 0) & (L1[0] == 0) & (L1[1] == 0)
    Bzero = (M0[0] == 0) & (M0[1] == 0) & (M1[0] == 0) & (M1[1] == 0)
    deadA = ((L0[0] == 0) & (L0[1] == 0)) | ((L1[0] == 0) & (L1[1] == 0))
    # R = r0 + r1 t + r2 t^2
    r0 = (L0[0] * M1[0] - L1[0] * M0[0]) % p
    r1 = (L0[0] * M1[1] + L0[1] * M1[0] - L1[0] * M0[1] - L1[1] * M0[0]) % p
    r2 = (L0[1] * M1[1] - L1[1] * M0[1]) % p
    Rzero = (r0 == 0) & (r1 == 0) & (r2 == 0)
    disc = (r1 * r1 - 4 * r0 * r2) % p
    nroots = np.where(r2 != 0, np.where(disc != 0, 2, 1), np.where(r1 != 0, 1, 0))
    Rat = lambda t: (r0 + r1 * t + r2 * t % p * t) % p
    excl = (r0 == 0).astype(np.int64)                              # t = 0
    excl += ok0 & (Rat(z0) == 0)
    excl += ok1 & (Rat(z1) == 0) & ~(ok0 & (z0 == z1))
    term1 = np.where(deadA, 0, np.where(Rzero, chiA, nroots - excl))
    # term2: t in C* with L0(t) = L1(t) = 0 and M0 M1 != 0 (A not identically zero)
    L0z = (L0[0] == 0) & (L0[1] == 0); L1z = (L1[0] == 0) & (L1[1] == 0)
    t0 = np.where(L0z, z1, z0)
    has = np.where(L0z, ok1, np.where(L1z, ok0, ok0 & ok1 & (z0 == z1)))
    Mv = lambda m, t: (m[0] + m[1] * t) % p
    term2 = (has & (Mv(M0, t0) != 0) & (Mv(M1, t0) != 0)).astype(np.int64)
    chiAB = np.where(Azero, chiB, np.where(Bzero, chiA, term1 + term2))
    return -chiA - chiB + chiAB


def segre(c, q1, q2, q3, p):
    """Segre-torus tensor c * q^x, shape (2,2,2,M)."""
    o = np.ones_like(c)
    v = [np.stack([o, q]) for q in (q1, q2, q3)]
    return c[None, None, None] * v[0][:, None, None] * v[1][None, :, None] * v[2][None, None, :] % p
