#!/usr/bin/env python3
"""
check_wholeblock.py -- verifies Eqs. (K) and (wb-R) and the whole-block
rows of Table II (N = 10, s = 2, 3, 4) in the full 2^N spin space.
"""
from fractions import Fraction
import numpy as np
from fig_stroke import chain, nsr_point


def wb_check(n, s, omega0=1.0, g=1.0, u_test=1e-2):
    hb, _, h, psi0 = chain(n, s, omega0, g)
    m, eps = n - s + 1, s * omega0
    c1 = h @ hb - hb @ h
    p = 1j * c1                                    # power operator
    a_op = -(h @ c1 - c1 @ h)                      # acceleration A_wb
    a_mean = np.real(np.vdot(psi0, a_op @ psi0))
    assert np.allclose(a_op @ psi0, a_mean * psi0), "F_wb != 0"
    assert np.isclose(a_mean, 2 * eps * g**2 * m)

    hpsi = h @ psi0
    v = 1j * (a_mean * hpsi - a_op @ hpsi)         # \dot A_wb |0>
    k_num = np.real(np.vdot(v, v)) / (16 * eps**2 * g**6)
    overlap = 0.5 * np.vdot(p @ psi0, v)           # <xi_W|xi_P>/t^3
    r0_num = abs(overlap)**2 / (eps * g**2 * m * a_mean)**2
    eta_num = r0_num / (k_num / m**3)

    # analytic expressions, Eqs. (K) and (wb-R)
    mj = [sum(1 for k in range(m) if abs(k - j) < s) for j in range(m)]
    n_ov = sum(m - d for d in range(1, min(s - 1, m - 1) + 1))
    assert sum(mj) == m + 2 * n_ov
    k_th = sum(x * x for x in mj) + (s - 1) * max(m - s, 0)
    gamma2 = Fraction(k_th, m**2)
    r0_th = Fraction((m + 2 * n_ov)**2, m**4)
    eta_th = Fraction((m + 2 * n_ov)**2, m * k_th)

    assert np.isclose(k_num, k_th), (k_num, k_th)
    assert np.isclose(r0_num, float(r0_th)), (r0_num, r0_th)
    assert np.isclose(eta_num, float(eta_th)), (eta_num, eta_th)

    # finite-time cross-check of gamma_2 at small u
    _, nsr = nsr_point(h, hb, psi0, u_test / g)
    rel = abs(nsr / u_test**2 - float(gamma2)) / float(gamma2)
    assert rel < 1e-3, rel

    print(f"N={n} s={s}: K={k_th}, gamma2={gamma2}, "
          f"R0={r0_th}, eta0={eta_th}  (finite-u rel.dev. {rel:.1e})")


if __name__ == "__main__":
    for s in (2, 3, 4):
        wb_check(10, s)
    print("all whole-block checks passed")
