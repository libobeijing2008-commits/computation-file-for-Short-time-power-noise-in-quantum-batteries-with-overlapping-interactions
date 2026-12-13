#!/usr/bin/env python3
"""
Figures 1--4 and consistency checks for
"Charging Noise from Partial Spin Reversals in Quantum Batteries".

Install:
    python -m pip install numpy scipy matplotlib
Run:
    python battery_figures_234r.py
    python battery_figures_234r.py --out figures_234

Units: hbar = omega_0 = g = 1; horizontal time coordinate u = |g| t.
No LaTeX installation is needed.

Algorithms:
  1. Exact block-subset expansion of centered work/power vectors
     (block-flip drive, Sec. V of the paper).
  2. Independent sparse matrix exponential in the physical 2^N spin basis.
  3. Exact integer/rational nested commutators for F and a_2 (Table II).
  4. Finite-size short-time limit F from the exact overlap sum, Eq. (floor).
"""
import argparse
import csv
import re
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numpy.polynomial import polynomial as npoly
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import expm_multiply


COLORS = {2: "#2166ac", 3: "#d87512", 4: "#27804b", 8: "#88419d"}
PALETTE = ["#2166ac", "#d87512", "#27804b", "#88419d"]
GRAY = "#404040"
UP_COLOR = "#b2182b"
DOWN_COLOR = "#4d4d4d"
RESTORED_COLOR = "#1b7837"

# File names must match \qbfigure{...} in the .tex source.
FIG1_NAME = "fig1_partial_reversal"
FIG2_NAME = "fig2_short_time_limit"
FIG3_NAME = "fig3_size_scaling"
FIG4_NAME = "fig4_tradeoff"

# Entries of Table II (N = 10).
F_TABLE = {2: Fraction(8, 81), 3: Fraction(17, 72), 4: Fraction(39, 98)}
A2_TABLE = {2: Fraction(2177, 1458), 3: Fraction(1739, 432),
            4: Fraction(10053, 1372)}
A2_LADDER_TABLE = Fraction(5, 2)          # whole-block drive, s = 3
R0_TABLE = {2: Fraction(25, 81)**2, 3: Fraction(37, 72)**2,
            4: Fraction(71, 98)**2}


# ====================================================================
# Plotting and file helpers
# ====================================================================
def configure_plotting():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.65,
        # Math text in Computer Modern: \mathcal{N} is taken directly from
        # cmsy10 instead of a fallback font, and matches the RevTeX text.
        "mathtext.fontset": "cm",
        # Embed TrueType (Type 42) fonts instead of Type 3.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def report_pdf_fonts(path, require=None):
    """Print the fonts embedded in a PDF written by matplotlib.

    If `require` is given (e.g. "cmsy10"), warn when no embedded font name
    contains it; this signals that calligraphic glyphs may be missing.
    """
    data = Path(path).read_bytes()
    names = sorted({
        m.decode("latin-1").split("+")[-1]
        for m in re.findall(rb"/BaseFont\s*/([^\s/\[\]<>()]+)", data)
    })
    note = "  [Type 3 fonts present]" if b"/Type3" in data else ""
    print(f"  {Path(path).name}: embedded fonts {names}{note}")
    if require and not any(require in n.lower() for n in names):
        print(f"  WARNING: '{require}' not embedded in {Path(path).name}; "
              "calligraphic symbols may not display.")
    return names


def save_figure(fig, out, name, require_font=None):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight",
                    pad_inches=0.05)
    plt.close(fig)
    report_pdf_fonts(out / f"{name}.pdf", require=require_font)


def write_csv(out, filename, fields, rows):
    with (out / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


# ====================================================================
# Geometry and closed-form results
# ====================================================================
def chain_blocks(N, s):
    if not 1 <= s <= N:
        raise ValueError("Require 1 <= s <= N.")
    return [tuple(range(a, a + s)) for a in range(N - s + 1)]


def disjoint_blocks(N, k):
    if N % k:
        raise ValueError("The disjoint reference requires k to divide N.")
    return [tuple(range(a, a + k)) for a in range(0, N, k)]


def block_mask(block):
    return sum(1 << q for q in block)


def popcounts(N):
    return np.array([bin(i).count("1") for i in range(1 << N)],
                    dtype=np.int64)


def incidence(N, blocks):
    """Incidence numbers m_q and c_qp of Sec. V."""
    V = np.zeros((N, len(blocks)), dtype=np.int64)
    for j, b in enumerate(blocks):
        V[list(b), j] = 1
    return V.sum(axis=1), V @ V.T


def nsr_limit_exact(N, s):
    """Short-time limit F of the block-flip drive, Eq. (floor), O(1) cost."""
    N, s = int(N), int(s)
    if not 1 <= s <= N:
        raise ValueError("Require 1 <= s <= N.")
    M = N - s + 1
    D = min(s - 1, M - 1)
    S1 = D * (D + 1) // 2
    S2 = D * (D + 1) * (2 * D + 1) // 6
    S3 = S1 * S1
    total = M*s*s*D - (2*M*s + s*s)*S1 + (M + 2*s)*S2 - S3
    return 4 * total / (s*s*M*M)


def nsr_limit_direct(N, s):
    """Direct evaluation of the finite sum in Eq. (floor)."""
    M = N - s + 1
    D = min(s - 1, M - 1)
    total = sum((M - d)*(s - d)**2 for d in range(1, D + 1))
    return 4 * total / (s*s*M*M)


def nsr_limit_half_chain(N):
    """Eq. (half): F for s = N/2, N even."""
    return (N - 2)*(3*N - 4) / (3*N*(N + 2))


def overlapping_pairs(N, s):
    """K = number of unordered pairs of distinct overlapping blocks."""
    M = N - s + 1
    D = min(s - 1, M - 1)
    return sum(M - d for d in range(1, D + 1))


def nsr_limit_bulk(alpha):
    """Eq. (extensive), valid for 0 < alpha < 1."""
    a = np.asarray(alpha, dtype=float)
    if np.any((a <= 0) | (a >= 1)):
        raise ValueError("nsr_limit_bulk requires 0 < alpha < 1.")
    r = (1 - a) / a
    left = a*(4 - 5*a) / (3*(1 - a)**2)
    right = 2 - 4*r/3 + r*r/3
    return np.where(a <= 0.5, left, right)


def fixed_s_limit(s):
    return 2*(s - 1)*(2*s - 1) / (3*s)


def fixed_M_limit(M):
    return 2*(M - 1) / M


def r0_geometry(N, s):
    """Eq. (Rzero): ((2 C_2 - 3 s S_2) / I^2)^2."""
    blocks = chain_blocks(N, s)
    m, c = incidence(N, blocks)
    M = len(blocks)
    C2, S2 = int((c**2).sum()), int((m**2).sum())
    return Fraction(2*C2 - 3*s*S2, (s*M)**2)**2


def r0_identity(N, s):
    """R_{0+} = (3 S_2/(s M^2) - 2/M - F)^2, using C_2 = s^2 M (1 + M F/2)."""
    blocks = chain_blocks(N, s)
    m, _ = incidence(N, blocks)
    M = len(blocks)
    S2 = int((m**2).sum())
    M_minus = N - s + 1
    D = min(s - 1, M_minus - 1)
    F = Fraction(4*sum((M - d)*(s - d)**2 for d in range(1, D + 1)),
                 s*s*M*M)
    return (Fraction(3*S2, s*M*M) - Fraction(2, M) - F)**2


def mean_power_formula(N, s, theta):
    """Eq. (mean-power) with omega_0 = g = 1 and theta = 2 g t."""
    M = N - s + 1
    q = np.arange(1, N + 1)
    m = np.minimum(q, M) - np.maximum(1, q - s + 1) + 1
    return np.sin(theta) * np.sum(m * np.cos(theta)**(m - 1))


# ====================================================================
# Algorithm 1: exact block-subset vectors (block-flip drive)
# ====================================================================
def xpower_minus_one(m, u, x):
    """cos(2u)^m - 1, accurate near u = 0."""
    if abs(u) < 0.3:
        return np.expm1(m*np.log1p(-2*np.sin(u)**2))
    return x**m - 1.0


class ExactVectors:
    """
    Exact expansion on block-subset states for commuting X blocks.

    For site q with incident block set A_q (m_q = |A_q|) and a nonempty
    subset J of A_q with k = |J|, sigma_z(q,t)/2 contributes
        -i^k sin(2u)^k cos(2u)^(m_q-k) / 2
    to the coefficient of |J>. Distinct subsets are orthogonal on the
    open chain (Appendix A). Power coefficients are u-derivatives with
    their u = 0 values (P|0>) subtracted.
    """
    def __init__(self, N, blocks):
        self.N = N
        self.blocks = list(blocks)
        incident = [[j for j, b in enumerate(blocks) if q in b]
                    for q in range(N)]
        self.m = np.array([len(v) for v in incident], dtype=int)
        index, groups = {}, {}
        for ids in incident:
            m = len(ids)
            for k in range(1, m + 1):
                for J in combinations(ids, k):
                    if J not in index:
                        index[J] = len(index)
                    j = index[J]
                    cnt = groups.setdefault((k, m), {})
                    cnt[j] = cnt.get(j, 0) + 1
        self.size = len(index)
        self.groups = [
            (k, m, np.array(list(cnt), dtype=int),
             np.array(list(cnt.values()), dtype=float))
            for (k, m), cnt in groups.items()
        ]

    def evaluate(self, u):
        x, y = np.cos(2*u), np.sin(2*u)
        w = np.zeros(self.size, dtype=complex)
        p = np.zeros(self.size, dtype=complex)
        for k, m, idx, counts in self.groups:
            b = m - k
            phase = -(1j)**k
            wc = 0.5*phase*y**k*x**b
            if k == 1:
                dc = xpower_minus_one(b + 1, u, x)
            else:
                dc = k*y**(k - 1)*x**(b + 1)
            if b:
                dc = dc - b*y**(k + 1)*x**(b - 1)
            w[idx] += wc*counts
            p[idx] += phase*dc*counts
        mean_w = -0.5*np.sum(xpower_minus_one(self.m, u, x))
        mean_p = y*np.sum(self.m*x**(self.m - 1))
        return vector_metrics(w, p, float(mean_w), float(mean_p))


def vector_metrics(w, p, mean_w, mean_p):
    """Means, variances, NSRs, RS bound R_t and saturation fraction."""
    vw = float(np.vdot(w, w).real)
    vp = float(np.vdot(p, p).real)
    z = np.vdot(w, p)
    nw = vw/mean_w**2 if mean_w != 0 else np.nan
    npow = vp/mean_p**2 if mean_p != 0 else np.nan
    rhs = abs(z)**2/(mean_w*mean_p)**2 if mean_w*mean_p != 0 else np.nan
    eta = abs(z)**2/(vw*vp) if vw*vp > 0 else np.nan
    return dict(mean_w=mean_w, mean_p=mean_p, var_w=vw, var_p=vp,
                nw=nw, npow=npow, product=nw*npow, R=rhs, eta=eta,
                cov=float(z.real), overlap_imag=float(z.imag))


# ====================================================================
# Algorithm 2: physical spin basis
# ====================================================================
def drive_matrix(N, blocks, kind, dtype=float):
    """
    kind='X'      : block-flip drive  sum_j X_{b_j}
    kind='ladder' : whole-block drive sum_j (B_j + B_j^dagger)
    Bit q (0-based) set means site q+1 is up; index 0 is |0>.
    """
    dim = 1 << N
    basis = np.arange(dim, dtype=np.int64)
    rows, cols = [], []
    for block in blocks:
        mask = block_mask(block)
        if kind == "X":
            src = basis
        elif kind == "ladder":
            v = basis & mask
            src = basis[(v == 0) | (v == mask)]
        else:
            raise ValueError("Unknown drive kind.")
        rows.append(src ^ mask)
        cols.append(src)
    row, col = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(row), dtype=dtype), (row, col)),
                      shape=(dim, dim)).tocsr()


class PhysicalSpinEvolution:
    """
    Independent calculation in the full 2^N spin basis.
    H = g * drive + free_omega * H_B ;  P = i [g * drive, H_B].
    No block-subset formula is used.
    """
    def __init__(self, N, blocks, kind, free_omega=0.0, g=1.0):
        self.N = N
        dim = 1 << N
        H_drive = (g * drive_matrix(N, blocks, kind)).tocsr()
        self.nup = popcounts(N)
        self.energy = (self.nup - N/2).astype(float)
        HB = diags(self.energy, format="csr")
        self.H = (H_drive + free_omega*HB).tocsr()
        self.P = (1j*(H_drive @ HB - HB @ H_drive)).tocsr()
        self.psi0 = np.zeros(dim, dtype=complex)
        self.psi0[0] = 1
        self.p0 = self.P @ self.psi0

    def _expm(self, z, v):
        return expm_multiply(z*self.H, v)

    def state(self, u):
        return self._expm(-1j*u, self.psi0)

    def acceleration_vector(self):
        """A|0> with A = i[H, P]."""
        psi = self.psi0
        return 1j*(self.H @ (self.P @ psi) - self.P @ (self.H @ psi))

    def evaluate(self, u):
        psi = self.state(u)
        rhs_w = (self.energy - self.energy[0])*psi
        rhs_p = self.P @ psi
        wp = self._expm(1j*u, np.column_stack((rhs_w, rhs_p)))
        w = wp[:, 0].copy()
        p = wp[:, 1].copy() - self.p0
        mw, mp = float(w[0].real), float(p[0].real)
        # psi0 is basis vector 0: dropping component 0 centers the vectors.
        return vector_metrics(w[1:], p[1:], mw, mp)


def acceleration_limit(N, blocks, kind, free_omega=0.0, g=1.0):
    """F = Var(A)/<A>^2 evaluated directly in the spin basis."""
    ev = PhysicalSpinEvolution(N, blocks, kind, free_omega, g)
    a = ev.acceleration_vector()
    mean = a[0].real
    var = np.vdot(a[1:], a[1:]).real
    return var/mean**2, mean


# ====================================================================
# Algorithm 3: exact rational short-time coefficients (Table II)
# ====================================================================
def exact_short_time_coefficients(N, blocks, kind):
    """
    Exact F and a_2 in N^P_t = F + a_2 u^2 + O(u^4), with g = omega_0 = 1.

    With D_n = ad_{iH}^n(H_B), P_t = t D_2 + t^2 D_3/2 + t^3 D_4/6 + ...
    and D_n|0> = i^n w_n, where w_n is an integer vector:
        w_n = sum_k C(n,k) (-1)^(n-k) H^k E H^(n-k) |0>,  E = # up spins.
    Then
        F   = V_2 / m_1^2,
        a_2 = V_4 / m_1^2 - F m_3 / (3 m_1),
    with m_1 = <D_2>, m_3 = <D_4>, V_2 = Var(D_2) and
        V_4 = <D_3^2>/4 + Re<D_2 D_4>/3 - m_1 m_3 / 3.
    """
    H = drive_matrix(N, blocks, kind, dtype=np.int64)
    E = popcounts(N)
    dim = 1 << N
    powers = [np.zeros(dim, dtype=np.int64)]
    powers[0][0] = 1
    for _ in range(4):
        powers.append(H @ powers[-1])

    def w(n):
        out = np.zeros(dim, dtype=np.int64)
        for k in range(n + 1):
            x = E * powers[n - k]
            for _ in range(k):
                x = H @ x
            out += comb(n, k) * (-1)**(n - k) * x
        return out

    w2, w3, w4 = w(2), w(3), w(4)
    m1 = -int(w2[0])                       # <D_2> = i^2 w2[0]
    m3 = int(w4[0])                        # <D_4> = i^4 w4[0]
    V2 = int(w2 @ w2) - m1**2
    V4 = (Fraction(int(w3 @ w3), 4) - Fraction(int(w2 @ w4), 3)
          - Fraction(m1*m3, 3))
    F = Fraction(V2, m1**2)
    a2 = V4/m1**2 - F*Fraction(m3, 3*m1)
    return F, a2


def fit_quadratic(func, F, umin=2e-3, umax=3e-2, n=24, deg=4):
    """a_2 from an even fit (N - F)/u^2 = a_2 + a_4 u^2 + ..."""
    u = np.geomspace(umin, umax, n)
    y = (np.array([func(v) for v in u]) - F) / u**2
    return npoly.polyfit((u/umax)**2, y, deg)[0]


# ====================================================================
# Consistency checks of statements in the text
# ====================================================================
def consistency_checks():
    print("Consistency checks")

    # Eq. (floor): closed form vs finite sum.
    for N in range(1, 51):
        for s in range(1, N + 1):
            assert np.isclose(nsr_limit_exact(N, s), nsr_limit_direct(N, s),
                              rtol=1e-13, atol=1e-15)
    print("  Eq. (floor) closed form = finite sum, 1 <= s <= N <= 50")

    # Eq. (floor) and F_L = 0 from Var(A)/<A>^2 in the spin basis.
    for N in range(2, 10):
        for s in range(1, N + 1):
            blocks = chain_blocks(N, s)
            M = len(blocks)
            FT, mT = acceleration_limit(N, blocks, "X")
            FL, mL = acceleration_limit(N, blocks, "ladder")
            assert np.isclose(mT, 2*s*M) and np.isclose(mL, 2*s*M)
            assert np.isclose(FT, nsr_limit_exact(N, s),
                              rtol=1e-12, atol=1e-14)
            assert abs(FL) < 1e-20
    print("  Spin basis: F_flip = Eq. (floor), F_wb = 0, <A> = 2 s M, N <= 9")

    # Eq. (free): free-term correction s^2 omega_0^2 / (4 M g^2).
    for N, s in [(5, 2), (6, 2), (6, 3), (7, 3), (8, 4)]:
        blocks = chain_blocks(N, s)
        M = len(blocks)
        for g in (1.0, 0.7):
            for kind in ("X", "ladder"):
                F0, _ = acceleration_limit(N, blocks, kind, 0.0, g)
                F1, m1 = acceleration_limit(N, blocks, kind, 1.0, g)
                assert np.isclose(F1, F0 + s**2/(4*M*g**2), rtol=1e-12)
                assert np.isclose(m1, 2*s*M*g**2)
    print("  Eq. (free): F -> F + s^2 omega_0^2/(4 M g^2) for both drives")

    # Eq. (t4): energy statistics first differ at order u^4.
    T3 = PhysicalSpinEvolution(3, chain_blocks(3, 2), "X")
    L3 = PhysicalSpinEvolution(3, chain_blocks(3, 2), "ladder")
    for u in (0.1, 0.3, 0.7):
        assert np.isclose(abs(T3.state(u)[0])**2, np.cos(u)**4, atol=1e-12)
        assert np.isclose(abs(L3.state(u)[0])**2, np.cos(np.sqrt(2)*u)**2,
                          atol=1e-12)
    for N, s in [(3, 2), (5, 2), (6, 3), (8, 3), (10, 3)]:
        blocks = chain_blocks(N, s)
        T = PhysicalSpinEvolution(N, blocks, "X")
        L = PhysicalSpinEvolution(N, blocks, "ladder")
        u = np.geomspace(1e-2, 6e-2, 16)
        d = np.array([abs(T.state(v)[0])**2 - abs(L.state(v)[0])**2
                      for v in u]) / u**4
        c0 = npoly.polyfit((u/u[-1])**2, d, 3)[0]
        assert np.isclose(c0, overlapping_pairs(N, s)/3, rtol=1e-4), (N, s, c0)
    print("  Eq. (t4): p0^flip - p0^wb = K u^4/3; N=3 closed forms")

    # Scope paragraph: three-step whole-block path and noncommutation.
    ev4 = PhysicalSpinEvolution(4, chain_blocks(4, 2), "ladder")
    v1 = ev4.H @ ev4.psi0
    v2 = ev4.H @ v1
    v3 = ev4.H @ v2
    idx_1001 = (1 << 0) | (1 << 3)
    assert abs(v2[idx_1001]) == 0 and abs(v3[idx_1001]) > 0
    L1 = drive_matrix(3, [(0, 1)], "ladder")
    L2 = drive_matrix(3, [(1, 2)], "ladder")
    e = np.zeros(8)
    e[(1 << 0) | (1 << 1)] = 1                        # |110>
    target = np.zeros(8)
    target[(1 << 1) | (1 << 2)] = -1                  # -|011>
    assert np.allclose(L1 @ (L2 @ e) - L2 @ (L1 @ e), target)
    print("  |0000>->|1100>->|1111>->|1001>; [L1,L2]|110> = -|011>")

    # Eq. (half).
    for N in range(2, 1025, 2):
        assert np.isclose(nsr_limit_exact(N, N//2), nsr_limit_half_chain(N),
                          rtol=1e-12, atol=1e-15)
    vals = [round(nsr_limit_half_chain(N), 4) for N in (10, 64, 320)]
    assert vals == [0.5778, 0.9198, 0.9835], vals
    print(f"  Eq. (half): F(N=10,64,320) = {vals}")

    # C_2 identity and R_{0+}.
    for N in range(2, 31):
        for s in range(1, N + 1):
            blocks = chain_blocks(N, s)
            M = len(blocks)
            _, c = incidence(N, blocks)
            C2 = int((c**2).sum())
            assert np.isclose(C2, s*s*M*(1 + M*nsr_limit_exact(N, s)/2),
                              rtol=1e-12)
            assert r0_geometry(N, s) == r0_identity(N, s)
    for s in (2, 3, 4):
        assert r0_identity(10, s) == R0_TABLE[s]
        R = ExactVectors(10, chain_blocks(10, s)).evaluate(1e-3)["R"]
        assert np.isclose(R, float(R0_TABLE[s]), rtol=1e-3), (s, R)
    print("  C_2 = s^2 M (1 + M F/2); R_{0+} of Table II")

    # Order of limits: mean power difference at fixed theta.
    theta = 1.0
    lim = 2*np.sin(theta)/(1 - np.cos(theta))**2
    assert np.isclose(mean_power_formula(1201, 600, theta), lim, rtol=1e-12)
    print("  <P_t> -> 2 sin(theta)/(1-cos(theta))^2 for large s and M")

    # Proposition 2.
    for s in (2, 3, 4, 8):
        N = 10**7
        assert np.isclose(N*nsr_limit_exact(N, s), fixed_s_limit(s),
                          rtol=1e-5)
    for a in (0.1, 0.3, 0.5, 0.7, 0.9):
        N = 10**6
        assert np.isclose(nsr_limit_exact(N, round(a*N)),
                          float(nsr_limit_bulk(a)), rtol=1e-4)
    for M in (1, 2, 4, 12):
        N = 10**7
        assert np.isclose(nsr_limit_exact(N, N - M + 1), fixed_M_limit(M),
                          rtol=1e-5, atol=1e-12)
    a = np.linspace(1e-3, 0.999, 2000)
    fb = nsr_limit_bulk(a)
    assert np.all(np.diff(fb) > 0) and np.isclose(nsr_limit_bulk(0.5), 1.0)
    print("  Proposition 2: fixed s, extensive s, fixed M; F_inf monotone")


def table_checks(N=10):
    """Exact rational check of Table II; prints a warning on mismatch."""
    print("Table II (exact rational arithmetic, N = 10)")
    exact = {}
    for s in (2, 3, 4):
        F, a2 = exact_short_time_coefficients(N, chain_blocks(N, s), "X")
        exact[("X", s)] = (F, a2)
        assert F == F_TABLE[s], (s, F)
        status = "OK" if a2 == A2_TABLE[s] else "WARNING: update Table II"
        print(f"  Table check  block flip s={s}: F = {F}, "
              f"a2 = {a2} = {float(a2):.10f}  [{status}]")
    F, a2 = exact_short_time_coefficients(N, chain_blocks(N, 3), "ladder")
    exact[("ladder", 3)] = (F, a2)
    assert F == 0
    status = "OK" if a2 == A2_LADDER_TABLE else "WARNING: update Table II"
    print(f"  Table check  whole block s=3: F = {F}, "
          f"a2 = {a2} = {float(a2):.10f}  [{status}]")
    if exact[("X", 2)][1] != Fraction(2177, 1458):
        print("  WARNING: s=2 result differs from Appendix B benchmark.")
    return exact


# ====================================================================
# Figure 1
# ====================================================================
def _draw_spin(ax, x, y, up, color):
    dy = 0.7
    y0, y1 = (y - dy, y + dy) if up else (y + dy, y - dy)
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", lw=1.7, color=color,
                                mutation_scale=10, shrinkA=0, shrinkB=0))


def _draw_config(ax, xs, y, spins, colors=None):
    for q, (x, up) in enumerate(zip(xs, spins)):
        c = colors[q] if colors else (UP_COLOR if up else DOWN_COLOR)
        _draw_spin(ax, x, y, up, c)


def _draw_block(ax, xs, a, b, y, color, ls="-"):
    x0 = xs[a] - 0.42
    ax.add_patch(Rectangle((x0, y - 1.0), xs[b] - xs[a] + 0.84, 2.0,
                           fill=False, ec=color, lw=1.0, ls=ls))


def figure1(out):
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.25, 3.0), constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1.15, 1]))

    # (a) Second step after the same first step (N = 3, s = 2).
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 10.4)
    ax.axis("off")
    top = (3.2, 4.2, 5.2)
    left = (1.0, 2.0, 3.0)
    right = (6.1, 7.1, 8.1)
    for x, lab in zip(top, "123"):
        ax.text(x, 9.95, lab, ha="center", fontsize=7.5, color="#555555")
    _draw_config(ax, top, 8.6, (0, 0, 0))
    ax.text(6.0, 8.6, "initial state\n$e=0$", va="center", fontsize=8)
    _draw_config(ax, top, 5.6, (1, 1, 0))
    _draw_block(ax, top, 0, 1, 5.6, GRAY)
    ax.text(6.0, 5.6, "first flip, both drives\n$e=2\\omega_0$",
            va="center", fontsize=8)
    arrow = dict(arrowstyle="-|>", lw=0.9, color=GRAY, mutation_scale=8)
    ax.annotate("", xy=(2.4, 6.6), xytext=(2.4, 7.6), arrowprops=arrow)
    ax.annotate("", xy=(2.2, 3.3), xytext=(3.6, 4.4), arrowprops=arrow)
    ax.annotate("", xy=(6.6, 3.3), xytext=(4.8, 4.4),
                arrowprops=dict(arrow, color=UP_COLOR, ls="--"))
    ax.text(4.5, 3.0, "second step\non sites 2, 3", ha="center",
            va="center", fontsize=7.5, color="#555555")

    _draw_config(ax, left, 2.0, (1, 0, 1),
                 colors=(UP_COLOR, RESTORED_COLOR, UP_COLOR))
    _draw_block(ax, left, 1, 2, 2.0, GRAY)
    ax.text(2.0, 0.75, "block flip: partial reversal\n"
            "$e=2\\omega_0$, weight $2\\omega_0$",
            ha="center", va="top", fontsize=7.5)

    _draw_config(ax, right, 2.0, (1, 1, 0))
    _draw_block(ax, right, 1, 2, 2.0, UP_COLOR, ls="--")
    cx = 0.5*(right[1] + right[2])
    ax.plot([cx - 0.35, cx + 0.35], [1.5, 2.5], color=UP_COLOR, lw=1.8)
    ax.plot([cx - 0.35, cx + 0.35], [2.5, 1.5], color=UP_COLOR, lw=1.8)
    ax.text(7.1, 0.75, "whole block: forbidden\n(sites 2 and 3 differ)",
            ha="center", va="top", fontsize=7.5)
    ax.set_title("(a) Second step after the same first step", loc="left")

    # (b) Half-chain short-time limit; independent spin-basis check.
    for N in (4, 6, 8):
        blocks = chain_blocks(N, N//2)
        FT, _ = acceleration_limit(N, blocks, "X")
        FL, _ = acceleration_limit(N, blocks, "ladder")
        assert np.isclose(FT, nsr_limit_half_chain(N), rtol=1e-12)
        assert abs(FL) < 1e-20
    Nline = np.arange(4, 1025, 2)
    Nk = 2**np.arange(2, 11)
    fline = np.array([nsr_limit_half_chain(n) for n in Nline])
    fk = np.array([nsr_limit_exact(int(n), int(n)//2) for n in Nk])
    bx.semilogx(Nline, fline, color=COLORS[2], lw=1.3)
    bx.semilogx(Nk, fk, "o", ms=4, color=COLORS[2], label="block flip")
    bx.semilogx(Nline, np.zeros(len(Nline)), "--", color=GRAY, lw=1.1)
    bx.semilogx(Nk, np.zeros(len(Nk)), "s", ms=4, mfc="white", mec=GRAY,
                label="whole block")
    bx.axhline(1, color=COLORS[2], ls=":", lw=0.9)
    bx.text(1.3e2, 1.03, r"$F\to1$", fontsize=8, color=COLORS[2])
    bx.set(xlabel=r"Number of sites $N$", ylabel=r"$F$", ylim=(-0.06, 1.12))
    bx.set_title(r"(b) Blocks spanning half the chain, $s=N/2$", loc="left")
    bx.legend(frameon=False, loc="center right")

    save_figure(fig, out, FIG1_NAME)
    write_csv(out, f"{FIG1_NAME}.csv",
              ("N", "s", "F_spin_flip", "F_whole_block"),
              [(int(n), int(n)//2, f, 0.0) for n, f in zip(Nline, fline)])
    print("Fig 1 written")


# ====================================================================
# Figure 2
# ====================================================================
def figure2(out, exact):
    N = 10
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 2.95),
                                 constrained_layout=True)
    ulin = np.linspace(1e-3, 0.2, 200)
    ulog = np.geomspace(1e-3, 0.2, 200)
    ucheck = np.linspace(0.02, 0.2, 10)
    rows = []

    for s in (2, 3, 4):
        blocks = chain_blocks(N, s)
        ex = ExactVectors(N, blocks)
        ph = PhysicalSpinEvolution(N, blocks, "X")
        F = nsr_limit_exact(N, s)
        nlin = np.array([ex.evaluate(u)["npow"] for u in ulin])
        nlog = np.array([ex.evaluate(u)["npow"] for u in ulog])
        nex = np.array([ex.evaluate(u)["npow"] for u in ucheck])
        nph = np.array([ph.evaluate(u)["npow"] for u in ucheck])
        np.testing.assert_allclose(nph, nex, rtol=2e-7)

        a2_fit = fit_quadratic(lambda v: ex.evaluate(v)["npow"], F)
        a2_exact = float(exact[("X", s)][1])
        assert np.isclose(a2_fit, a2_exact, rtol=1e-6), (s, a2_fit)
        print(f"  Fig 2 fit  block flip s={s}: a2 = {a2_fit:.8f} "
              f"(exact {a2_exact:.8f})")

        ax.plot(ulin, nlin, color=COLORS[s], label=rf"block flip, $s={s}$")
        ax.plot(ucheck, nph, "o", mfc="white", mec=COLORS[s], ms=4)
        ax.axhline(F, color=COLORS[s], ls=":", lw=0.9)
        bx.loglog(ulog, np.abs(nlog - F), color=COLORS[s],
                  label=rf"$s={s}$")
        rows += [("spin_flip", s, u, n) for u, n in zip(ulin, nlin)]

    phL = PhysicalSpinEvolution(N, chain_blocks(N, 3), "ladder")
    nL = np.array([phL.evaluate(u)["npow"] for u in ulin])
    a2L_fit = fit_quadratic(lambda v: phL.evaluate(v)["npow"], 0.0)
    a2L_exact = float(exact[("ladder", 3)][1])
    assert np.isclose(a2L_fit, a2L_exact, rtol=1e-6), a2L_fit
    print(f"  Fig 2 fit  whole block s=3: a2 = {a2L_fit:.8f} "
          f"(exact {a2L_exact:.8f})")
    ax.plot(ulin, nL, "--", color=GRAY, label=r"whole block, $s=3$")
    rows += [("whole_block", 3, u, n) for u, n in zip(ulin, nL)]

    bx.loglog(ulog, 0.4*ulog**2, "--", color=GRAY, lw=1.0,
              label="slope 2")
    ax.set(xlabel=r"$u=|g|t$",
           ylabel=r"Power-difference NSR $\mathcal{N}^{\mathcal{P}}_t$",
           xlim=(0, 0.2))
    ax.set_ylim(bottom=0)
    bx.set(xlabel=r"$u=|g|t$",
           ylabel=r"$|\mathcal{N}^{\mathcal{P}}_t-F|$")
    ax.set_title("(a)", loc="left")
    bx.set_title("(b)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    bx.legend(frameon=False, loc="upper left")

    save_figure(fig, out, FIG2_NAME, require_font="cmsy10")
    write_csv(out, f"{FIG2_NAME}.csv", ("drive", "s", "u", "NSR_power"),
              rows)
    print("Fig 2 written")


# ====================================================================
# Figure 3
# ====================================================================
def figure3(out):
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.25, 2.55),
                                     constrained_layout=True)
    rows = []

    # (a) Fixed block length.
    for s in (2, 3, 4, 8):
        Ns = np.unique(np.geomspace(s + 1, 3000, 90).astype(int))
        Ns = Ns[Ns > s]
        y = np.array([n*nsr_limit_exact(n, s) for n in Ns])
        ax.semilogx(Ns, y, color=COLORS[s], label=rf"$s={s}$")
        ax.axhline(fixed_s_limit(s), color=COLORS[s], ls=":", lw=0.9)
        rows += [("fixed_s", s, int(n), v) for n, v in zip(Ns, y)]
    ax.set(xlabel=r"$N$", ylabel=r"$NF$")
    ax.set_title(r"(a) Fixed $s$", loc="left")
    ax.legend(frameon=False, loc="lower right", ncol=2)

    # (b) Extensive block length.
    for color, N in zip(PALETTE, (24, 80, 320)):
        s = np.arange(1, N + 1)
        F = np.array([nsr_limit_exact(N, si) for si in s])
        style = "-o" if N == 24 else "-"
        bx.plot(s/N, F, style, ms=2.5, lw=1.1, color=color,
                label=rf"$N={N}$")
        rows += [("alpha", N, int(si), v) for si, v in zip(s, F)]
    a = np.linspace(1e-3, 0.999, 500)
    bx.plot(a, nsr_limit_bulk(a), color="k", lw=1.4,
            label=r"$F_\infty(\alpha)$")
    bx.plot(1, 2, "o", mfc="white", mec="k", ms=5, zorder=5, clip_on=False)
    bx.plot(1, 0, "*", color="k", ms=7, zorder=5, clip_on=False)
    bx.set(xlabel=r"$\alpha=s/N$", ylabel=r"$F$", xlim=(0, 1.03),
           ylim=(-0.08, 2.15))
    bx.set_title(r"(b) $s/N$ fixed", loc="left")
    bx.legend(frameon=False, loc="upper left")

    # (c) Fixed number of blocks.
    for color, M in zip(PALETTE, (1, 2, 4, 12)):
        Ns = np.unique(np.geomspace(M, 3000, 90).astype(int))
        Ns = Ns[Ns >= M]
        F = np.array([nsr_limit_exact(n, n - M + 1) for n in Ns])
        cx.semilogx(Ns, F, color=color, label=rf"$M={M}$")
        cx.axhline(fixed_M_limit(M), color=color, ls=":", lw=0.9)
        rows += [("fixed_M", M, int(n), v) for n, v in zip(Ns, F)]
    cx.set(xlabel=r"$N$", ylabel=r"$F$", ylim=(-0.08, 2.1))
    cx.set_title(r"(c) Fixed $M$", loc="left")
    cx.legend(frameon=False, loc="upper left", ncol=2)

    save_figure(fig, out, FIG3_NAME)
    write_csv(out, f"{FIG3_NAME}.csv", ("panel", "param", "N_or_s", "value"),
              rows)
    print("Fig 3 written")


# ====================================================================
# Figure 4
# ====================================================================
def figure4(out):
    N = 10
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 2.95),
                                 constrained_layout=True)
    u = np.geomspace(2e-3, 0.3, 200)
    ucheck = np.geomspace(3e-3, 0.25, 10)
    rows = []

    # (a) N = 10, s = 3.
    s = 3
    blocks = chain_blocks(N, s)
    M = len(blocks)
    F = nsr_limit_exact(N, s)
    R0 = float(R0_TABLE[s])
    ex = ExactVectors(N, blocks)
    ph = PhysicalSpinEvolution(N, blocks, "X")
    data = [ex.evaluate(v) for v in u]
    prod = np.array([d["product"] for d in data])
    R = np.array([d["R"] for d in data])
    chk_ex = [ex.evaluate(v) for v in ucheck]
    chk_ph = [ph.evaluate(v) for v in ucheck]
    for key in ("product", "R", "eta"):
        np.testing.assert_allclose([d[key] for d in chk_ph],
                                   [d[key] for d in chk_ex], rtol=3e-7)
    assert max(abs(d["overlap_imag"]) for d in chk_ph) < 1e-12

    ax.loglog(u, prod, color=COLORS[3],
              label=r"$\mathcal{N}^{\mathcal{W}}_t\mathcal{N}^{\mathcal{P}}_t$")
    ax.loglog(u, R, color=COLORS[8], label=r"bound $R_t$")
    ax.loglog(u, F/(M*u**2), "--", color=GRAY, lw=1.0,
              label=r"$F/(Mu^2)$")
    ax.axhline(R0, ls=":", color=GRAY, lw=1.0, label=r"$R_{0^+}$")
    ax.loglog(ucheck, [d["product"] for d in chk_ph], "o", mfc="white",
              mec=COLORS[3], ms=4)
    ax.loglog(ucheck, [d["R"] for d in chk_ph], "o", mfc="white",
              mec=COLORS[8], ms=4)
    ax.set(xlabel=r"$u=|g|t$", ylabel="NSR product and bound")
    ax.set_title(r"(a) $N=10$, $s=3$", loc="left")
    ax.legend(frameon=False, loc="upper right")
    rows += [("product", s, v, p, r) for v, p, r in zip(u, prod, R)]

    # (b) Saturation fraction.
    ushort = u[u < 0.06]
    for s in (2, 3, 4):
        blocks = chain_blocks(N, s)
        M = len(blocks)
        F = nsr_limit_exact(N, s)
        R0 = float(R0_TABLE[s])
        ex = ExactVectors(N, blocks)
        eta = np.array([ex.evaluate(v)["eta"] for v in u])
        guide = M*R0/F
        assert np.isclose(ex.evaluate(1e-3)["eta"], guide*1e-6, rtol=1e-2)
        bx.loglog(u, eta, color=COLORS[s], label=rf"$s={s}$")
        bx.loglog(ushort, guide*ushort**2, ":", color=COLORS[s], lw=0.9)
        rows += [("eta", s, v, e, np.nan) for v, e in zip(u, eta)]
    exd = ExactVectors(N, disjoint_blocks(N, 2))
    eta_d = np.array([exd.evaluate(v)["eta"] for v in u])
    np.testing.assert_allclose(eta_d, 1.0, rtol=1e-9)
    bx.loglog(u, eta_d, "--", color=GRAY, label=r"disjoint, $s^{\prime}=2$")
    rows += [("eta_disjoint", 2, v, e, np.nan) for v, e in zip(u, eta_d)]
    bx.set(xlabel=r"$u=|g|t$", ylabel=r"Saturation fraction $\eta_t$",
           ylim=(1e-5, 2))
    bx.set_title("(b)", loc="left")
    bx.legend(frameon=False, loc="lower right")

    save_figure(fig, out, FIG4_NAME, require_font="cmsy10")
    write_csv(out, f"{FIG4_NAME}.csv", ("quantity", "s_or_k", "u",
                                        "value", "bound_R"), rows)
    print("Fig 4 written")


# ====================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out", default="figures_234",
                        help="output directory (default: figures_234)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    configure_plotting()
    consistency_checks()
    exact = table_checks()
    figure1(out)
    figure2(out, exact)
    figure3(out)
    figure4(out)
    print(f"All figures written to {out.resolve()}")


if __name__ == "__main__":
    main()