#!/usr/bin/env python3
"""
fig_stroke.py  --  Fig. 3 of "Charging noise from partial spin reversals
in quantum batteries".

Exact power-difference NSR for N = 3, s = 2 along the first charging
stroke, as a function of the stored-energy fraction w [Eq. (stroke)].
Curves: analytic expressions.  Open symbols: independent evolution in the
full 2^3-dimensional spin space.  The script asserts that both agree.

Output: fig_stroke.pdf (and fig_stroke.png for preview).
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

OMEGA0 = 1.0
G = 1.0

# single-qubit basis: index 0 = |down>, index 1 = |up>
SZ = np.diag([-1.0, 1.0])
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
SP = np.array([[0.0, 0.0], [1.0, 0.0]])   # sigma_+ = |up><down|
ID = np.eye(2)


def site_op(ops, n):
    """Tensor product over n sites; ops maps site index -> 2x2 matrix."""
    out = np.array([[1.0]])
    for q in range(n):
        out = np.kron(out, ops.get(q, ID))
    return out


def chain(n, s, omega0=OMEGA0, g=G):
    """Return H_B, H_flip, H_wb and |0> = |down...down> for an open chain."""
    m = n - s + 1
    hb = 0.5 * omega0 * sum(site_op({q: SZ}, n) for q in range(n))
    hflip = g * sum(site_op({q: SX for q in range(j, j + s)}, n)
                    for j in range(m))
    bdag = sum(site_op({q: SP for q in range(j, j + s)}, n)
               for j in range(m))
    hwb = g * (bdag + bdag.T)
    psi0 = np.zeros(2 ** n, dtype=complex)
    psi0[0] = 1.0
    return hb, hflip, hwb, psi0


def evolve(h, t):
    evals, vecs = np.linalg.eigh(h)
    return vecs @ np.diag(np.exp(-1j * evals * t)) @ vecs.conj().T


def nsr_point(h, hb, psi0, t):
    """Deposited energy <W_t> and NSR of the power difference at time t."""
    p = 1j * (h @ hb - hb @ h)                 # P = i[H, H_B]
    u = evolve(h, t)
    psit = u @ psi0
    e0 = np.real(np.vdot(psi0, hb @ psi0))
    mean_w = np.real(np.vdot(psit, hb @ psit)) - e0
    xi = u.conj().T @ (p @ psit) - p @ psi0    # (P(t) - P)|0>
    mean_p = np.real(np.vdot(psi0, xi))
    centered = xi - mean_p * psi0              # avoids cancellation
    var_p = np.real(np.vdot(centered, centered))
    return mean_w, var_p / mean_p ** 2


# ---- analytic results, Eq. (stroke) -------------------------------------
def nsr_flip(w):
    return w / (1 - w) + (1 + np.sqrt(1 - w)) / (8 * (1 - w) ** 1.5)


def nsr_wb(w):
    return w / (1 - w)


# times at which a prescribed w is reached (first stroke)
def t_flip(w):                    # w = 1 - cos^4(g t)
    return np.arccos((1 - w) ** 0.25) / G


def t_wb(w):                      # w = sin^2(sqrt(2) g t)
    return np.arcsin(np.sqrt(w)) / (np.sqrt(2) * G)


def spin_space_points(w_targets):
    hb, hflip, hwb, psi0 = chain(3, 2)
    e_unit = 2 * OMEGA0
    out = {}
    for name, h, tfun, ref in (("flip", hflip, t_flip, nsr_flip),
                               ("wb", hwb, t_wb, nsr_wb)):
        ws, ns = [], []
        for w in w_targets:
            mean_w, nsr = nsr_point(h, hb, psi0, tfun(w))
            ws.append(mean_w / e_unit)
            ns.append(nsr)
        ws, ns = np.array(ws), np.array(ns)
        assert np.allclose(ws, w_targets, atol=1e-10), name
        assert np.allclose(ns, ref(ws), rtol=1e-9), name
        print(f"{name:>4s}: max |numeric - Eq.(stroke)| = "
              f"{np.max(np.abs(ns - ref(ws))):.2e}")
        out[name] = (ws, ns)
    return out


def main():
    mpl.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.6,
    })

    w = np.linspace(0.0, 0.8, 400)
    pts = spin_space_points(np.linspace(0.05, 0.8, 9))

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(w, nsr_flip(w), color="C0", lw=1.4, label="block flip")
    ax.plot(w, nsr_wb(w), color="C3", lw=1.4, ls="--", label="whole block")
    ax.plot(w, nsr_flip(w) - nsr_wb(w), color="k", lw=1.1, ls=":",
            label="difference")
    ax.plot(*pts["flip"], "o", mfc="none", mec="C0", ms=4, mew=0.8,
            label="full spin space")
    ax.plot(*pts["wb"], "s", mfc="none", mec="C3", ms=3.6, mew=0.8)
    ax.plot([0.0], [0.25], "o", color="k", ms=3.5, clip_on=False,
            zorder=5)
    ax.annotate(r"$F_{\rm flip}=1/4$", xy=(0.0, 0.25),
                xytext=(0.08, 1.15), fontsize=7.5,
                arrowprops=dict(arrowstyle="-", lw=0.6))

    ax.set_xlim(0.0, 0.8)
    ax.set_ylim(0.0, 6.5)
    ax.set_xlabel(r"stored-energy fraction $w$")
    ax.set_ylabel(r"power-difference NSR $\mathcal{N}^{\mathcal{P}}_t$")
    ax.legend(loc="upper left", frameon=False, handlelength=2.2)

    fig.tight_layout(pad=0.3)
    fig.savefig("fig_stroke.pdf", bbox_inches="tight")
    fig.savefig("fig_stroke.png", dpi=300, bbox_inches="tight")
    print("saved fig_stroke.pdf")


if __name__ == "__main__":
    main()
