#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FIG_NAME = "fig1_reversal_cartoon"

CELL, PITCH = 1.0, 1.12
CELL_UP = "#d6604d"
CELL_EDGE = "#606060"
GRAY = "#404040"
NOISE_COLOR = "#b2182b"
RESTORED_COLOR = "#1b7837"
FS = 7

N, S = 6, 3
X_A = 0.0
X_B = 10.6
X_O = 18.0
W_CFG = (N - 1) * PITCH + CELL
ROW_Y = (9.2, 4.6, 0.0)
XLIM = (-0.6, 24.6)
YLIM = (-1.5, 14.6)
FIG_W = 3.4
FIG_H = FIG_W * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])


def configure_plotting():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def state_after(*blocks):
    st = [0] * N
    for b in blocks:
        for q in b:
            st[q] ^= 1
    return st


def draw_cells(ax, x0, y0, state, restored=()):
    for q, up in enumerate(state):
        rest = q in restored
        ax.add_patch(Rectangle(
            (x0 + q * PITCH, y0), CELL, CELL,
            fc=CELL_UP if up else "white",
            ec=RESTORED_COLOR if rest else CELL_EDGE,
            lw=1.6 if rest else 0.6, zorder=2
        ))


def draw_bracket(ax, x0, y0, block, color, label, above, ls="-"):
    xl = x0 + block[0] * PITCH + 0.05
    xr = x0 + block[-1] * PITCH + CELL - 0.05
    if above:
        y, tick, dy, va = y0 + CELL + 0.35, -0.22, 0.10, "bottom"
    else:
        y, tick, dy, va = y0 - 0.35, 0.22, -0.10, "top"
    ax.plot([xl, xl, xr, xr], [y + tick, y, y, y + tick],
            color=color, lw=0.9, ls=ls, solid_capstyle="butt")
    ax.text(0.5 * (xl + xr), y + dy, label, ha="center", va=va,
            fontsize=FS - 0.5, color=color)


def draw_cross(ax, xc, yc, c=0.38):
    for sgn in (1, -1):
        ax.plot([xc - c, xc + c], [yc - sgn * c, yc + sgn * c],
                color=NOISE_COLOR, lw=1.4, zorder=4)


def build_rows():
    b_j = (0, 1, 2)
    b_far = (3, 4, 5)
    b_ov = (1, 2, 3)
    first = state_after(b_j)
    d = b_ov[0] - b_j[0]
    ell = S - d
    final_ov = state_after(b_j, b_ov)
    restored = tuple(sorted(set(b_j) & set(b_ov)))

    assert sum(first) == S
    assert sum(state_after(b_j, b_far)) == 2 * S
    assert sum(final_ov) == 2 * d
    assert len(restored) == ell
    assert all(final_ov[q] == 0 for q in restored)
    assert 0 < sum(first[q] for q in b_ov) < S

    rows = [
        dict(title=r"(i) Distant block, $d\geq s$",
             bk=b_far, final=state_after(b_j, b_far), restored=(),
             allowed=True, step=r"X_{b_k}",
             lines=r"e_2=2\varepsilon" + "\n" + r"weight 0",
             tag="no noise", tagcolor=GRAY),
        dict(title="(ii) Overlapping block, spin-flip drive",
             bk=b_ov, final=final_ov, restored=restored,
             allowed=True, step=r"X_{b_k}",
             lines=r"e_2=2d\,\omega_0" + "\n" + r"weight 2\ell\,\omega_0",
             tag="noise, $F>0$", tagcolor=NOISE_COLOR),
        dict(title="(iii) Overlapping block, whole-block drive",
             bk=b_ov, final=None, restored=(),
             allowed=False, step=r"B_k^\dagger\,B_k",
             lines="no second step\n" + r"on $b_k$",
             tag=r"F_{\rm L}=0", tagcolor=GRAY),
    ]
    return first, b_j, rows


def figure1(out):
    first, b_j, rows = build_rows()

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.axis("off")

    y_head = ROW_Y[0] + 3.4
    ax.text(X_A + W_CFG / 2, y_head,
            "after first flip\n" + r"e=\varepsilon, both drives",
            ha="center", va="bottom", fontsize=FS, linespacing=1.25)
    ax.text(X_B + W_CFG / 2, y_head, "after second step",
            ha="center", va="bottom", fontsize=FS)
    ax.text(X_O, y_head, "two-step path",
            ha="left", va="bottom", fontsize=FS)

    for y0, r in zip(ROW_Y, rows):
        ym = y0 + CELL / 2
        ax.text(X_A, y0 + 2.35, r["title"], ha="left", va="bottom",
                fontsize=FS, fontweight="bold")

        draw_cells(ax, X_A, y0, first)
        draw_bracket(ax, X_A, y0, b_j, GRAY, r"b_j", above=False)
        if r["allowed"]:
            draw_bracket(ax, X_A, y0, r["bk"], GRAY, r"b_k", above=True)
        else:
            draw_bracket(ax, X_A, y0, r["bk"], NOISE_COLOR, r"b_k",
                        above=True, ls="--")

        x_from, x_to = X_A + W_CFG + 0.4, X_B - 0.4
        xm = 0.5 * (x_from + x_to)
        ax.annotate("", xy=(x_to, ym), xytext=(x_from, ym),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=GRAY,
                                    mutation_scale=7))
        ax.text(xm, ym + 0.3, r["step"], ha="center", va="bottom",
                fontsize=FS - 0.5)

        if r["allowed"]:
            draw_cells(ax, X_B, y0, r["final"], restored=r["restored"])
            if r["restored"]:
                q = r["restored"]
                xc = X_B + 0.5 * (q[0] * PITCH + q[-1] * PITCH + CELL)
                ax.text(xc, y0 - 0.15, "restored", ha="center", va="top",
                        fontsize=FS - 0.5, color=RESTORED_COLOR)
        else:
            draw_cross(ax, xm, ym)
            ax.text(X_B + W_CFG / 2, ym + 0.15, "forbidden", ha="center",
                    va="bottom", fontsize=FS, fontweight="bold",
                    color=NOISE_COLOR)
            ax.text(X_B + W_CFG / 2, ym - 0.15, r"b_k partly excited",
                    ha="center", va="top", fontsize=FS - 0.5)

        ax.text(X_O, ym + 0.15, r["lines"], ha="left", va="center",
                fontsize=FS, linespacing=1.3)
        ax.text(X_O, y0 - 0.6, r["tag"], ha="left", va="top",
                fontsize=FS, fontweight="bold", color=r["tagcolor"])

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{FIG_NAME}.{ext}", bbox_inches="tight",
                    pad_inches=0.03)
    plt.close(fig)
    print(f"Written {out.resolve() / FIG_NAME}.pdf and .png")


def main():
    parser = argparse.ArgumentParser(description="Figure 1 cartoon")
    parser.add_argument("--out", default="figures_234",
                        help="output directory (default: figures_234)")
    args = parser.parse_args()
    configure_plotting()
    figure1(Path(args.out))


if __name__ == "__main__":
    main()
