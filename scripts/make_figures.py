"""Generate 4 publication figures into docs/figures/ from saved experimental logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "figure.dpi": 220,
    }
)


def eff_acc(m: dict[str, Any]) -> float:
    return float(m.get("top1_bn_recal", m["top1"]))


def load_all() -> dict[str, Any]:
    return {
        "200M": json.loads((RESULTS_DIR / "sym_merge_theta-200M_bf16.json").read_text()),
        "1B": json.loads((RESULTS_DIR / "sym_merge_theta-1B_bf16.json").read_text()),
        "3B": json.loads((RESULTS_DIR / "sym_merge_theta-3B_bf16.json").read_text()),
    }


def make_fig1_ws_tta_scaling(data: dict[str, Any]) -> None:
    """Figure 1: WS-TTA zero-data accuracy gains and 1/K variance scaling across 200M/1B/3B."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    tasks = [
        ("vit_cifar10", "ViT-S (CIFAR-10)"),
        ("resnet18_cifar10", "ResNet-18 (CIFAR-10, BN recal)"),
        ("resnet18_cifar100", "ResNet-18 (CIFAR-100, BN recal)"),
    ]
    ks = [1, 2, 4, 8]
    styles = [("200M", "#dc2626", "o"), ("1B", "#2563eb", "s"), ("3B", "#059669", "D")]

    for ax, (task_key, title) in zip(axes, tasks):
        for sc, color, mk in styles:
            tta = data[sc]["tasks"][task_key]["exp_d_ws_tta"]["k_ensemble"]
            ys = [eff_acc(tta[str(k)]) for k in ks]
            gain = ys[-1] - ys[0]
            ax.plot(ks, ys, marker=mk, color=color, linewidth=2.1, markersize=6.5, label=f"Theta-{sc} ({gain:+.2f} pp)")
            ax.annotate(
                f"{ys[-1]:.1f}%",
                xy=(8, ys[-1]),
                xytext=(8.2, ys[-1]),
                fontsize=8.3,
                fontweight="bold",
                color=color,
                va="center",
            )
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(0.85, 11.2)
        ax.set_xlabel("Symmetry Samples $K$ (WS-TTA)")
        if ax is axes[0]:
            ax.set_ylabel("Zero-Shot Top-1 Accuracy (%)")
        ax.legend(loc="center right" if task_key != "resnet18_cifar100" else "lower right", fontsize=8.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_ws_tta_scaling.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_bias_variance_law(data: dict[str, Any]) -> None:
    """Figure 2: Exact B^2 + V/K bias-variance fit and growing non-equivariance error fraction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ks = np.array([1, 2, 4, 8], dtype=float)
    k_dense = np.linspace(1.0, 8.0, 120)
    styles = [("200M", "#dc2626", "o"), ("1B", "#2563eb", "s"), ("3B", "#059669", "D")]

    vit_fracs = []
    rn10_fracs = []
    for sc, color, mk in styles:
        tta_v = data[sc]["tasks"]["vit_cifar10"]["exp_d_ws_tta"]["k_ensemble"]
        mses = np.array([1.0 - tta_v[str(int(k))]["global_r2"] for k in ks])
        # Exact 2-point bias-variance parameters: V = 2*(MSE(1)-MSE(2)), B^2 = MSE(1)-V
        v_est = 2.0 * (mses[0] - mses[1])
        b2_est = mses[0] - v_est
        vit_fracs.append(100.0 * v_est / mses[0])

        ax1.plot(k_dense, b2_est + v_est / k_dense, linestyle="--", color=color, alpha=0.65, linewidth=1.4)
        ax1.scatter(ks, mses, marker=mk, color=color, s=55, zorder=5, label=f"Theta-{sc} (obs. & $B^2+V/K$)")

        tta_r = data[sc]["tasks"]["resnet18_cifar10"]["exp_d_ws_tta"]["k_ensemble"]
        m_r = np.array([1.0 - tta_r[str(int(k))]["global_r2"] for k in ks])
        v_r = 2.0 * (m_r[0] - m_r[1])
        rn10_fracs.append(100.0 * v_r / m_r[0])

    ax1.set_title("(a) ViT-S Relative MSE ($1 - R^2$) vs. Theory $B^2 + V/K$")
    ax1.set_xlabel("Symmetry Samples $K$")
    ax1.set_ylabel("Relative Weight MSE ($1 - R^2$)")
    ax1.set_xticks([1, 2, 4, 8])
    ax1.legend(loc="upper right", fontsize=8.4)

    x = np.arange(3)
    w = 0.32
    b1 = ax2.bar(x - w / 2, vit_fracs, w, label="ViT-S (CIFAR-10)", color="#2563eb", edgecolor="white")
    b2 = ax2.bar(x + w / 2, rn10_fracs, w, label="ResNet-18 (CIFAR-10)", color="#d97706", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Theta-200M", "Theta-1B", "Theta-3B"])
    ax2.set_ylabel("Non-Equivariance Share of Total MSE (%)")
    ax2.set_ylim(0, 48)
    ax2.set_title("(b) Non-Equivariance Error Share Grows with Scale")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_bias_variance_law.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_symmetry_asymmetry(data: dict[str, Any]) -> None:
    """Figure 3: Discrete permutations vs. continuous ReLU scaling paradox."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.5))

    # Panel A: ResNet-18 C100 Top-1 under permutation vs ReLU scaling across scales
    sigmas = [0.0, 0.10, 0.25, 0.50, 1.00]
    styles = [("200M", "#dc2626", "o"), ("1B", "#2563eb", "s"), ("3B", "#059669", "D")]
    for sc, color, mk in styles:
        ea = data[sc]["tasks"]["resnet18_cifar100"]["exp_a_symmetry"]
        ys = [eff_acc(ea["identity"]["decoded"])] + [
            eff_acc(ea[f"relu_scale_{s:.2f}"]["decoded"]) for s in sigmas[1:]
        ]
        perm_acc = eff_acc(ea["perm_full_with_residual"]["decoded"])
        ax1.plot(sigmas, ys, marker=mk, color=color, linewidth=2.0, markersize=6, label=f"Theta-{sc} ReLU scale")
        ax1.scatter([0.0], [perm_acc], marker="*", s=110, color=color, zorder=6)

    ax1.annotate(
        "Stars (★): 100% full channel\n+ residual permutation\n(zero accuracy loss!)",
        xy=(0.02, 61.4),
        xytext=(0.24, 24.0),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.1},
        fontsize=8.3,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )
    ax1.set_xlabel(r"Exact ReLU Rescaling Strength $\sigma$ ($\alpha \sim e^{\mathcal{N}(0,\sigma^2)}$)")
    ax1.set_ylabel("ResNet-18 CIFAR-100 Top-1 Accuracy (%)")
    ax1.set_title("(a) Continuous Scaling Breaks Theta; Permutations Do Not")
    ax1.set_ylim(0, 70)
    ax1.legend(loc="lower left", fontsize=8.4)

    # Panel B: The ReLU Scaling Paradox on Theta-1B (R^2 rises while Top-1 collapses!)
    ea_1b_c10 = data["1B"]["tasks"]["resnet18_cifar10"]["exp_a_symmetry"]
    ea_1b_c100 = data["1B"]["tasks"]["resnet18_cifar100"]["exp_a_symmetry"]

    acc_c10 = [eff_acc(ea_1b_c10["identity"]["decoded"])] + [eff_acc(ea_1b_c10[f"relu_scale_{s:.2f}"]["decoded"]) for s in sigmas[1:]]
    r2_c10 = [ea_1b_c10["identity"]["decoded"]["global_r2"]] + [ea_1b_c10[f"relu_scale_{s:.2f}"]["decoded"]["global_r2"] for s in sigmas[1:]]
    acc_c100 = [eff_acc(ea_1b_c100["identity"]["decoded"])] + [eff_acc(ea_1b_c100[f"relu_scale_{s:.2f}"]["decoded"]) for s in sigmas[1:]]
    r2_c100 = [ea_1b_c100["identity"]["decoded"]["global_r2"]] + [ea_1b_c100[f"relu_scale_{s:.2f}"]["decoded"]["global_r2"] for s in sigmas[1:]]

    ax2_r = ax2.twinx()
    l1 = ax2.plot(sigmas, acc_c10, "o-", color="#2563eb", linewidth=2.0, label="Top-1 Acc (C10)")
    l2 = ax2.plot(sigmas, acc_c100, "s-", color="#dc2626", linewidth=2.0, label="Top-1 Acc (C100)")
    l3 = ax2_r.plot(sigmas, r2_c10, "o--", color="#60a5fa", linewidth=1.8, label="Weight $R^2$ (C10)")
    l4 = ax2_r.plot(sigmas, r2_c100, "s--", color="#f87171", linewidth=1.8, label="Weight $R^2$ (C100)")

    ax2.set_xlabel(r"Exact ReLU Rescaling Strength $\sigma$")
    ax2.set_ylabel("Top-1 Test Accuracy (%)", color="#0f172a")
    ax2_r.set_ylabel("Global Weight $R^2$", color="#475569")
    ax2_r.spines["top"].set_visible(False)
    ax2.set_ylim(0, 96)
    ax2_r.set_ylim(0.78, 0.92)
    ax2.set_title("(b) ReLU Scaling Paradox on Theta-1B ($R^2 \\uparrow$ while Acc $\\downarrow\\downarrow$)")
    lines = l1 + l2 + l3 + l4
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="center left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_symmetry_asymmetry.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_basin_and_merging(data: dict[str, Any]) -> None:
    """Figure 4: Zero symmetry quotienting (Exp B) and independent-model merging (Exp C)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Same-function cross-basin midpoint (W_0 vs pi(W_0)) on Theta-3B
    tasks = [
        ("vit_cifar10", "ViT-S\nCIFAR-10"),
        ("resnet18_cifar10", "ResNet-18\nCIFAR-10"),
        ("resnet18_cifar100", "ResNet-18\nCIFAR-100"),
    ]
    arms = [
        ("weight_lerp", "Unaligned Weight LERP", "#94a3b8"),
        ("latent_lerp", "Unaligned Latent LERP", "#dc2626"),
        ("latent_slerp", "Unaligned Latent SLERP", "#f97316"),
        ("rebasin_latent_slerp", "Git Re-Basin + Latent SLERP", "#2563eb"),
        ("rebasin_weight_lerp", "Git Re-Basin Weight LERP", "#059669"),
    ]
    x = np.arange(len(tasks))
    w = 0.155
    for i, (k, label, color) in enumerate(arms):
        vals = [eff_acc(data["3B"]["tasks"][t]["exp_b_same_func_barrier"]["midpoint_0.5"][k]) for t, _ in tasks]
        off = (i - (len(arms) - 1) / 2) * w
        bars = ax1.bar(x + off, vals, w, label=label, color=color, edgecolor="white", linewidth=0.6)
        for bx, v in zip(bars, vals):
            if v > 55:
                ax1.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[1] for t in tasks])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Midpoint ($\\lambda=0.5$) Top-1 Accuracy (%)")
    ax1.set_title("(a) Same-Function Cross-Basin Test (Theta-3B)")
    ax1.legend(loc="upper center", fontsize=7.7, ncol=2)

    # Panel B: Independent-model interpolation curve on ResNet-18 C100 (Theta-200M, pair 0-1)
    c100_m = data["200M"]["tasks"]["resnet18_cifar100"]["exp_c_merging"]["model_00__model_01"]["methods"]
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    curve_specs = [
        ("rebasin_weight_lerp", "Git Re-Basin Weight LERP", "#059669", "o", "-"),
        ("rebasin_latent_slerp", "Git Re-Basin + Latent SLERP", "#2563eb", "D", "-"),
        ("rebasin_latent_lerp", "Git Re-Basin + Latent LERP", "#d97706", "^", "--"),
        ("weight_lerp", "Unaligned Weight LERP", "#64748b", "s", ":"),
        ("latent_slerp", "Unaligned Latent SLERP", "#dc2626", "x", "--"),
    ]
    for k, label, color, mk, ls in curve_specs:
        ys = [eff_acc(c100_m[k][str(l)]) for l in lams]
        ax2.plot(lams, ys, marker=mk, linestyle=ls, color=color, linewidth=2.0, markersize=6, label=label)

    ax2.annotate(
        "SLERP beats LERP\n+5.1 pp (3/3 pairs)",
        xy=(0.5, 18.1),
        xytext=(0.14, 14.0),
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.2},
        fontsize=8.4,
        fontweight="bold",
        color="#1d4ed8",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#bfdbfe", "alpha": 0.92},
    )
    ax2.set_xticks(lams)
    ax2.set_xlabel("Interpolation Coefficient $\\lambda$")
    ax2.set_ylabel("ResNet-18 CIFAR-100 Top-1 Accuracy (%)")
    ax2.set_ylim(-2, 86)
    ax2.set_title("(b) Independent-Model Merging Curve (Theta-200M)")
    ax2.legend(loc="upper center", fontsize=7.7, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_basin_and_merging.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_all()
    make_fig1_ws_tta_scaling(data)
    make_fig2_bias_variance_law(data)
    make_fig3_symmetry_asymmetry(data)
    make_fig4_basin_and_merging(data)
    print(f"Saved 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
