#!/usr/bin/env python3

import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = (
    "/lustre/fsn1/projects/rech/bcs/uiq75ho/"
    "Density_khrti/All_batch/resultats"
)

B_FILE = os.path.join(RESULTS_DIR, "b.npy")
LAMBDA_FILE = os.path.join(RESULTS_DIR, "lamda.npy")

# Folder where the 5 PNG files will be saved
OUTPUT_DIR = os.path.join(
    RESULTS_DIR,
    "temporal_behavior_top5"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# TIME PARAMETERS
# ============================================================

T0 = 0.0738148
T_FINAL = 0.0938188
DT = 1.0e-4

T_END = T_FINAL - T0

# ============================================================
# LOAD DMD DATA
# ============================================================

b = np.asarray(np.load(B_FILE)).squeeze()
lam = np.asarray(np.load(LAMBDA_FILE)).squeeze()

if b.ndim != 1:
    raise ValueError(
        f"b.npy must be 1D. Obtained shape: {b.shape}"
    )

if lam.ndim != 1:
    raise ValueError(
        f"lamda.npy must be 1D. Obtained shape: {lam.shape}"
    )

if len(b) != len(lam):
    raise ValueError(
        f"Incompatible dimensions: "
        f"len(b)={len(b)}, len(lambda)={len(lam)}"
    )

# ============================================================
# CONTINUOUS-TIME EIGENVALUES
# ============================================================

omega = np.log(
    lam.astype(np.complex128)
) / DT

growth = np.real(omega)

frequency = (
    np.imag(omega)
    / (2.0 * np.pi)
)

# ============================================================
# DOMINANCE
# ============================================================

dominance = (
    np.abs(b)
    * np.exp(growth * T_END)
)

# Sort modes from highest dominance to lowest
order = np.argsort(dominance)[::-1]

# Select the five most dominant modes
top5 = order[:5]

# ============================================================
# PRINT INFORMATION
# ============================================================

print("=" * 90)
print("FIVE MOST DOMINANT DMD MODES")
print("=" * 90)

for rank, idx in enumerate(top5, start=1):

    print(
        f"Rank {rank} -> Mode {idx+1}"
    )

    print(
        f"    lambda       = {lam[idx]}"
    )

    print(
        f"    |lambda|     = {abs(lam[idx]):.8e}"
    )

    print(
        f"    |b|          = {abs(b[idx]):.8e}"
    )

    print(
        f"    Growth rate  = {growth[idx]:.8e} 1/s"
    )

    print(
        f"    Frequency    = {frequency[idx]:.8e} Hz"
    )

    print(
        f"    Dominance    = {dominance[idx]:.8e}"
    )

    print("-" * 90)

# ============================================================
# TIME VECTOR
# ============================================================

tau = np.arange(
    0.0,
    T_END + DT / 2.0,
    DT
)

# ============================================================
# CREATE ONE PNG FOR EACH DOMINANT MODE
# ============================================================

for rank, idx in enumerate(top5, start=1):

    # --------------------------------------------------------
    # Temporal coefficient:
    #
    # a_k(tau) = b_k exp(omega_k tau)
    # --------------------------------------------------------

    a = (
        b[idx]
        * np.exp(omega[idx] * tau)
    )

    # Physical real part
    a_real = np.real(a)

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        tau,
        a_real,
        linewidth=2.0,
        label=f"Mode {idx+1}"
    )

    ax.set_xlabel(
        r"Time from first DMD snapshot, "
        r"$\tau=t-t_0$ [s]",
        fontsize=13
    )

    ax.set_ylabel(
        r"Temporal coefficient "
        r"$\mathrm{Re}\{b_k e^{\omega_k\tau}\}$",
        fontsize=13
    )

    ax.set_title(
        f"Temporal behavior of DMD mode {idx+1}",
        fontsize=14
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend(
        fontsize=11
    )

    # --------------------------------------------------------
    # INFORMATION INSIDE THE FIGURE
    # --------------------------------------------------------

    text_info = (
        rf"$|b_k|={abs(b[idx]):.3e}$"
        "\n"
        rf"$G_k={growth[idx]:.3e}\,\mathrm{{s}}^{{-1}}$"
        "\n"
        rf"$f_k={frequency[idx]:.3f}\,\mathrm{{Hz}}$"
        "\n"
        rf"$D_k={dominance[idx]:.3e}$"
    )

    ax.text(
        0.02,
        0.05,
        text_info,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox=dict(
            boxstyle="round",
            alpha=0.8
        )
    )

    plt.tight_layout()

    # --------------------------------------------------------
    # OUTPUT FILE
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        f"temporal_mode_{idx+1}.png"
    )

    plt.savefig(
        output_file,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_file}"
    )

# ============================================================
# END
# ============================================================

print()
print("=" * 90)
print("DONE")
print("=" * 90)

print(
    f"All figures are stored in:\n{OUTPUT_DIR}"
)
