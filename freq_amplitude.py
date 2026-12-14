import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# PARAMETERS
# ============================================================

RESULT_DIR = Path(
    "/lustre/fsn1/projects/rech/bcs/uiq75ho/"
    "Density_khrti/All_batch/resultats"
)

LAMBDA_FILE = RESULT_DIR / "lamda.npy"
B_FILE      = RESULT_DIR / "b.npy"

DT = 1.0e-4  # [s]

OUTPUT_FILE = RESULT_DIR / "mode_amplitude_vs_frequency_arrows.png"


# ============================================================
# LOAD DATA
# ============================================================

lam = np.load(LAMBDA_FILE).squeeze()
b   = np.load(B_FILE).squeeze()

if lam.ndim != 1:
    raise ValueError(
        f"lamda.npy must be 1D, got shape {lam.shape}"
    )

if b.ndim != 1:
    raise ValueError(
        f"b.npy must be 1D, got shape {b.shape}"
    )

if len(lam) != len(b):
    raise ValueError(
        f"Different number of modes: "
        f"lambda={len(lam)}, b={len(b)}"
    )

N_MODES = len(lam)

print(f"Number of DMD modes = {N_MODES}")


# ============================================================
# CONTINUOUS-TIME EIGENVALUES
# ============================================================

omega = np.log(
    lam.astype(np.complex128)
) / DT

# Frequency [Hz]
frequency = np.imag(omega) / (2.0 * np.pi)

# Modal amplitude
amplitude = np.abs(b)


# ============================================================
# PRINT IMPORTANT MODES
# ============================================================

print()
print("=" * 70)
print("IMPORTANT MODES")
print("=" * 70)

for mode in range(1, 8):

    idx = mode - 1

    print(
        f"Mode {mode:2d}: "
        f"f = {frequency[idx]:12.4f} Hz   "
        f"|b| = {amplitude[idx]:.6e}"
    )


# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 7.5))


# ============================================================
# ALL MODES
# ============================================================

ax.scatter(
    frequency,
    amplitude,
    marker="s",
    facecolors="none",
    edgecolors="black",
    s=75,
    linewidths=1.5,
    zorder=3
)

ax.set_yscale("log")


# ============================================================
# ANNOTATION SETTINGS
# ============================================================
#
# mode : {
#     "color": arrow/text color,
#     "offset": (x_offset, y_offset)
# }
#
# The offsets are in display points.
# ============================================================

annotations = {

    # -------------------------
    # Pair 1-2
    # -------------------------
    1: {
        "color": "red",
        "offset": (55, 20)
    },

    2: {
        "color": "red",
        "offset": (-55, 20)
    },

    # -------------------------
    # Pair 3-4
    # -------------------------
    3: {
        "color": "blue",
        "offset": (55, 15)
    },

    4: {
        "color": "blue",
        "offset": (-55, 15)
    },

    # -------------------------
    # Zero-frequency modes
    # -------------------------
    5: {
        "color": "green",
        "offset": (65, -20)
    },

    6: {
        "color": "blue",
        "offset": (70, 0)
    },

    7: {
        "color": "red",
        "offset": (70, -35)
    },
}


# ============================================================
# ADD ARROWS
# ============================================================

for mode, properties in annotations.items():

    idx = mode - 1

    x = frequency[idx]
    y = amplitude[idx]

    color = properties["color"]
    offset = properties["offset"]

    ax.annotate(
        f"Mode {mode}",

        # Point corresponding to the DMD mode
        xy=(x, y),

        # Position of text relative to point
        xytext=offset,

        textcoords="offset points",

        fontsize=11,
        fontweight="bold",
        color=color,

        ha="center",
        va="center",

        arrowprops=dict(
            arrowstyle="->",
            color=color,
            linewidth=1.8,
            shrinkA=4,
            shrinkB=5
        ),

        zorder=5
    )


# ============================================================
# AXIS LABELS
# ============================================================

ax.set_xlabel(
    "Frequency [Hz]",
    fontsize=15
)

ax.set_ylabel(
    r"Mode amplitude $|b_j|$",
    fontsize=15
)

ax.set_title(
    "DMD Mode Amplitude vs Frequency",
    fontsize=16
)


# ============================================================
# GRID
# ============================================================

ax.grid(
    True,
    which="both",
    linestyle=":",
    linewidth=0.7,
    alpha=0.35
)


# ============================================================
# TICKS
# ============================================================

ax.tick_params(
    axis="both",
    which="major",
    labelsize=12
)

ax.tick_params(
    axis="both",
    which="minor",
    labelsize=10
)


# ============================================================
# AXIS BORDER
# ============================================================

for spine in ax.spines.values():
    spine.set_linewidth(1.2)


# ============================================================
# OPTIONAL FREQUENCY RANGE
# ============================================================

# Uncomment if you want a fixed symmetric frequency interval
# ax.set_xlim(-5500, 5500)


# ============================================================
# LAYOUT
# ============================================================

plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

print()
print("=" * 70)
print("Figure saved to:")
print(OUTPUT_FILE)
print("=" * 70)


plt.show()
