#!/usr/bin/env python3

import os
import numpy as np

# ============================================================
# PARAMETERS
# ============================================================

DMD_DIR = (
    "/lustre/fswork/projects/rech/bcs/uiq75ho/"
    "DMD-en-streamin/data/KHRTI/Pression"
)

PHI_FILE = os.path.join(DMD_DIR, "Phi.npy")
LAMBDA_FILE = os.path.join(DMD_DIR, "lamda.npy")

# Batch provenant de la matrice NON CENTREE
BATCH0_FILE = (
    "/lustre/fsn1/projects/rech/bcs/uiq75ho/"
    "KHRTI_2D/Pression/Batch/Batch_0_data.npy"
)

B_FILE = os.path.join(DMD_DIR, "b_amplitudes.npy")

REPORT = os.path.join(
    DMD_DIR,
    "report_compute_b.txt"
)

DTYPE = np.complex128

# ============================================================
# CHECK FILES
# ============================================================

for f in [PHI_FILE, LAMBDA_FILE, BATCH0_FILE]:

    if not os.path.exists(f):
        raise FileNotFoundError(f)

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("Loading data")
print("=" * 60)

Phi = np.load(PHI_FILE).astype(
    DTYPE,
    copy=False
)

lam = np.load(LAMBDA_FILE).astype(
    DTYPE,
    copy=False
)

batch = np.load(BATCH0_FILE)

print("Phi shape    :", Phi.shape)
print("Lambda shape :", lam.shape)
print("Batch shape  :", batch.shape)

# ============================================================
# FIRST SNAPSHOT (NON CENTERED)
# ============================================================

x1 = batch[:, 0].astype(
    DTYPE,
    copy=False
)

if Phi.shape[0] != x1.shape[0]:

    raise ValueError(
        f"Incompatible dimensions:\n"
        f"Phi = {Phi.shape}\n"
        f"x1  = {x1.shape}"
    )

# ============================================================
# COMPUTE MODAL AMPLITUDES
# ============================================================

print("=" * 60)
print("Computing modal amplitudes")
print("=" * 60)

b, residuals, rank, s = np.linalg.lstsq(
    Phi,
    x1,
    rcond=None
)

# ============================================================
# RECONSTRUCTION OF FIRST SNAPSHOT
# ============================================================

xrec = Phi @ b

err = x1 - xrec

abs_err = np.linalg.norm(err)

rel_err = abs_err / np.linalg.norm(x1)

# ============================================================
# SAVE RESULTS
# ============================================================

np.save(B_FILE, b)

np.save(
    os.path.join(DMD_DIR, "snapshot1.npy"),
    x1
)

np.save(
    os.path.join(DMD_DIR, "snapshot1_reconstructed.npy"),
    xrec
)

np.save(
    os.path.join(DMD_DIR, "reconstruction_error.npy"),
    err
)

# ============================================================
# REPORT
# ============================================================

with open(REPORT, "w") as f:

    f.write("====================================\n")
    f.write("Compute DMD amplitudes (non centered)\n")
    f.write("====================================\n")

    f.write(f"Phi shape      : {Phi.shape}\n")
    f.write(f"Lambda shape   : {lam.shape}\n")
    f.write(f"x1 shape       : {x1.shape}\n")
    f.write(f"b shape        : {b.shape}\n")
    f.write(f"Rank           : {rank}\n")
    f.write(f"Residuals      : {residuals}\n")
    f.write(f"||x1||         = {np.linalg.norm(x1):.16e}\n")
    f.write(f"||xrec||       = {np.linalg.norm(xrec):.16e}\n")
    f.write(f"Abs error      = {abs_err:.16e}\n")
    f.write(f"Rel error      = {rel_err:.16e}\n")

print()
print("Done.")
print("b saved to :", B_FILE)
