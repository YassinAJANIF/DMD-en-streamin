#!/usr/bin/env python3

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Paramètres
# ============================================================
A_PATH = "data/data_parallel/B.npy"   # chemin vers la matrice
OUT_DIR = os.getcwd()

SINGULAR_VALUES_PATH = os.path.join(OUT_DIR, "singular_values.npy")
U_PATH  = os.path.join(OUT_DIR, "U.npy")
VT_PATH = os.path.join(OUT_DIR, "Vt.npy")

FIG_ENERGY_PATH = os.path.join(OUT_DIR, "cumulative_energy.png")
TXT_INFO_PATH   = os.path.join(OUT_DIR, "svd_info_cumulative_only.txt")


# ============================================================
# Chargement de la matrice
# ============================================================
A = np.load(A_PATH)
A = np.asarray(A, dtype=np.float64)

if A.ndim != 2:
    raise ValueError(f"La matrice chargée doit être 2D. Shape trouvée : {A.shape}")

n, m = A.shape

print("============================================================")
print("Chargement de la matrice")
print("============================================================")
print(f"Fichier : {A_PATH}")
print(f"Shape   : {A.shape}")
print(f"Dtype   : {A.dtype}")
print()


# ============================================================
# Calcul de la SVD
# A = U diag(S) Vt
# ============================================================
print("============================================================")
print("Calcul de la SVD")
print("============================================================")
U, S, Vt = np.linalg.svd(A, full_matrices=False)

print(f"Shape(U)  = {U.shape}")
print(f"Shape(S)  = {S.shape}")
print(f"Shape(Vt) = {Vt.shape}")
print()


# ============================================================
# Energie cumulée capturée par les modes
# ============================================================
sigma2 = S**2
total_energy = np.sum(sigma2)

if total_energy <= 0:
    raise ValueError("L'énergie totale est nulle ou négative, ce qui est inattendu.")

cumulative_energy = np.cumsum(sigma2) / total_energy
modes = np.arange(1, len(S) + 1)


# ============================================================
# Affichage console : uniquement énergie cumulée
# ============================================================
print("============================================================")
print("Premiers modes et énergie cumulée associée")
print("============================================================")
n_show = min(40, len(S))
for i in range(n_show):
    print(
        f"Mode {i+1:3d} | sigma = {S[i]:.8e} | "
        f"énergie cumulée = {cumulative_energy[i]:.8e}"
    )
print()


# ============================================================
# Sauvegarde des résultats numériques
# ============================================================
np.save(SINGULAR_VALUES_PATH, S)
np.save(U_PATH, U)
np.save(VT_PATH, Vt)


# ============================================================
# Rapport texte
# ============================================================
with open(TXT_INFO_PATH, "w") as f:
    f.write("Analyse SVD de la matrice A.npy\n")
    f.write("================================\n\n")
    f.write(f"Fichier matrice : {A_PATH}\n")
    f.write(f"Shape(A)        : {A.shape}\n")
    f.write(f"Dtype(A)        : {A.dtype}\n")
    f.write(f"Shape(U)        : {U.shape}\n")
    f.write(f"Nb valeurs singulières : {len(S)}\n")
    f.write(f"Shape(Vt)       : {Vt.shape}\n\n")

    f.write("Mode | sigma | énergie cumulée\n")
    f.write("------------------------------\n")
    for i in range(len(S)):
        f.write(
            f"{i+1:d} "
            f"{S[i]:.16e} "
            f"{cumulative_energy[i]:.16e}\n"
        )


# ============================================================
# Figure : énergie cumulée uniquement
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(modes, cumulative_energy, marker="o")
plt.xlabel("Nombre de modes")
plt.ylabel("Énergie cumulée retenue")
plt.title("Énergie cumulée capturée par les modes")
plt.grid(True)
plt.ylim(0.0, 1.01)
plt.tight_layout()
plt.savefig(FIG_ENERGY_PATH, dpi=200, bbox_inches="tight")
plt.close()


print("============================================================")
print("Fichiers sauvegardés")
print("============================================================")
print(f"Valeurs singulières : {SINGULAR_VALUES_PATH}")
print(f"Matrice U           : {U_PATH}")
print(f"Matrice Vt          : {VT_PATH}")
print(f"Figure énergie      : {FIG_ENERGY_PATH}")
print(f"Rapport texte       : {TXT_INFO_PATH}")
