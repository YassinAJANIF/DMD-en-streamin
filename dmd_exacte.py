import os
import numpy as np
import h5py

# ============================================================
# Paramètres utilisateur
# ============================================================
NPY_PATH = "data/data_parallel/B.npy"

OUT_DIR = "DMD_exacte/"
os.makedirs(OUT_DIR, exist_ok=True)

RANK = 20
#DTYPE_REAL = np.float64
DTYPE_COMPLEX = np.complex128


# ============================================================
# Outils
# ============================================================
def detect_layout(shape):
    """
    Détecte l'orientation probable de la matrice.

    Retourne:
        layout = "dof_by_snap" si shape = (n_dof, n_snap)
        layout = "snap_by_dof" si shape = (n_snap, n_dof)
        n_dof, n_snap
    """
    if len(shape) != 2:
        raise ValueError(f"La matrice doit être 2D. Shape trouvée : {shape}")

    if shape[0] > shape[1]:
        return "dof_by_snap", shape[0], shape[1]
    else:
        return "snap_by_dof", shape[1], shape[0]


# ============================================================
# Lecture complète de la matrice .npy
# ============================================================
if not os.path.exists(NPY_PATH):
    raise FileNotFoundError(f"Le fichier '{NPY_PATH}' est introuvable.")

A_raw = np.load(NPY_PATH)

if A_raw.ndim != 2:
    raise ValueError(f"La matrice chargée depuis '{NPY_PATH}' doit être 2D. Shape trouvée : {A_raw.shape}")

A_raw = np.asarray(A_raw)#, dtype=DTYPE_REAL)

shape = A_raw.shape
dtype_in = A_raw.dtype
layout, n_dof, n_snap = detect_layout(shape)

print("============================================================")
print("Informations matrice")
print("============================================================")
print("NPY_PATH    :", NPY_PATH)
print("shape brute :", shape)
print("dtype brut  :", dtype_in)
print("layout      :", layout)
print("n_dof       :", n_dof)
print("n_snap      :", n_snap)
print("rank DMD    :", RANK)
print()

if n_snap < 2:
    raise ValueError("Il faut au moins 2 snapshots pour calculer la DMD.")

print("============================================================")
print("Préparation de la matrice")
print("============================================================")

if layout == "dof_by_snap":
    A = A_raw
else:
    A = A_raw.T

print("Matrice complète chargée.")
print("A shape =", A.shape)
print("A dtype =", A.dtype)
print()

# ============================================================
# Construction de X et X'
# ============================================================
X = A[:, :-1]   # (n_dof, m)
Xp = A[:, 1:]   # (n_dof, m)

del A
del A_raw

m = X.shape[1]

print("============================================================")
print("Matrices DMD")
print("============================================================")
print("X  shape =", X.shape)
print("X' shape =", Xp.shape)
print()

# ============================================================
# Étape 1 : QR exact de X
# X = Q R
# ============================================================
print("============================================================")
print("Décomposition QR de X")
print("============================================================")

Q, R = np.linalg.qr(X, mode="reduced")

print("Q shape =", Q.shape)
print("R shape =", R.shape)
print()

# ============================================================
# Étape 2 : SVD complète de la petite matrice R
# R = U_R Sigma V^T
# donc X = (Q U_R) Sigma V^T
# AUCUNE troncature ici
# ============================================================
print("============================================================")
print("SVD complète de R")
print("============================================================")

U_R, sfull, Vhfull = np.linalg.svd(R, full_matrices=False)

tol = 1e-14
valid = sfull > tol
r_full = np.count_nonzero(valid)

if r_full == 0:
    raise ValueError("Aucune valeur singulière non nulle disponible.")

if r_full < len(sfull):
    print("Attention : certaines valeurs singulières sont quasi nulles et ne seront pas inversées.")
    print("Cela ne correspond pas à la troncature DMD demandée, mais seulement à une sécurité numérique.")

U_R_full = U_R[:, valid]         # (m, r_full)
s_full = sfull[valid]            # (r_full,)
V_full = Vhfull[valid, :].T      # (m, r_full)

Sigma_full_inv = np.diag(1.0 / s_full)

print("Nombre de valeurs singulières non nulles :", r_full)
print("Valeurs singulières utilisées :")
print(s_full)
print()

# ============================================================
# Étape 3 : U_full = Q U_R_full
# ============================================================
print("============================================================")
print("Construction de U_full")
print("============================================================")

U_full = Q @ U_R_full

print("U_full shape =", U_full.shape)
print()

# ============================================================
# Étape 4 : opérateur réduit Atilde complet
# Atilde = U_full^T X' V_full Sigma_full^{-1}
# ============================================================
print("============================================================")
print("Calcul de l'opérateur réduit Atilde complet")
print("============================================================")

Atilde_full = U_full.T @ Xp @ V_full @ Sigma_full_inv

print("Atilde_full shape =", Atilde_full.shape)
print()

# ============================================================
# Étape 5 : valeurs propres / vecteurs propres DMD complets
# ============================================================
print("============================================================")
print("Calcul des valeurs propres et vecteurs propres DMD complets")
print("============================================================")

lam_full, W_full = np.linalg.eig(Atilde_full)

print("Valeurs propres DMD complètes :")
print(lam_full)
print()

# ============================================================
# Étape 6 : modes DMD exacts complets
# Phi = X' V_full Sigma_full^{-1} W_full
# ============================================================
print("============================================================")
print("Calcul des modes DMD exacts complets")
print("============================================================")

Phi_full = Xp @ V_full @ Sigma_full_inv @ W_full

print("Phi_full shape =", Phi_full.shape)
print()

# ============================================================
# Étape 7 : troncature finale uniquement
# On garde les RANK premiers modes / VP après calcul complet
# ============================================================
print("============================================================")
print("Troncature finale")
print("============================================================")

r_final = min(RANK, Phi_full.shape[1])

lam = lam_full[:r_final]
W = W_full[:, :r_final]
Phi = Phi_full[:, :r_final]

print("rang final retenu =", r_final)
print("Phi shape après troncature finale =", Phi.shape)
print()

# Pour garder les mêmes sorties que ton script initial
Atilde = Atilde_full
U_r = U_full
V_r = V_full
s_r = s_full

# ============================================================
# Sauvegardes
# ============================================================
np.save(os.path.join(OUT_DIR, "lambda_dmd.npy"), lam)
np.save(os.path.join(OUT_DIR, "Phi_exact_dmd.npy"), Phi)
np.save(os.path.join(OUT_DIR, "singular_values.npy"), s_r)
np.save(os.path.join(OUT_DIR, "Atilde.npy"), Atilde)
np.save(os.path.join(OUT_DIR, "Ur.npy"), U_r)
np.save(os.path.join(OUT_DIR, "Vr.npy"), V_r)

# Sauvegarde HDF5 des modes
modes_h5_path = os.path.join(OUT_DIR, "Phi_exact_dmd.h5")
with h5py.File(modes_h5_path, "w") as f:
    f.create_dataset("Phi", data=Phi.astype(DTYPE_COMPLEX))

# Sauvegarde texte des valeurs propres
txt_path = os.path.join(OUT_DIR, "lambda_dmd.txt")
with open(txt_path, "w") as ftxt:
    ftxt.write("# index   real(lambda)   imag(lambda)   abs(lambda)\n")
    for i, z in enumerate(lam):
        ftxt.write(f"{i:4d} {z.real: .16e} {z.imag: .16e} {abs(z): .16e}\n")

print("============================================================")
print("Terminé")
print("============================================================")
print("Résultats sauvegardés dans :", OUT_DIR)
print(" - Valeurs propres       :", os.path.join(OUT_DIR, "lambda_dmd.npy"))
print(" - Valeurs propres texte :", txt_path)
print(" - Valeurs singulières   :", os.path.join(OUT_DIR, "singular_values.npy"))
print(" - Atilde                :", os.path.join(OUT_DIR, "Atilde.npy"))
print(" - U_r                   :", os.path.join(OUT_DIR, "Ur.npy"))
print(" - V_r                   :", os.path.join(OUT_DIR, "Vr.npy"))
print(" - Modes DMD exacts npy  :", os.path.join(OUT_DIR, "Phi_exact_dmd.npy"))
print(" - Modes DMD exacts h5   :", modes_h5_path)
