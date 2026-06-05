import os
import numpy as np
import h5py

# ============================================================
# Paramètres utilisateur
# ============================================================
NPY_PATH = "data/data_parallel/B.npy"

OUT_DIR = "DMD_troncated"
os.makedirs(OUT_DIR, exist_ok=True)

RANK =15
DTYPE_REAL = np.float64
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
r = min(RANK, m)

print("============================================================")
print("Matrices DMD")
print("============================================================")
print("X  shape =", X.shape)
print("X' shape =", Xp.shape)
print("rang effectif retenu =", r)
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
# Étape 2 : SVD de la petite matrice R
# R = U_R Sigma V^T
# donc X = (Q U_R) Sigma V^T
# ============================================================
print("============================================================")
print("SVD de R")
print("============================================================")

U_R, sfull, Vhfull = np.linalg.svd(R, full_matrices=False)

# Troncature
U_R_r = U_R[:, :r]       # (m, r)
s_r = sfull[:r]          # (r,)
V_r = Vhfull[:r, :].T    # (m, r)

tol = 1e-14
valid = s_r > tol
if not np.all(valid):
    print("Attention : certaines valeurs singulières tronquées sont quasi nulles.")
    r_valid = np.count_nonzero(valid)
    if r_valid == 0:
        raise ValueError("Aucune valeur singulière non nulle disponible.")
    r = r_valid
    U_R_r = U_R_r[:, :r]
    s_r = s_r[:r]
    V_r = V_r[:, :r]

Sigma_r_inv = np.diag(1.0 / s_r)

print("Valeurs singulières retenues :")
print(s_r)
print()

# ============================================================
# Étape 3 : U_r = Q U_R_r
# ============================================================
print("============================================================")
print("Construction de U_r")
print("============================================================")

U_r = Q @ U_R_r

print("U_r shape =", U_r.shape)
print()

# ============================================================
# Étape 4 : opérateur réduit Atilde
# Atilde = U_r^T X' V_r Sigma_r^{-1}
# ============================================================
print("============================================================")
print("Calcul de l'opérateur réduit Atilde")
print("============================================================")

Atilde = U_r.T @ Xp @ V_r @ Sigma_r_inv

print("Atilde shape =", Atilde.shape)
print()

# ============================================================
# Étape 5 : valeurs propres / vecteurs propres DMD
# ============================================================
print("============================================================")
print("Calcul des valeurs propres et vecteurs propres DMD")
print("============================================================")

lam, W = np.linalg.eig(Atilde)

print("Valeurs propres DMD :")
print(lam)
print()

# ============================================================
# Étape 6 : modes DMD exacts
# Phi = X' V_r Sigma_r^{-1} W
# ============================================================
print("============================================================")
print("Calcul des modes DMD exacts")
print("============================================================")

Phi = Xp @ V_r @ Sigma_r_inv @ W

print("Phi shape =", Phi.shape)
print()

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
