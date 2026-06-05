import os
import numpy as np

# ============================================================
# Paramètres
# ============================================================
input_file = "/home/yaajanif/Projet2/data/data_parallel/B.npy"
output_dir = "/home/yaajanif/Projet2/DMD_non_incrementale"
output_lambda = os.path.join(output_dir, "lambda_dmd.npy")

# Rang de troncature
r = 60

# ============================================================
# Création du dossier de sortie
# ============================================================
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# Fonction DMD
# ============================================================
def new_dmd(U, Sigma, Vt):
    T = np.diag(Sigma) @ Vt
    print("T.shape =", T.shape)

    TL = T[:, :-1]
    TR = T[:, 1:]

    U1, s1, Vt1 = np.linalg.svd(TL, full_matrices=False)
    V1 = Vt1.T

    tol = 1e-14
    s1_inv = np.array([1.0 / x if x > tol else 0.0 for x in s1])
    Sigma1_inv = np.diag(s1_inv)

    A_tilde = U1.conj().T @ TR @ V1 @ Sigma1_inv
    print("NEW-DMD - A_tilde.shape =", A_tilde.shape)

    Lambda, W = np.linalg.eig(A_tilde)

    # modes DMD
    Phi = U @ U1 @ W

    return Phi, Lambda

# ============================================================
# Chargement de la matrice B
# ============================================================
B = np.load(input_file)
print("B.shape =", B.shape)

# Vérification simple
if B.ndim != 2:
    raise ValueError("La matrice B doit être 2D.")

# ============================================================
# SVD de B
# B = U S Vt
# ============================================================
U, Sigma, Vt = np.linalg.svd(B, full_matrices=False)

print("SVD complète :")
print("U.shape     =", U.shape)
print("Sigma.shape =", Sigma.shape)
print("Vt.shape    =", Vt.shape)

# ============================================================
# Troncature au rang r
# ============================================================
r_eff = min(r, len(Sigma))
print("Rang demandé =", r)
print("Rang utilisé =", r_eff)

U_r = U[:, :r_eff]
Sigma_r = Sigma[:r_eff]
Vt_r = Vt[:r_eff, :]

print("SVD tronquée :")
print("U_r.shape     =", U_r.shape)
print("Sigma_r.shape =", Sigma_r.shape)
print("Vt_r.shape    =", Vt_r.shape)

# ============================================================
# Calcul DMD
# ============================================================
Phi, Lambda = new_dmd(U_r, Sigma_r, Vt_r)

print("Phi.shape =", Phi.shape)
print("Lambda.shape =", Lambda.shape)

# ============================================================
# Sauvegarde des valeurs propres
# ============================================================
np.save(output_lambda, Lambda)

print("\nTerminé.")
print("Valeurs propres sauvegardées dans :", output_lambda)
