import numpy as np

# ============================================================
# Chargement des données
# ============================================================
A = np.load("/home/yaajanif/Projet_test/data/data_parallel/B.npy")
Phi = np.load("/home/yaajanif/Projet_test/output_mpi/khrti/Phi.npy")
lamda = np.load("/home/yaajanif/Projet_test/output_mpi/khrti/lamda.npy")




##Download from classic DMD

#Phi=np.load("/home/yaajanif/Projet_test/DMD_troncated/Phi_exact_dmd.npy")
#lamda=np.load("/home/yaajanif/Projet_test/DMD_troncated/lambda_dmd.npy")





# ============================================================
# Choix du snapshot à reconstruire
# Convention :
#   k = 0  -> premier snapshot  A[:, 0]
#   k = 1  -> deuxième snapshot A[:, 1]
#   ...
# ============================================================
k = 80

# Vérification simple
if k < 0 or k >= A.shape[1]:
    raise ValueError(f"k={k} est hors limites. A contient {A.shape[1]} snapshots.")

# ============================================================
# Snapshot initial x0
# ============================================================
x0 = A[:, 0]

print("shape(A)        =", A.shape)
print("shape(Phi)      =", Phi.shape)
print("shape(lamda)    =", lamda.shape)
print("shape(x0)       =", x0.shape)

print("dtype(A)        =", A.dtype)
print("dtype(Phi)      =", Phi.dtype)
print("dtype(lamda)    =", lamda.dtype)

# ============================================================
# Pseudo-inverse de Phi
# ============================================================
Phi_dagger = np.linalg.pinv(Phi)

# ============================================================
# Amplitudes initiales
# b_init = Phi^\dagger x0
# ============================================================
b_init = Phi_dagger @ x0
print("shape(b_init)   =", b_init.shape)

# ============================================================
# Reconstruction DMD du snapshot k
# x_k = Phi * diag(lamda^k) * b_init
# ============================================================
lamda_k = np.diag(lamda**k)
X_k = Phi @ lamda_k @ b_init

print("shape(X_k)      =", X_k.shape)

# ============================================================
# Snapshot de référence
# ============================================================
x_true = A[:, k]

# ============================================================
# Gestion automatique réel / complexe
# ============================================================
A_is_complex = np.iscomplexobj(A)
Phi_is_complex = np.iscomplexobj(Phi)
lamda_is_complex = np.iscomplexobj(lamda)
Xk_is_complex = np.iscomplexobj(X_k)

print("A complexe ?    =", A_is_complex)
print("Phi complexe ?  =", Phi_is_complex)
print("lamda complexe ?=", lamda_is_complex)
print("X_k complexe ?  =", Xk_is_complex)

# Cas 1 : les données de référence sont réelles
# -> on compare avec la partie réelle de la reconstruction
if not A_is_complex:
    x_compare = X_k.real
    print("Comparaison faite avec X_k.real car A est réel.")
else:
    # Cas 2 : les données de référence sont complexes
    # -> on compare directement les quantités complexes
    x_compare = X_k
    print("Comparaison faite avec X_k complet car A est complexe.")

# ============================================================
# Erreur relative
# ============================================================
den = np.linalg.norm(x_true)
if den == 0:
    raise ValueError("La norme du snapshot de référence est nulle, erreur relative impossible.")

reconstruction_error = np.linalg.norm(x_compare - x_true) / den

print(f"\nErreur relative de reconstruction pour k={k} : {reconstruction_error:.6e}")
