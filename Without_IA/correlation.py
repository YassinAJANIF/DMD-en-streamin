import numpy as np

# ============================================================
# Chargement des modes
# ============================================================
Phi_parallel = np.load("/home/yaajanif/Projet2/output_mpi/khrti/Phi.npy")
Phi_exacte   = np.load("/home/yaajanif/Projet2/DMD_troncated/Phi_exact_dmd.npy")

print("Phi_parallel shape =", Phi_parallel.shape)
print("Phi_exacte   shape =", Phi_exacte.shape)

# ============================================================
# Vérifications
# ============================================================
if Phi_parallel.ndim != 2 or Phi_exacte.ndim != 2:
    raise ValueError("Les deux matrices Phi doivent être 2D.")

if Phi_parallel.shape[0] != Phi_exacte.shape[0]:
    raise ValueError(
        "Les deux matrices n'ont pas le même nombre de lignes "
        f"({Phi_parallel.shape[0]} != {Phi_exacte.shape[0]})."
    )

# Nombre de modes à comparer
r_par = Phi_parallel.shape[1]
r_seq = Phi_exacte.shape[1]

# ============================================================
# Calcul de la matrice de similarité
# ============================================================
similarity_matrix = np.zeros((r_par, r_seq), dtype=float)

for i in range(r_par):
    p = Phi_parallel[:, i]
    norm_p = np.linalg.norm(p)

    for j in range(r_seq):
        q = Phi_exacte[:, j]
        norm_q = np.linalg.norm(q)

        if norm_p == 0 or norm_q == 0:
            similarity_matrix[i, j] = 0.0
        else:
            sim = np.abs(np.vdot(p, q)) / (norm_p * norm_q)
            similarity_matrix[i, j] = sim

# ============================================================
# Affichage de la matrice de similarité
# ============================================================
print("\n============================================================")
print("Matrice de similarité (modes parallèles vs modes séquentiels)")
print("Lignes  = modes parallèles")
print("Colonnes = modes séquentiels")
print("============================================================")
print(similarity_matrix)

# ============================================================
# Pour chaque mode parallèle, chercher le meilleur match
# ============================================================
print("\n============================================================")
print("Meilleur mode séquentiel pour chaque mode parallèle")
print("============================================================")

for i in range(r_par):
    j_best = np.argmax(similarity_matrix[i, :])
    sim_best = similarity_matrix[i, j_best]

    print(
        f"Mode parallèle {i:3d}  <->  mode séquentiel {j_best:3d}   "
        f"similarité = {sim_best:.16e}"
    )

# ============================================================
# Pour chaque mode séquentiel, chercher le meilleur match
# ============================================================
print("\n============================================================")
print("Meilleur mode parallèle pour chaque mode séquentiel")
print("============================================================")

for j in range(r_seq):
    i_best = np.argmax(similarity_matrix[:, j])
    sim_best = similarity_matrix[i_best, j]

    print(
        f"Mode séquentiel {j:3d}  <->  mode parallèle {i_best:3d}   "
        f"similarité = {sim_best:.16e}"
    )
