import os
import numpy as np
import h5py

# ============================================================
# Paramètres utilisateur
# ============================================================
DATA_PATH = "/home/yaajanif/Projet2/data/data_parallel/B.npy"
DMD_DIR   = "/home/yaajanif/Projet2/DMD_troncated"

SNAPSHOT_ORDER = 30  # ordre humain : 1,2,3,...
OUT_DIR = os.path.join(DMD_DIR, f"reconstruction_snapshot_{SNAPSHOT_ORDER}")
os.makedirs(OUT_DIR, exist_ok=True)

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


def load_phi(phi_npy_path, phi_h5_path):
    """
    Charge Phi depuis .npy si disponible, sinon depuis .h5.
    """
    if os.path.exists(phi_npy_path):
        Phi = np.load(phi_npy_path)
        return Phi.astype(DTYPE_COMPLEX, copy=False)

    if os.path.exists(phi_h5_path):
        with h5py.File(phi_h5_path, "r") as f:
            if "Phi" not in f:
                raise KeyError(f"Dataset 'Phi' introuvable dans {phi_h5_path}")
            Phi = f["Phi"][:]
        return Phi.astype(DTYPE_COMPLEX, copy=False)

    raise FileNotFoundError(
        f"Impossible de trouver Phi ni dans '{phi_npy_path}' ni dans '{phi_h5_path}'."
    )


def relative_error(x_true, x_rec):
    denom = np.linalg.norm(x_true)
    if denom == 0:
        return np.linalg.norm(x_true - x_rec)
    return np.linalg.norm(x_true - x_rec) / denom


# ============================================================
# Vérification des fichiers
# ============================================================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Fichier de données introuvable : {DATA_PATH}")

lambda_path = os.path.join(DMD_DIR, "lambda_dmd.npy")
phi_npy_path = os.path.join(DMD_DIR, "Phi_exact_dmd.npy")
phi_h5_path  = os.path.join(DMD_DIR, "Phi_exact_dmd.h5")

if not os.path.exists(lambda_path):
    raise FileNotFoundError(f"Valeurs propres DMD introuvables : {lambda_path}")

# ============================================================
# Chargement de la matrice de snapshots
# ============================================================
A_raw = np.load(DATA_PATH)

if A_raw.ndim != 2:
    raise ValueError(f"La matrice chargée doit être 2D. Shape trouvée : {A_raw.shape}")

layout, n_dof, n_snap = detect_layout(A_raw.shape)

if layout == "dof_by_snap":
    A = np.asarray(A_raw)
else:
    A = np.asarray(A_raw).T

print("============================================================")
print("Informations matrice de snapshots")
print("============================================================")
print("DATA_PATH    :", DATA_PATH)
print("shape brute  :", A_raw.shape)
print("layout       :", layout)
print("A shape      :", A.shape)
print("n_dof        :", n_dof)
print("n_snap       :", n_snap)
print()

if SNAPSHOT_ORDER < 1 or SNAPSHOT_ORDER > n_snap:
    raise ValueError(
        f"SNAPSHOT_ORDER={SNAPSHOT_ORDER} invalide. "
        f"Il doit être entre 1 et {n_snap}."
    )

snapshot_index = SNAPSHOT_ORDER - 1   # index Python

# ============================================================
# Chargement des résultats DMD
# ============================================================
lam = np.load(lambda_path).astype(DTYPE_COMPLEX, copy=False)
Phi = load_phi(phi_npy_path, phi_h5_path)

print("============================================================")
print("Informations DMD")
print("============================================================")
print("lambda shape :", lam.shape)
print("Phi shape    :", Phi.shape)
print()

if Phi.shape[0] != n_dof:
    raise ValueError(
        f"Incohérence de dimensions : Phi a {Phi.shape[0]} lignes "
        f"alors que les snapshots ont {n_dof} degrés de liberté."
    )

if Phi.shape[1] != lam.shape[0]:
    raise ValueError(
        f"Incohérence : Phi a {Phi.shape[1]} modes mais lambda a {lam.shape[0]} valeurs propres."
    )

# ============================================================
# Calcul des amplitudes modales b à partir du premier snapshot
# x_1 ≈ Phi b
# ============================================================
x1 = A[:, 0].astype(DTYPE_COMPLEX, copy=False)
b, residuals, rank_ls, s_ls = np.linalg.lstsq(Phi, x1, rcond=None)

print("============================================================")
print("Calcul des amplitudes modales")
print("============================================================")
print("b shape                 :", b.shape)
print("rang moindres carrés    :", rank_ls)
if residuals.size > 0:
    print("résidu moindres carrés  :", residuals)
print()

# ============================================================
# Reconstruction du snapshot d'ordre SNAPSHOT_ORDER
#
# Formule:
#   x_k ≈ Phi diag(lambda^(k-1)) b
#
# Ici k = SNAPSHOT_ORDER
# ============================================================
k = SNAPSHOT_ORDER
time_dynamics = lam ** (k - 1)

# Deux écritures équivalentes :
# x_rec = Phi @ np.diag(time_dynamics) @ b
# plus efficace :
x_rec = Phi @ (time_dynamics * b)

# Snapshot réel
x_true = A[:, snapshot_index].astype(DTYPE_COMPLEX, copy=False)

# ============================================================
# Erreurs
# ============================================================
abs_err = np.linalg.norm(x_true - x_rec)
rel_err = relative_error(x_true, x_rec)

print("============================================================")
print(f"Reconstruction du snapshot d'ordre {SNAPSHOT_ORDER}")
print("============================================================")
print("Index Python utilisé        :", snapshot_index)
print("Norme snapshot réel         :", np.linalg.norm(x_true))
print("Norme snapshot reconstruit  :", np.linalg.norm(x_rec))
print("Erreur absolue              :", abs_err)
print("Erreur relative             :", rel_err)
print()

# ============================================================
# Sauvegardes
# ============================================================
# On sauvegarde :
# - le snapshot réel
# - le snapshot reconstruit
# - l'erreur point à point
# - les amplitudes b
# - les dynamiques temporelles au temps k
#
# Si la donnée d'origine est réelle, on peut aussi sauvegarder la partie réelle.
x_rec_real = np.real(x_rec)
x_true_real = np.real(x_true)
err_vec = x_true - x_rec

np.save(os.path.join(OUT_DIR, "snapshot_true.npy"), x_true)
np.save(os.path.join(OUT_DIR, "snapshot_true_real.npy"), x_true_real)

np.save(os.path.join(OUT_DIR, "snapshot_reconstructed.npy"), x_rec)
np.save(os.path.join(OUT_DIR, "snapshot_reconstructed_real.npy"), x_rec_real)

np.save(os.path.join(OUT_DIR, "reconstruction_error_vector.npy"), err_vec)
np.save(os.path.join(OUT_DIR, "b_amplitudes.npy"), b)
np.save(os.path.join(OUT_DIR, "time_dynamics.npy"), time_dynamics)

# Sauvegarde HDF5
h5_out = os.path.join(OUT_DIR, "reconstruction_snapshot.h5")
with h5py.File(h5_out, "w") as f:
    f.create_dataset("snapshot_true", data=x_true)
    f.create_dataset("snapshot_true_real", data=x_true_real)
    f.create_dataset("snapshot_reconstructed", data=x_rec)
    f.create_dataset("snapshot_reconstructed_real", data=x_rec_real)
    f.create_dataset("reconstruction_error_vector", data=err_vec)
    f.create_dataset("b_amplitudes", data=b)
    f.create_dataset("time_dynamics", data=time_dynamics)

# Rapport texte
txt_report = os.path.join(OUT_DIR, "report.txt")
with open(txt_report, "w") as f:
    f.write("============================================================\n")
    f.write("Reconstruction DMD d'un snapshot\n")
    f.write("============================================================\n")
    f.write(f"DATA_PATH              : {DATA_PATH}\n")
    f.write(f"DMD_DIR                : {DMD_DIR}\n")
    f.write(f"SNAPSHOT_ORDER         : {SNAPSHOT_ORDER}\n")
    f.write(f"snapshot_index_python  : {snapshot_index}\n")
    f.write(f"A shape                : {A.shape}\n")
    f.write(f"Phi shape              : {Phi.shape}\n")
    f.write(f"lambda shape           : {lam.shape}\n")
    f.write(f"||x_true||             : {np.linalg.norm(x_true):.16e}\n")
    f.write(f"||x_rec||              : {np.linalg.norm(x_rec):.16e}\n")
    f.write(f"absolute error         : {abs_err:.16e}\n")
    f.write(f"relative error         : {rel_err:.16e}\n")

print("============================================================")
print("Terminé")
print("============================================================")
print("Dossier de sortie :", OUT_DIR)
print(" - Snapshot réel                  :", os.path.join(OUT_DIR, "snapshot_true.npy"))
print(" - Snapshot reconstruit           :", os.path.join(OUT_DIR, "snapshot_reconstructed.npy"))
print(" - Snapshot reconstruit (réel)    :", os.path.join(OUT_DIR, "snapshot_reconstructed_real.npy"))
print(" - Vecteur d'erreur               :", os.path.join(OUT_DIR, "reconstruction_error_vector.npy"))
print(" - Amplitudes b                   :", os.path.join(OUT_DIR, "b_amplitudes.npy"))
print(" - Dynamique temporelle lambda^k  :", os.path.join(OUT_DIR, "time_dynamics.npy"))
print(" - HDF5                           :", h5_out)
print(" - Rapport texte                  :", txt_report)
