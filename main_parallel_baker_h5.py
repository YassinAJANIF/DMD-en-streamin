import os
import sys
import glob
import numpy as np
import h5py
from mpi4py import MPI

# ============================================================
# Initialisation MPI
# ============================================================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ============================================================
# Set up directories
# ============================================================
CWD = os.getcwd()
CF = os.path.realpath(__file__)
CFD = os.path.dirname(CF)
sys.path.append(CFD)

# ============================================================
# Path to data
# ============================================================
path = os.path.join(CFD, 'data')
#path=os.path.join(CFD,'/scratch/nautilus/projects/CEFIPRA/yassin/tmp/RTI')
# ============================================================
# Import de la classe SVD_MPI (version cas B)
# ============================================================
from parallel_svd.incrementale_svd_mpi import SVD_MPI

# ============================================================
# Paramètres
# ============================================================
K = 10
ff = 1.0
low_rank = False

# Si tu veux imposer manuellement le nombre de batches, mets un entier.
# Sinon mets None pour détection automatique.
num_batches = None

# ============================================================
# Fonction utilitaire : lire l'unique dataset d'un fichier HDF5
# ============================================================
def load_single_dataset_h5(file_path):
    """
    Charge le seul dataset contenu dans un fichier HDF5.
    Retourne un numpy.ndarray.
    """
    with h5py.File(file_path, "r") as f:
        dataset_names = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                dataset_names.append(name)

        f.visititems(visitor)

        if len(dataset_names) == 0:
            raise ValueError(f"Aucun dataset trouvé dans le fichier : {file_path}")

        if len(dataset_names) > 1:
            raise ValueError(
                f"Le fichier {file_path} contient plusieurs datasets : {dataset_names}\n"
                f"Or le script suppose un seul dataset par fichier."
            )

        dataset_name = dataset_names[0]
        data = f[dataset_name][()]

    return np.array(data)


# ============================================================
# Création de l'objet SVD
# ============================================================
SVD = SVD_MPI(K=K, ff=ff, low_rank=low_rank)

# ============================================================
# Détection automatique du nombre de batches
# ============================================================
if rank == 0:
    pattern = os.path.join(path, 'Batch_*.h5')
    batch_files = sorted(glob.glob(pattern))

    if len(batch_files) == 0:
        raise FileNotFoundError(
            f"Aucun fichier batch trouvé dans : {path}\n"
            f"Pattern recherché : {pattern}"
        )

    detected_num_batches = len(batch_files)

    if num_batches is None:
        num_batches_to_use = detected_num_batches
    else:
        num_batches_to_use = min(num_batches, detected_num_batches)

    print("Nombre total de batches détectés :", detected_num_batches)
    print("Nombre de batches utilisés        :", num_batches_to_use)
else:
    num_batches_to_use = None

num_batches_to_use = comm.bcast(num_batches_to_use, root=0)

# ============================================================
# Initialisation SVD : CAS B
# IMPORTANT : initialize() ne consomme AUCUN batch
# ============================================================
SVD.initialize()

comm.Barrier()
t1 = MPI.Wtime()

# ============================================================
# Lecture et traitement des batches HDF5
# Chaque batch, y compris le premier, passe dans incorporate_data()
# ============================================================
for i in range(num_batches_to_use):
    batch_path = os.path.join(path, f'Batch_{i}.h5')

    if not os.path.exists(batch_path):
        raise FileNotFoundError(
            f"[rank {rank}] fichier introuvable : {batch_path}"
        )

    data = load_single_dataset_h5(batch_path)

    print(f"[rank {rank}] batch {i} chargé depuis {batch_path}, shape = {data.shape}, dtype = {data.dtype}")

    # Si besoin, conversion explicite en float64
    # data = data.astype(np.float64, copy=False)

    # CAS B : même le premier batch passe ici
    SVD.incorporate_data(data)

comm.Barrier()

# ============================================================
# Calcul DMD
# ============================================================
SVD.compute_dmd()

# SVD.compute_higher_dmd(2)   ## Higher DMD si besoin

t2 = MPI.Wtime()

# ============================================================
# Récupération des modes spatiaux sur le rank 0
# ============================================================
#SVD._gather_modes()
#SVD._gather_modes_DMD()



#SVD.write_Phi_parallel(path="/scratch/nautilus/projects/CEFIPRA/yassin/DMD_KHRTI/Phi.h5",
 #                       dset_name="Phi")



# ============================================================
# Affichage / sauvegarde
# ============================================================
if SVD.rank == 0:
    print("\n==============================================")
    print("Temps du calcul =", t2 - t1)
    print("==============================================")

    # Modes spatiaux globaux
 #   U = SVD._modes
  #  Phi = SVD._modes_DMD

   # print("--------------------------------------------------------- le type de U", U.dtype)

    # Valeurs singulières
    Sigma = SVD._singular_values

    # Valeurs propres DMD
    lamda = SVD.lamda

    # Matrice temporelle Psi = V
    V = SVD.temporal_modes

    # Sa transposée si tu veux A ≈ U diag(S) V^T
    Vt = V.T



    # --------------------------------------------------------
    # Sauvegarde optionnelle
    # --------------------------------------------------------
#    outdir = os.path.join(CFD, "/scratch/nautilus/projects/CEFIPRA/yassin/DMD_KHRTI")
 #   os.makedirs(outdir, exist_ok=True)

    #np.save(os.path.join(outdir, "U_modes.npy"), U)
  #  np.save(os.path.join(outdir, "Sigma.npy"), Sigma)
    #np.save(os.path.join(outdir, "V.npy"), V)
    #np.save(os.path.join(outdir, "Vt.npy"), Vt)
   # np.save(os.path.join(outdir, "lamda.npy"), lamda)
  #  np.save(os.path.join(outdir, "Phi.npy"), Phi)

    #print("\nFichiers sauvegardés dans :", outdir)
   # print(" - U_modes.npy")
   # print(" - Sigma.npy")
    #print(" - V.npy")
    #print(" - Vt.npy")
    #print(" - lamda.npy")
    #print(" - Phi.npy")

