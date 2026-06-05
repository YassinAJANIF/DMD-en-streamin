import os
import sys
import glob
import numpy as np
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

# Path to data
path = os.path.join(CFD, '/scratch/nautilus/projects/CEFIPRA/yassin/DMD_Performance_data')
#path=os.path.join(CFD,'data/')
# ============================================================
# Import de la classe SVD_MPI (version cas B)
# ============================================================
from parallel_svd.incrementale_svd_mpi import SVD_MPI

# ============================================================
# Paramètres
# ============================================================
K =10
ff = 1.0
low_rank = False

# Si tu veux imposer manuellement le nombre de batches, mets un entier.
# Sinon mets None pour détection automatique.
num_batches =10 

# ============================================================
# Création de l'objet SVD
# ============================================================
SVD = SVD_MPI(K=K, ff=ff, low_rank=low_rank)

# ============================================================
# Détection automatique du nombre de batches
# ============================================================
if rank == 0:
    pattern = os.path.join(path, f'points_rank_0_batch_*.npy')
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



t1=MPI.Wtime()

tsvd1=MPI.Wtime()
SVD.initialize()

comm.Barrier()
#t1 = MPI.Wtime()

# ============================================================
# Lecture et traitement des batches
# Chaque batch, y compris le premier, passe dans incorporate_data()
# ============================================================
for i in range(num_batches_to_use):
    batch_path = os.path.join(path, f'points_rank_{SVD.rank}_batch_{i}.npy')

    if not os.path.exists(batch_path):
        raise FileNotFoundError(
            f"[rank {SVD.rank}] fichier introuvable : {batch_path}"
        )

    data = np.load(batch_path)

    print(f"[rank {SVD.rank}] batch {i} chargé, shape = {data.shape}")

    # CAS B : même le premier batch passe ici
#t1=MPI.Wtime()
    SVD.incorporate_data(data)




tsvd2=MPI.Wtime()







#comm.Barrier()
t3=MPI.Wtime()
SVD.compute_dmd()
t4=MPI.Wtime()
#Phi,lamda=SVD.compute_higher_dmd(2)   ##Hiher DMD

t2 = MPI.Wtime()

# ============================================================
# Récupération des modes spatiaux sur le rank 0
# ============================================================
#SVD._gather_modes()
#SVD._gather_modes_DMD()
# ============================================================
# Affichage / sauvegarde
# ============================================================
if SVD.rank == 0:
    print("\n==============================================")
    print("Temps du calcul Totale =", t2 - t1)
    print("Temps de calcul DMD =",t4-t3)
    print("Temps de calcul de la SVD=",tsvd2-tsvd1)
    print("==============================================")


    # Modes spatiaux globaux
    #U = SVD._modes
    #Phi=SVD._modes_DMD


   # print("---------------------------------------------------------le type de U",  U.dtype)

    # Valeurs singulières
    #Sigma = SVD._singular_values

   # lamda=SVD.lamda    
#
    # Matrice temporelle Psi = V
    #V = SVD.temporal_modes

    # Sa transposée si tu veux A ≈ U diag(S) V^T
   # Vt = V.T

    #print("la taille de U     est", U.shape)
    #print("la taille de Sigma est", Sigma.shape)
    #print("la taille de V     est", V.shape)
    #print("la taille de Vt    est", Vt.shape)
    #print("la taille de  Phi  est",Phi.shape)

    # --------------------------------------------------------
    # Sauvegarde optionnelle
    # --------------------------------------------------------
    #outdir = os.path.join(CFD, "output_mpi/khrti")
    #os.makedirs(outdir, exist_ok=True)

   # np.save(os.path.join(outdir, "U_modes.npy"), U)
   # np.save(os.path.join(outdir, "Sigma.npy"), Sigma)
   # np.save(os.path.join(outdir, "V.npy"), V)
   # np.save(os.path.join(outdir, "Vt.npy"), Vt)
   # np.save(os.path.join(outdir,"lamda.npy"),lamda)
   # np.save(os.path.join(outdir,"Phi.npy"),Phi)

   # print("\nFichiers sauvegardés dans :", outdir)
   # print(" - U_modes.npy")
   # print(" - Sigma.npy")
   # print(" - V.npy")
  #  print(" - Vt.npy")
 #   print("enregistrement de lamda")

