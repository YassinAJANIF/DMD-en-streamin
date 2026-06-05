import numpy as np 

import matplotlib.pyplot as plt 


###load the data

#file_input="/home/yaajanif/Projet_test/output_mpi/khrti/Phi.npy"


file_input="/home/yaajanif/Projet_test/DMD_troncated/Phi_exact_dmd.npy"
x0=np.load("data/data_parallel/Batch_0_data.npy")
x0=x0[:,0]

####

algo="DMD_classique"
#algo="DMD_incrémentale"

index_mode=2

Phi=np.load(file_input)
print("la taille de Phi est ",Phi.shape)



### Calcul de l'amplitude 


b = np.linalg.pinv(Phi) @ x0


idx = np.argsort(np.abs(b))[::-1]




Phi = Phi[:, idx]

#### coordonées du maillage :
m		= 199
n		= 449
nx		= 199
ny		= 449



###



fig, ax = plt.subplots(figsize=(5, 1.8))

cylinder = plt.Circle((52, 100), 24, color='gray')

c = ax.contourf(np.real(Phi[:, index_mode]).reshape((nx, ny), order='F'),cmap='jet')

ax.add_patch(cylinder)

ax.set(title=f"DMD mode {index_mode+1} for {algo} version (real part)")

ax.set(title=f"DMD mode {index_mode+1} for {algo} version(real_part)")
plt.savefig(f"Mode_DMD/DMD mode{index_mode}-{algo}.png")
plt.show()



