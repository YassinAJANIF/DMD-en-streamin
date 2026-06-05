import numpy as np 


#load the original data
A=np.load("/home/yaajanif/Projet2/data/data_parallel/B.npy")

#load the DMD modes
Phi=np.load("/home/yaajanif/Projet2/output_mpi/khrti/Phi.npy")

lamda=np.load("/home/yaajanif/Projet2/output_mpi/khrti/lamda.npy")


b0=A[:,0]

print("la taille de b0",b0.shape)

print("la taille de lamda",lamda.shape)


#  start comptuing the amplitude 

# please chose the order of magnetude i


k=80
# calcul de psudo inverse 

Phi_dagger = np.linalg.pinv(Phi)




b_init=np.matmul(Phi_dagger,b0)

print("la taille de b_init ",b_init.shape)


# compute the  reconstruction: 


lamda_k=np.diag(lamda**k)

#print("landa===",np.diag((lamda)))
X_k=Phi@lamda_k@b_init


bk=A[:,k]

print("la taille de X_k",X_k.shape)

# Calcul l'erreur de la reconstruction

reconstruction_error=np.linalg.norm(X_k-bk)/np.linalg.norm(bk)


print(f"l erreur de la reconstruction est ", reconstruction_error)














