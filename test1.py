import numpy as np
from scipy import linalg




def dmd(X, r=None):
    X1, X2 = X[:, :-1], X[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    if r is not None:
        U, S, Vh = U[:, :r], S[:r], Vh[:r, :]
    A_tilde = U.conj().T @ X2 @ Vh.conj().T @ np.diag(1/S)
    eigenvalues, eigenvectors = np.linalg.eig(A_tilde)
    Phi = X2 @ Vh.conj().T @ np.diag(1/S) @ eigenvectors
    return Phi, eigenvalues
















#  load the data

A=np.load("/home/yaajanif/Projet2/data/data_parallel/B.npy")



print("la taille de A",A.shape)


#compute the DMD

X=A[:,:-1]
Y=A[:,1:]
Phi,lamda =dmd(X,r=6)

np.save("/home/yaajanif/Projet2/DMD_troncated/Phi_exact_dmd.npy",Phi)
np.save("/home/yaajanif/Projet2/DMD_troncated/lambda_dmd.npy",lamda)


