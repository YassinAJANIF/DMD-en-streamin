#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

Serial version of the Levy–Lindenbaum approach, using a streaming workflow (one batch at a time)
Steps:
1) Load the initial batch and initialize the SVD.
2) Load the next batch and incorporate it into the current SVD.
3) Print total elapsed time.

Notes:
- Paths are resolved relative to this file.
- Keep it simple: no extra dependencies, no complex path logic.
"""

import os
import sys
import time
import numpy as np
THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)


DATA_DIR = os.path.join(THIS_DIR, "data", "data_serial")


from serial_svd.incrementale_svd import Serial_Incremental_SVD_Paper  # your serial SVD implementation


svd_stream = Serial_Incremental_SVD_Paper(K=10, ff=1.0)
A0= os.path.join(DATA_DIR, "Batch_0_data.npy")
A1= os.path.join(DATA_DIR, "Batch_1_data.npy")
A2=os.path.join(DATA_DIR, "Batch_2_data.npy")

data_originale=os.path.join(DATA_DIR, "matrix.npy")

data_originale=np.load(data_originale)



print("la taille de data_originale",data_originale.shape)
#A1=np.asnumpy(A1)

# Load the initial and next batches
A0 = np.load(A0)

A1 = np.load(A1)

A2=np.load(A2)

# Calcul de la SVD

svd_stream.initialize(n_rows=A0.shape[0])

svd_stream.incorporate_data(A0)
svd_stream.incorporate_data(A1)
svd_stream.incorporate_data(A2)
A_rec = svd_stream.reconstruct()

S=np.array(svd_stream._singular_values)






#S=np.array(SerSVD._singular_values)

S=np.array(S)
print(S.shape)

#s=np.diag(s)
np.savetxt("Sigma_serial.dat",S)






print("la taille de S",S.shape)

print("la taille de A_rec",A_rec.shape)
print("U shape :", svd_stream._modes.shape)
print("S shape :", svd_stream._singular_values.shape)
print("V shape :", svd_stream.temporal_modes.shape)
print("A_rec shape :", A_rec.shape)

#-------------------------------------------------------------#
#                      Comparaison avec le calcul             # 
#-------------------------------------------------------------#

erreur_relative=np.linalg.norm(data_originale - A_rec)/np.linalg.norm(data_originale)


print(f"l erreur relative obtenu est {erreur_relative}")


#-----------------------------------------------------------------#
#              comparaison valeur singulier                       #
#-----------------------------------------------------------------#


sigma_pypar=np.loadtxt("Sigma_serial_pypar.dat")
sigma_baker=np.loadtxt("Sigma_serial.dat")



print("sigma_pypar--->",sigma_pypar)
print("||")
print("||")
print("sigma_baker--->",sigma_baker)

print("la taille de sigma_pypar",type(sigma_pypar))


erreur_sigma=np.linalg.norm(sigma_pypar-sigma_baker)/np.linalg.norm(sigma_pypar)

print(f"l erreur relative entre les sigma{erreur_sigma}")




