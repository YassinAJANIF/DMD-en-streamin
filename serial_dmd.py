#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Version séquentielle streaming :
- lit automatiquement tous les Batch_*_data.npy dans un répertoire
- incorpore les batches un par un dans la SVD incrémentale
- calcule la NEW-DMD à partir de la SVD incrémentale
- calcule la DMD classique à partir de la matrice complète A.npy
- compare les valeurs propres et les modes
"""

import os
import re
import sys
import glob
import numpy as np

from serial_svd.incrementale_svd import Serial_Incremental_SVD_Paper


# ============================================================
# NEW-DMD basée sur la SVD incrémentale
# ============================================================
def new_dmd(U, Sigma, Vt):
    T = np.diag(Sigma) @ Vt
    print("T.shape =", T.shape)

    TL = T[:, :-1]
    TR = T[:, 1:]

    U1, s1, Vt1 = np.linalg.svd(TL, full_matrices=False)
    V1 = Vt1.T

    tol = 1e-14
    s1_inv = np.array([1.0 / x if x > tol else 0.0 for x in s1])#, dtype=np.float64)
    Sigma1_inv = np.diag(s1_inv)

    A_tilde = U1.conj().T @ TR @ V1 @ Sigma1_inv
    print("NEW-DMD - A_tilde.shape =", A_tilde.shape)

    Lambda, W = np.linalg.eig(A_tilde)

    # modes projetés
    Phi = U @ U1 @ W

    return Phi, Lambda


# ============================================================
# DMD classique séquentielle
# ============================================================
def compute_DMD_classic_sequential(X, r):
    X1 = X[:, :-1]
    X2 = X[:, 1:]

    U, s, Vh = np.linalg.svd(X1, full_matrices=False)

    #r_eff = min(r, len(s))
    r_eff=r
    U = U[:, :r_eff]
    s = s[:r_eff]
    V = Vh[:r_eff, :].T

    tol = 1e-14
    s_inv = np.array([1.0 / x if x > tol else 0.0 for x in s])#, dtype=np.float64)
    Sigma_inv = np.diag(s_inv)

    A_tilde = U.conj().T @ X2 @ V @ Sigma_inv
    print("CLASSIQUE - A_tilde.shape =", A_tilde.shape)

    Lambda, W = np.linalg.eig(A_tilde)

    # modes exacts
    Phi = X2 @ V @ Sigma_inv @ W

    return Phi, Lambda


# ============================================================
# Outils de comparaison
# ============================================================
def sort_modes_by_eigenvalues(Lambda, Phi):
    idx = np.lexsort((np.imag(Lambda), np.real(Lambda)))
    return Lambda[idx], Phi[:, idx]


def compare_dmd_modes_no_greedy(Phi_new, Lambda_new, Phi_classic, Lambda_classic):
    Lambda_new, Phi_new = sort_modes_by_eigenvalues(Lambda_new, Phi_new)
    Lambda_classic, Phi_classic = sort_modes_by_eigenvalues(Lambda_classic, Phi_classic)

    n_modes = min(len(Lambda_new), len(Lambda_classic))

    print("\n" + "=" * 70)
    print("Comparaison NEW-DMD vs DMD classique")
    print("=" * 70)

    for k in range(n_modes):
        lam_new = Lambda_new[k]
        lam_c = Lambda_classic[k]

        eig_err = np.abs(lam_new - lam_c) / max(np.abs(lam_c), 1e-14)

        phi_new = Phi_new[:, k]
        phi_c = Phi_classic[:, k]

        denom = max(np.linalg.norm(phi_new) * np.linalg.norm(phi_c), 1e-14)
        cosine_sim = np.abs(np.vdot(phi_new, phi_c)) / denom

        print(f"Mode {k:2d}")
        print(f"   lambda_new      = {lam_new}")
        print(f"   lambda_classic  = {lam_c}")
        print(f"   erreur relative = {eig_err:.6e}")
        print(f"   similarité mode = {cosine_sim:.6e}")

    print("=" * 70)


# ============================================================
# Tri naturel des fichiers Batch_i_data.npy
# ============================================================
def extract_batch_index(path):
    name = os.path.basename(path)
    m = re.search(r"Batch_(\d+)_data\.npy$", name)
    if m is None:
        return -1
    return int(m.group(1))


def list_batch_files(data_dir):
    pattern = os.path.join(data_dir, "Batch_*_data.npy")
    files = glob.glob(pattern)
    files = sorted(files, key=extract_batch_index)
    return files


# ============================================================
# Programme principal
# ============================================================
def main():
    THIS_DIR = os.path.dirname(os.path.realpath(__file__))
    sys.path.append(THIS_DIR)

    DATA_DIR = "/home/yaajanif/Projet2/data/data_parallel"
    A_PATH = os.path.join(DATA_DIR, "A.npy")

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Répertoire introuvable : {DATA_DIR}")

    batch_files = list_batch_files(DATA_DIR)

    if len(batch_files) == 0:
        raise FileNotFoundError(f"Aucun fichier Batch_*_data.npy trouvé dans {DATA_DIR}")

    print("=" * 70)
    print("Batches détectés :")
    print("=" * 70)
    for f in batch_files:
        print(f)
    print()

    if not os.path.exists(A_PATH):
        raise FileNotFoundError(f"Fichier complet introuvable : {A_PATH}")

    # --------------------------------------------------------
    # Initialisation SVD incrémentale
    # --------------------------------------------------------
    svd_stream = Serial_Incremental_SVD_Paper(K=2, ff=1.0)

    # --------------------------------------------------------
    # Lecture du premier batch pour initialiser n_rows
    # --------------------------------------------------------
    first_batch = np.load(batch_files[0])
    print("Premier batch :", batch_files[0], "| shape =", first_batch.shape)

    svd_stream.initialize(n_rows=first_batch.shape[0])

    # --------------------------------------------------------
    # Incorporation streaming de tous les batches
    # --------------------------------------------------------
    for k, batch_path in enumerate(batch_files):
        batch_data = np.load(batch_path)
        print(f"[streaming] batch {k} -> {batch_path} | shape = {batch_data.shape}")
        svd_stream.incorporate_data(batch_data)

    # --------------------------------------------------------
    # Récupération de la SVD incrémentale
    # --------------------------------------------------------
    U = svd_stream._modes
    Sigma = np.array(svd_stream._singular_values)
    Vt = svd_stream.temporal_modes.T

    print("\nSVD incrémentale finale :")
    print("U.shape     =", U.shape)
    print("Sigma.shape =", Sigma.shape)
    print("Vt.shape    =", Vt.shape)

    # --------------------------------------------------------
    # Chargement de la matrice complète pour DMD classique
    # --------------------------------------------------------
    A = np.load(A_PATH)
    print("\nMatrice complète A.shape =", A.shape)

    # Si A est stockée sous forme (n_snap, n_dof), transpose-la
    # Ici on suppose qu'on veut (n_dof, n_snap)
    if A.ndim != 2:
        raise ValueError(f"A.npy doit être une matrice 2D. Shape trouvée : {A.shape}")

    if A.shape[0] < A.shape[1]:
        print("Transpose de A pour la remettre sous forme (n_dof, n_snap)")
        A = A.T

    print("A utilisée pour DMD classique :", A.shape)

    # --------------------------------------------------------
    # NEW-DMD
    # --------------------------------------------------------
    Phi_new, Lambda_new = new_dmd(U, Sigma, Vt)

    # --------------------------------------------------------
    # DMD classique
    # --------------------------------------------------------
    Phi_classic, Lambda_classic = compute_DMD_classic_sequential(A, r=1)
 
    # --------------------------------------------------------
    # Comparaison
    # --------------------------------------------------------
    compare_dmd_modes_no_greedy(Phi_new, Lambda_new, Phi_classic, Lambda_classic)

    print("\nPhi_new.shape      =", Phi_new.shape)
    print("Phi_classic.shape  =", Phi_classic.shape)

    # --------------------------------------------------------
    # Sauvegardes éventuelles
    # --------------------------------------------------------
    np.save(os.path.join(DATA_DIR, "lambda_new_dmd.npy"), Lambda_new)
    np.save(os.path.join(DATA_DIR, "lambda_classic_dmd.npy"), Lambda_classic)

    print("\nValeurs propres sauvegardées dans :")
    print(os.path.join(DATA_DIR, "lambda_new_dmd.npy"))
    print(os.path.join(DATA_DIR, "lambda_classic_dmd.npy"))


# ============================================================
if __name__ == "__main__":
    main()
