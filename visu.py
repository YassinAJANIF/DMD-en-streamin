#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# Fichiers d'entrée
# ============================================================
FILE_NEW = "/home/yaajanif/Projet2/data/data_parallel/lambda_new_dmd.npy"
FILE_CLASSIC = "/home/yaajanif/Projet2/data/data_parallel/lambda_classic_dmd.npy"

# ============================================================
# Répertoire courant
# ============================================================
OUT_DIR = os.getcwd()
FIG_PATH = os.path.join(OUT_DIR, "ritz_values_comparison.png")

# ============================================================
# Chargement
# ============================================================
lam_new = np.load(FILE_NEW)
lam_classic = np.load(FILE_CLASSIC)

lam_new = np.asarray(lam_new).ravel()
lam_classic = np.asarray(lam_classic).ravel()

print("============================================================")
print("Chargement des valeurs propres")
print("============================================================")
print("Fichier NEW-DMD      :", FILE_NEW)
print("Fichier DMD classique:", FILE_CLASSIC)
print("Nb lambda_new        :", lam_new.size)
print("Nb lambda_classic    :", lam_classic.size)
print("Figure sauvegardée dans :", FIG_PATH)
print()

# ============================================================
# Figure dans le plan complexe
# ============================================================
fig, ax = plt.subplots(figsize=(8, 8))

# Cercle unité complet
theta = np.linspace(0.0, 2.0 * np.pi, 1000)
x_circle = np.cos(theta)
y_circle = np.sin(theta)
ax.plot(x_circle, y_circle, "--", linewidth=1.5, label="Cercle unité")

# Valeurs propres
ax.scatter(lam_new.real, lam_new.imag, marker="o", s=80, label="NEW-DMD")
ax.scatter(lam_classic.real, lam_classic.imag, marker="x", s=100, label="DMD classique")

# Axes
ax.axhline(0.0, linewidth=1.0)
ax.axvline(0.0, linewidth=1.0)

# Forcer l'affichage du cercle complet
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)

ax.set_xlabel("Partie réelle")
ax.set_ylabel("Partie imaginaire")
ax.set_title("Valeurs propres DMD dans le plan complexe")
ax.set_aspect("equal", adjustable="box")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.savefig(FIG_PATH, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Figure créée avec succès :", FIG_PATH)
