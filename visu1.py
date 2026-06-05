#!/usr/bin/env python3

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment


# ============================================================
# Chemins des fichiers
# ============================================================
FILE_INCREMENTAL = "/home/yaajanif/Projet_test/output_mpi/khrti/lamda.npy"     ##dmd parallel
FILE_CLASSIC     = "/home/yaajanif/Projet_test/DMD_troncated/lambda_dmd.npy"         ###  dmd classqiz
#FILE_INCREMENTAL="/home/yaajanif/Projet2/DMD_troncated/lambda_dmd.npy"    ####dmd randomized
#FILE_INCREMENTAL="/home/yaajanif/Projet2/DMD_non_incrementale/lambda_dmd.npy"       ## dmd avec un seul passe sans streaming 
#FILE_CLASSIC = "/home/yaajanif/Projet2/DMD_exacte/lambda_dmd.npy"  #  lambda_dmd_full.txt

#FILE_INCREMENTAL = "/home/yaajanif/Projet_test/randomized_DMD/lambda_discrete_float32.npy"
#FILE_INCREMENTAL="/home/yaajanif/Projet_test/DMD_troncated/lambda_dmd.npy"





OUT_DIR  = os.getcwd()
FIG_PATH = os.path.join(OUT_DIR, "comparaison_valeurs_propres_rigoureuse_sans_segments.png")
TXT_PATH = os.path.join(OUT_DIR, "comparaison_valeurs_propres_rigoureuse.txt")


# ============================================================
# Chargement
# ============================================================
lam_inc = np.load(FILE_INCREMENTAL)
lam_cls = np.load(FILE_CLASSIC)

lam_inc = np.asarray(lam_inc).ravel().astype(np.complex128)
lam_cls = np.asarray(lam_cls).ravel().astype(np.complex128)

print("============================================================")
print("Chargement des valeurs propres")
print("============================================================")
print(f"Méthode incrémentale : {FILE_INCREMENTAL}")
print(f"Méthode classique    : {FILE_CLASSIC}")
print(f"Nb valeurs propres incrémentale : {lam_inc.size}")
print(f"Nb valeurs propres classique    : {lam_cls.size}")
print()


# ============================================================
# Vérifications
# ============================================================
if lam_inc.size == 0 or lam_cls.size == 0:
    raise ValueError("Un des fichiers ne contient aucune valeur propre.")


# ============================================================
# Matrice de coût : distance complexe complète
# C[i,j] = |lam_inc[i] - lam_cls[j]|
# ============================================================
cost_matrix = np.abs(lam_inc[:, None] - lam_cls[None, :])


# ============================================================
# Appariement optimal global (Hongrois)
# ============================================================
row_ind, col_ind = linear_sum_assignment(cost_matrix)


# ============================================================
# Construction des paires optimales
# Erreur relative symétrique :
#   |z1-z2| / max(|z1|, |z2|, eps)
# ============================================================
eps = 1e-14

pairs = []

for i, j in zip(row_ind, col_ind):
    z_inc = lam_inc[i]
    z_cls = lam_cls[j]

    err_abs = abs(z_inc - z_cls)
    denom   = max(abs(z_inc), abs(z_cls), eps)
    err_rel = err_abs / denom

    pairs.append({
        "idx_inc": i,
        "idx_cls": j,
        "lambda_inc": z_inc,
        "lambda_cls": z_cls,
        "err_abs": err_abs,
        "err_rel": err_rel,
    })


# Tri par erreur absolue croissante pour affichage
pairs_sorted = sorted(pairs, key=lambda p: p["err_abs"])


# ============================================================
# Valeurs non appariées si tailles différentes
# ============================================================
matched_inc = set(row_ind.tolist())
matched_cls = set(col_ind.tolist())

unmatched_inc = [i for i in range(lam_inc.size) if i not in matched_inc]
unmatched_cls = [j for j in range(lam_cls.size) if j not in matched_cls]


# ============================================================
# Statistiques
# ============================================================
abs_errors = np.array([p["err_abs"] for p in pairs_sorted], dtype=np.float64)
rel_errors = np.array([p["err_rel"] for p in pairs_sorted], dtype=np.float64)

print("============================================================")
print("Comparaison rigoureuse des valeurs propres")
print("============================================================")
print("Appariement : optimal global (algorithme hongrois)")
print()

for k, p in enumerate(pairs_sorted):
    print(f"Paire {k:2d} : idx_inc={p['idx_inc']:2d}, idx_cls={p['idx_cls']:2d}")
    print(f"   lambda_inc      = {p['lambda_inc']}")
    print(f"   lambda_cls      = {p['lambda_cls']}")
    print(f"   erreur absolue  = {p['err_abs']:.6e}")
    print(f"   erreur relative = {p['err_rel']:.6e}")

print()
print("============================================================")
print("Statistiques globales sur les paires appariées")
print("============================================================")
print(f"Nombre de paires appariées = {len(pairs_sorted)}")
print(f"Erreur absolue min   = {abs_errors.min():.6e}")
print(f"Erreur absolue mean  = {abs_errors.mean():.6e}")
print(f"Erreur absolue max   = {abs_errors.max():.6e}")
print(f"Erreur relative min  = {rel_errors.min():.6e}")
print(f"Erreur relative mean = {rel_errors.mean():.6e}")
print(f"Erreur relative max  = {rel_errors.max():.6e}")
print()

print("============================================================")
print("Valeurs propres non appariées")
print("============================================================")
print(f"Non appariées côté incrémental : {len(unmatched_inc)}")
print(f"Non appariées côté classique   : {len(unmatched_cls)}")
print()

if unmatched_inc:
    print("Indices non appariés (incrémental) :")
    for i in unmatched_inc:
        print(f"   idx_inc={i:2d} -> {lam_inc[i]}")

if unmatched_cls:
    print("Indices non appariés (classique) :")
    for j in unmatched_cls:
        print(f"   idx_cls={j:2d} -> {lam_cls[j]}")


# ============================================================
# Sauvegarde rapport texte
# ============================================================
with open(TXT_PATH, "w") as f:
    f.write("Comparaison rigoureuse des valeurs propres DMD\n")
    f.write("=============================================\n\n")
    f.write(f"Fichier incrémental : {FILE_INCREMENTAL}\n")
    f.write(f"Fichier classique   : {FILE_CLASSIC}\n")
    f.write(f"Nb incrémental      : {lam_inc.size}\n")
    f.write(f"Nb classique        : {lam_cls.size}\n")
    f.write("Appariement         : optimal global (algorithme hongrois)\n\n")

    f.write("Paires appariées\n")
    f.write("----------------\n")
    for k, p in enumerate(pairs_sorted):
        f.write(f"Paire {k:2d} : idx_inc={p['idx_inc']}, idx_cls={p['idx_cls']}\n")
        f.write(f"   lambda_inc      = {p['lambda_inc']}\n")
        f.write(f"   lambda_cls      = {p['lambda_cls']}\n")
        f.write(f"   erreur absolue  = {p['err_abs']:.16e}\n")
        f.write(f"   erreur relative = {p['err_rel']:.16e}\n")

    f.write("\nStatistiques globales sur les paires appariées\n")
    f.write("----------------------------------------------\n")
    f.write(f"Nombre de paires appariées = {len(pairs_sorted)}\n")
    f.write(f"Erreur absolue min   = {abs_errors.min():.16e}\n")
    f.write(f"Erreur absolue mean  = {abs_errors.mean():.16e}\n")
    f.write(f"Erreur absolue max   = {abs_errors.max():.16e}\n")
    f.write(f"Erreur relative min  = {rel_errors.min():.16e}\n")
    f.write(f"Erreur relative mean = {rel_errors.mean():.16e}\n")
    f.write(f"Erreur relative max  = {rel_errors.max():.16e}\n")

    f.write("\nValeurs propres non appariées\n")
    f.write("-----------------------------\n")
    f.write(f"Non appariées côté incrémental : {len(unmatched_inc)}\n")
    for i in unmatched_inc:
        f.write(f"   idx_inc={i} -> {lam_inc[i]}\n")

    f.write(f"\nNon appariées côté classique   : {len(unmatched_cls)}\n")
    for j in unmatched_cls:
        f.write(f"   idx_cls={j} -> {lam_cls[j]}\n")


# ============================================================
# Figure : plan complexe sans segments d'appariement
# ============================================================
fig, ax = plt.subplots(figsize=(8, 8))

theta = np.linspace(0.0, 2.0 * np.pi, 500)
ax.plot(np.cos(theta), np.sin(theta), "--", label="Cercle unité")

ax.scatter(lam_inc.real, lam_inc.imag, marker="o", s=70, label="Parallèle+Incrémentale")
ax.scatter(lam_cls.real, lam_cls.imag, marker="x", s=70, label="DMD classique")

# Marquer les non-appariées, s'il y en a
if unmatched_inc:
    z = lam_inc[unmatched_inc]
    ax.scatter(
        z.real, z.imag,
        marker="s", s=100, facecolors="none",
        label="Inc. non appariées"
    )

if unmatched_cls:
    z = lam_cls[unmatched_cls]
    ax.scatter(
        z.real, z.imag,
        marker="d", s=100, facecolors="none",
        label="Class. non appariées"
    )

ax.axhline(0.0, linewidth=1.0)
ax.axvline(0.0, linewidth=1.0)

ax.set_xlabel("Partie réelle")
ax.set_ylabel("Partie imaginaire")
ax.set_title("Comparaison des valeurs propres DMD (sans segments)")
ax.set_aspect("equal", adjustable="box")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.savefig(FIG_PATH, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Figure sauvegardée : {FIG_PATH}")
print(f"Rapport sauvegardé : {TXT_PATH}")
