from fenics import *
from mshr import *
import numpy as np
import os

# ============================================================
# Paramètres utilisateur
# ============================================================
phi_file = "/home/yaajanif/Projet2/output_mpi/khrti/Phi.npy"      # chemin vers Phi.npy
mode_idx = 5              # mode demandé (index Python : 0 = 1er mode)
out_file = f"dmd_mode_{mode_idx+1}.xdmf"

# Choix de ce qu'on visualise : "real", "imag", "abs"
part = "real"

# ============================================================
# Reconstruction du même maillage
# ============================================================
channel = Rectangle(Point(0, 0), Point(2.2, 0.41))
cylinder = Circle(Point(0.2, 0.2), 0.05)
domain = channel - cylinder
mesh = generate_mesh(domain, 256)

# Espace vectoriel P2
V = VectorFunctionSpace(mesh, "P", 2)

print("V.dim() =", V.dim())

# ============================================================
# Chargement de Phi
# ============================================================
Phi = np.load(phi_file)
print("Phi.shape =", Phi.shape)

if mode_idx < 0 or mode_idx >= Phi.shape[1]:
    raise ValueError("Indice de mode invalide")

mode_vec = Phi[:, mode_idx]

if len(mode_vec) != V.dim():
    raise ValueError(
        f"Taille du mode = {len(mode_vec)}, mais V.dim() = {V.dim()}.\n"
        "Le maillage ou l'espace n'est probablement pas le bon."
    )

# ============================================================
# Choix de la partie à visualiser
# ============================================================
if np.iscomplexobj(mode_vec):
    if part == "real":
        data = np.real(mode_vec)
    elif part == "imag":
        data = np.imag(mode_vec)
    elif part == "abs":
        data = np.abs(mode_vec)
    else:
        raise ValueError("part doit être 'real', 'imag' ou 'abs'")
else:
    data = mode_vec

# ============================================================
# Création de la fonction FEniCS
# ============================================================
mode_fun = Function(V)
mode_fun.vector()[:] = data
mode_fun.rename(f"DMD_mode_{mode_idx+1}", f"DMD_mode_{mode_idx+1}")

# ============================================================
# Sauvegarde pour ParaView
# ============================================================
xdmf = XDMFFile(out_file)
xdmf.write(mode_fun)
xdmf.close()

print(f"Fichier sauvegardé : {out_file}")
