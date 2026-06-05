import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Paramètres utilisateur
# ============================================================
phi_file = "/home/yaajanif/Projet_test/DMD_troncated/Phi_exact_dmd.npy"

# Taille de la grille LBM
nx, ny = 420, 180
N = nx * ny

# Mode DMD à afficher (index Python : 0 = premier mode)
mode_index = 3

# Partie du mode à afficher : "real", "imag", "abs"
part_to_plot = "real"

# Champ à afficher : "ux", "uy", "norm"
plot_field = "ux"

# Géométrie utilisée dans la simulation
geometry = "CIRCULAR CYLINDER"   # ou "SQUARE CYLINDER"

# Dossier de sortie
out_dir = "/home/yaajanif/Projet_test/DMD_troncated"
os.makedirs(out_dir, exist_ok=True)

# Nom du fichier image
out_png = os.path.join(
    out_dir,
    f"dmd_mode_{mode_index+1}_{plot_field}_{part_to_plot}.png"
)

# ============================================================
# Construction du masque obstacle
# ============================================================
cx, cy = nx // 4, ny // 2

def obstacle_cylinder(x, y):
    if geometry == "CIRCULAR CYLINDER":
        r = ny // 9
        return (x - cx)**2 + (y - cy)**2 < r**2
    elif geometry == "SQUARE CYLINDER":
        r = ny // 6
        return np.abs((x - cx) + (y - cy)) + np.abs((x - cx) - (y - cy)) < r
    else:
        raise ValueError("geometry must be 'CIRCULAR CYLINDER' or 'SQUARE CYLINDER'")

obstacle = np.fromfunction(obstacle_cylinder, (nx, ny))

# ============================================================
# Chargement de la matrice des modes DMD
# ============================================================
Phi = np.load(phi_file)

print("Shape de Phi_exact_dmd.npy :", Phi.shape)
print("Type :", Phi.dtype)

if Phi.ndim != 2:
    raise ValueError("Phi_exact_dmd.npy doit être une matrice 2D.")

if Phi.shape[0] != 2 * N:
    raise ValueError(
        f"Dimension incompatible.\n"
        f"On attend {2*N} lignes (= 2*nx*ny), "
        f"mais Phi_exact_dmd.npy a {Phi.shape[0]} lignes."
    )

if not (0 <= mode_index < Phi.shape[1]):
    raise ValueError(f"mode_index doit être entre 0 et {Phi.shape[1]-1}")

# ============================================================
# Extraction du mode choisi
# ============================================================
mode = Phi[:, mode_index]

ux = mode[:N].reshape(nx, ny)
uy = mode[N:].reshape(nx, ny)

# ============================================================
# Choix de la partie à afficher
# ============================================================
def select_part(arr, part):
    if part == "real":
        return np.real(arr)
    elif part == "imag":
        return np.imag(arr)
    elif part == "abs":
        return np.abs(arr)
    else:
        raise ValueError("part_to_plot must be 'real', 'imag' or 'abs'")

ux_plot = select_part(ux, part_to_plot)
uy_plot = select_part(uy, part_to_plot)

# ============================================================
# Choix du champ à afficher
# ============================================================
if plot_field == "ux":
    field = ux_plot.copy()
    label = f"Mode {mode_index+1} - u_x ({part_to_plot})"
    title = f"DMD mode {mode_index+1} - u_x ({part_to_plot})"

elif plot_field == "uy":
    field = uy_plot.copy()
    label = f"Mode {mode_index+1} - u_y ({part_to_plot})"
    title = f"DMD mode {mode_index+1} - u_y ({part_to_plot})"

elif plot_field == "norm":
    field = np.sqrt(np.abs(ux)**2 + np.abs(uy)**2)
    label = f"Mode {mode_index+1} - norm"
    title = f"DMD mode {mode_index+1} - norm"

else:
    raise ValueError("plot_field must be 'ux', 'uy' or 'norm'")

# ============================================================
# Masquer l'obstacle
# ============================================================
field[obstacle] = np.nan

# ============================================================
# Colormap
# - pour real/imag de ux ou uy : échelle symétrique autour de 0
#   avec bleu = grandes valeurs positives
# - pour abs / norm : colormap positive
# - cylindre en noir
# ============================================================
if plot_field in ["ux", "uy"] and part_to_plot in ["real", "imag"]:
    vmax = np.nanmax(np.abs(field))
    vmin = -vmax
    cmap = plt.get_cmap("seismic_r").copy()
    cmap.set_bad(color="black")
else:
    vmin = np.nanmin(field)
    vmax = np.nanmax(field)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="black")

# ============================================================
# Tracé
# ============================================================
plt.figure(figsize=(11, 4.5))

im = plt.imshow(
    field.T,
    origin="lower",
    aspect="auto",
    cmap=cmap,
    vmin=vmin,
    vmax=vmax
)

plt.colorbar(im, label=label)
plt.xlabel("x")
plt.ylabel("y")
plt.title(title)
plt.tight_layout()

# ============================================================
# Sauvegarde PNG
# ============================================================
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.close()

print("Image enregistrée dans :", out_png)
