import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# =============================================================================
# Chargement des données
# =============================================================================
#file_input = "/home/yaajanif/Projet_test/DMD_troncated/Phi_exact_dmd.npy"
file_input = "/home/yaajanif/Projet_test/output_mpi/khrti/Phi.npy"

x0 = np.load("data/data_parallel/Batch_0_data.npy")
x0 = x0[:, 0]

#algo= "DMD_classique"
algo = "DMD_incremental"

print("le type de l algo utilsé est ", algo)
index_mode = 6

Phi = np.load(file_input)
print("la taille de Phi est ", Phi.shape)

# =============================================================================
# Vérifications de base
# =============================================================================
if Phi.ndim != 2:
    raise ValueError(f"Phi doit être une matrice 2D. Shape trouvée : {Phi.shape}")

if x0.ndim != 1:
    raise ValueError(f"x0 doit être un vecteur 1D. Shape trouvée : {x0.shape}")

if Phi.shape[0] != x0.shape[0]:
    raise ValueError(
        f"Incohérence de dimensions : Phi.shape[0] = {Phi.shape[0]} "
        f"alors que x0.shape[0] = {x0.shape[0]}"
    )

# =============================================================================
# Calcul des amplitudes et tri
# =============================================================================


b = np.linalg.pinv(Phi) @ x0
idx = np.argsort(np.abs(b))[::-1]

print("la taille de b est ",b.shape)
Phi = Phi[:, idx]


print("la valeur de b",b)
print("les indecs sont",idx)
if not (0 <= index_mode < Phi.shape[1]):
    raise ValueError(
        f"index_mode invalide : {index_mode}. "
        f"Il doit être entre 0 et {Phi.shape[1]-1}"
    )

print(f"le mode est {index_mode+1}")

test2 = np.max(np.real(Phi[:, index_mode]))
test1 = np.min(np.real(Phi[:, index_mode]))

print("le max du modes est ", test2)
print("le min du modes est ", test1)

# =============================================================================
# Paramètres du maillage
# =============================================================================
nx = 199
ny = 449
N = nx * ny

if Phi.shape[0] != N:
    raise ValueError(
        f"Le nombre de DOF dans Phi ({Phi.shape[0]}) "
        f"n'est pas égal à nx*ny = {N}."
    )

# =============================================================================
# Colormap plus rigoureuse : divergente et centrée sur zéro
# Pour un mode DMD réel, il est préférable d'utiliser une palette
# visuellement symétrique entre les valeurs négatives et positives.
# =============================================================================
cmap_custom = plt.get_cmap("seismic_r").copy()

# =============================================================================
# Normalisation symétrique centrée sur 0
# On travaille ici sur la partie réelle du mode sélectionné.
# Le percentile 98 permet de limiter l'effet de quelques valeurs extrêmes.
# =============================================================================
mode_vec = np.real(Phi[:, index_mode])

# Selon ton organisation mémoire, order='F' peut être correct.
# Si jamais l'image semble non physique, tester aussi reshape((ny, nx)).T
mode_data = mode_vec.reshape((nx, ny), order='F')

abs_mode = np.abs(mode_data)
vmax = np.percentile(abs_mode, 98)

# Sécurité : éviter vmax = 0
if vmax <= 0:
    vmax = np.max(abs_mode)

if vmax <= 0:
    raise ValueError("Le mode sélectionné semble nul partout.")

vmin = -vmax
norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

print("vmin =", vmin)
print("vmax =", vmax)

# =============================================================================
# Figure
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# =============================================================================
# Champ DMD
# On impose des niveaux symétriques pour rester cohérent avec TwoSlopeNorm.
# =============================================================================
levels_filled = np.linspace(vmin, vmax, 121)

cf = ax.contourf(
    mode_data,
    levels=levels_filled,
    cmap=cmap_custom,
    norm=norm,
    extend='both'
)

# =============================================================================
# Contours subtils pour ajouter de la profondeur (optionnel)
# =============================================================================
levels_lines = np.linspace(vmin, vmax, 21)

ax.contour(
    mode_data,
    levels=levels_lines,
    colors='white',
    linewidths=0.15,
    alpha=0.3
)

# =============================================================================
# Cylindre noir (comme dans l'image de référence)
# Attention : sa position doit être cohérente avec le reshape utilisé.
# =============================================================================
cylinder = plt.Circle((52, 100), 24, color='black', zorder=5)
ax.add_patch(cylinder)

# =============================================================================
# Colorbar discrète
# =============================================================================
cbar = fig.colorbar(
    cf,
    ax=ax,
    orientation='vertical',
    fraction=0.03,
    pad=0.02,
    shrink=0.85
)
cbar.set_label('Amplitude (partie réelle)', fontsize=8)
cbar.ax.tick_params(labelsize=7)

# =============================================================================
# Mise en forme des axes
# =============================================================================
ax.set_aspect('equal')
ax.set_xlim(0, ny)
ax.set_ylim(0, nx)
ax.axis('off')   # enlève les axes pour un rendu propre
                 # (comme l'image de référence)

ax.set_title(
    f"DMD mode {index_mode + 1}  —  {algo}  (partie réelle)",
    fontsize=9,
    pad=6,
    color='#222222'
)

# =============================================================================
# Sauvegarde
# =============================================================================
out_dir = "Mode_DMD"
os.makedirs(out_dir, exist_ok=True)

out_path = os.path.join(out_dir, f"DMD_mode{index_mode+1}-{algo}.png")

plt.tight_layout()
plt.savefig(
    out_path,
    dpi=200,
    bbox_inches='tight',
    facecolor='white'
)
plt.show()

print("Figure sauvegardée dans :", out_path)
