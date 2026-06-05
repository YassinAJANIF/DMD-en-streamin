import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
 
# =============================================================================
# Chargement des données
# =============================================================================
#file_input = "/home/yaajanif/Projet_test/DMD_troncated/Phi_exact_dmd.npy"
file_input="/home/yaajanif/Projet_test/output_mpi/khrti/Phi.npy"

x0 = np.load("data/data_parallel/Batch_0_data.npy")
x0 = x0[:, 0]
 
#algo        = "DMD_classique"
algo="DMD_incremental"

print("le type de l algo utilsé est ",algo)
index_mode  = 2
 
Phi = np.load(file_input)
print("la taille de Phi est ", Phi.shape)
 
# =============================================================================
# Calcul des amplitudes et tri
# =============================================================================
b   = np.linalg.pinv(Phi) @ x0
idx = np.argsort(np.abs(b))[::-1]
Phi = Phi[:, idx]
print(b)
print(f"le mode est {index_mode+1}")

test2=np.max(np.real(Phi[:,index_mode]))
test1=np.min(np.real(Phi[:,index_mode]))

print("le max du modes est ",test2)

print("le min du modes est ",test1)

# =============================================================================
# Paramètres du maillage
# =============================================================================
nx = 199
ny = 449
 
# =============================================================================
# Colormap personnalisée : gris clair → blanc → rouge/orange
# (correspond à l'image de référence)
# =============================================================================
colors_custom = [
    (0.55, 0.55, 0.58),   # gris moyen-foncé  (valeurs très négatives)
    (0.78, 0.78, 0.80),   # gris clair         (valeurs négatives)
    (0.95, 0.95, 0.95),   # blanc cassé        (zéro)
    (1.00, 0.88, 0.80),   # orange très pâle   (valeurs légèrement positives)
    (0.97, 0.55, 0.35),   # orange-rouge       (valeurs moyennement positives)
    (0.82, 0.10, 0.08),   # rouge foncé        (valeurs très positives)
]
 
# Positions : centrée sur le zéro (0.5)
nodes = [0.0, 0.30, 0.50, 0.65, 0.82, 1.0]
 
cmap_custom = LinearSegmentedColormap.from_list(
    "gray_white_red", list(zip(nodes, colors_custom))
)
 
# =============================================================================
# Normalisation symétrique centrée sur 0
# =============================================================================
mode_data = np.real(Phi[:, index_mode]).reshape((nx, ny), order='F')
 
vmax = np.percentile(np.abs(mode_data), 98)   # évite les outliers
vmin = -vmax
norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
 
# =============================================================================
# Figure
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
 
# Champ DMD
cf = ax.contourf(
    mode_data,
    levels= 120,
    cmap=cmap_custom,
    norm=norm,
    extend='both'
)
 
# Contours subtils pour ajouter de la profondeur (optionnel)
ax.contour(
    mode_data,
    levels=20,
    colors='white',
    linewidths=0.15,
    alpha=0.3
)
 
# Cylindre noir (comme dans l'image de référence)
cylinder = plt.Circle((52, 100), 24, color='black', zorder=5)
ax.add_patch(cylinder)
 
# Colorbar discrète
cbar = fig.colorbar(cf, ax=ax, orientation='vertical',
                    fraction=0.03, pad=0.02, shrink=0.85)
cbar.set_label('Amplitude (partie réelle)', fontsize=8)
cbar.ax.tick_params(labelsize=7)
 
# Mise en forme des axes
ax.set_aspect('equal')
ax.set_xlim(0, ny)
ax.set_ylim(0, nx)
ax.axis('off')                      # enlève les axes pour un rendu propre
                                    # (comme l'image de référence)
 
ax.set_title(
    f"DMD mode {index_mode + 1}  —  {algo}  (partie réelle)",
    fontsize=9, pad=6, color='#222222'
)
 
plt.tight_layout()
plt.savefig(
    f"Mode_DMD/DMD_mode{index_mode+1}-{algo}.png",
    dpi=200,
    bbox_inches='tight',
    facecolor='white'
)
plt.show()
print("Figure sauvegardée.")
