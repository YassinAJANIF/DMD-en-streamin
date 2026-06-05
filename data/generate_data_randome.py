import numpy as np
import os
import shutil

# ============================================================
# Paramètres
# ============================================================
save_dir = "/scratch/nautilus/projects/CEFIPRA/yassin/DMD_Performance_data"
os.makedirs(save_dir, exist_ok=True)

num_batches_to_create =10
num_ranks =8

n_rows = 1000000
n_cols = 10

# Graine fixe pour garantir la reproductibilité
seed = 12345

# ============================================================
# Génération reproductible de la matrice
# ============================================================
rng = np.random.default_rng(seed)
matrix = rng.random((n_rows, n_cols), dtype=np.float32)

# ============================================================
# Étape 1 : générer batch_0
# ============================================================
rows_per_rank = matrix.shape[0] // num_ranks

for rank in range(num_ranks):
    start_row = rank * rows_per_rank
    end_row = (rank + 1) * rows_per_rank if rank != num_ranks - 1 else matrix.shape[0]

    rank_data = matrix[start_row:end_row, :]

    output_path = os.path.join(save_dir, f"points_rank_{rank}_batch_0.npy")
    np.save(output_path, rank_data)

    print(f"Rank {rank}: batch_0 sauvegardé avec shape {rank_data.shape}")

# ============================================================
# Étape 2 : copier batch_0 vers les autres batchs
# ============================================================
for batch in range(1, num_batches_to_create):
    for rank in range(num_ranks):
        src = os.path.join(save_dir, f"points_rank_{rank}_batch_0.npy")
        dst = os.path.join(save_dir, f"points_rank_{rank}_batch_{batch}.npy")
        shutil.copyfile(src, dst)

print(f"✅ Données générées de manière reproductible dans : {save_dir}")
print(f"✅ Nombre de batchs créés : {num_batches_to_create}")
print(f"✅ Nombre de ranks : {num_ranks}")
print(f"✅ Seed utilisée : {seed}")

