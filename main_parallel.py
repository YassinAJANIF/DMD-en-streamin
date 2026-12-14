#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calcul parallèle SVD/DMD sur données CENTRÉES à partir de fichiers HDF5 :

    Batch_0.h5
    Batch_1.h5
    ...
    Batch_N.h5

Chaque fichier doit contenir le dataset :

    /Rho       shape = (nombre_global_de_DOF, nombre_de_snapshots_du_batch)

Exemple :
    /Rho       shape = (480920400, 20)

Principe :
    - tous les rangs MPI ouvrent le même fichier HDF5 ;
    - chaque rang lit uniquement une tranche de lignes ;
    - chaque rang lit sa portion de rho_mean.h5 et la soustrait à toutes ses colonnes ;
    - le premier batch CENTRÉ est envoyé à SVD.initialize() ;
    - les suivants, eux aussi CENTRÉS, sont envoyés à SVD.incorporate_data() ;
    - la DMD est ensuite calculée ;
    - les modes DMD distribués sont écrits en HDF5 parallèle.

Exécution typique sur Jean-Zay :
    srun python calcul_dmd_batches_h5.py

Prérequis :
    - mpi4py ;
    - NumPy ;
    - h5py compilé avec le support MPI ;
    - package parallel_svd accessible depuis ce script.
"""

import os
import re
import sys
import json
import glob
import traceback
from pathlib import Path

import h5py
import numpy as np
from mpi4py import MPI


# ============================================================
# INITIALISATION MPI
# ============================================================

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


# ============================================================
# CONFIGURATION
# ============================================================

# Répertoire contenant Batch_0.h5, Batch_1.h5, ...
DATA_DIR = Path(
    "/lustre/fsn1/projects/rech/bcs/uiq75ho/Density_khrti/All_batch"
)

# Nom du dataset dans chaque fichier HDF5.
DATASET_NAME = "Rho"

# Champ moyen déjà calculé.
# Chaque rang MPI lira uniquement la même tranche de lignes que celle
# qui lui est attribuée dans les batches.
MEAN_FILE = Path(
    "/lustre/fsn1/projects/rech/bcs/uiq75ho/Density_khrti/All_batch/rho_mean.h5"
)
MEAN_DATASET_NAME = "Rho_mean"

# Répertoire de sortie des résultats DMD calculés sur les données centrées.
RESULTS_DIR = Path(
   "/lustre/fsn1/projects/rech/bcs/uiq75ho/Density_khrti/All_batch/resultats"
)

# Fichier HDF5 contenant les modes DMD distribués.
DMD_MODES_FILE = RESULTS_DIR / "Phi_DMD.h5"
DMD_MODES_DATASET = "Phi"

# Paramètres de la SVD incrémentale.
K = 20  #None
FORGETTING_FACTOR = 1.0
LOW_RANK = True

# Rang adaptatif.
ADAPTIVE_RANK = False #True
MIN_RANK = 5
ENERGY_FRACTION = 0.999
MAX_RANK =20

# Nombre de batches à utiliser.
# None : utiliser tous les batches détectés.
NUM_BATCHES = None

# Type de données utilisé après lecture.
# Mettre None pour conserver le type du fichier.
# Exemples : np.float32, np.float64.
READ_DTYPE = None

# Synchronisation supplémentaire après chaque batch.
# Utile pour le diagnostic, mais peut légèrement augmenter le temps.
BARRIER_AFTER_EACH_BATCH = False


# ============================================================
# CHEMINS ET IMPORT DE LA CLASSE SVD_MPI
# ============================================================

SCRIPT_FILE = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_FILE.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from parallel_svd.incrementale_svd_mpi_oi  import SVD_MPI
except Exception as exc:
    if rank == 0:
        print(
            "\nERREUR : impossible d'importer "
            "'parallel_svd.incrementale_svd_mpi_oi.SVD_MPI'."
        )
        print(f"Répertoire du script : {SCRIPT_DIR}")
        print(f"Détail : {exc}")
    raise


# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def abort_all(message: str, error_code: int = 1) -> None:
    """Affiche un message puis arrête tous les processus MPI."""
    if rank == 0:
        print(f"\nERREUR FATALE : {message}", flush=True)
    comm.Abort(error_code)


def batch_index(path: str) -> int:
    """
    Extrait l'indice numérique d'un fichier Batch_<indice>.h5.

    Exemple :
        Batch_12.h5 -> 12
    """
    match = re.search(r"Batch_(\d+)\.h5$", os.path.basename(path))
    if match is None:
        return sys.maxsize
    return int(match.group(1))


def discover_batch_files(data_dir: Path, requested_number=None):
    """
    Détecte et trie numériquement les fichiers Batch_*.h5.

    Le rang 0 réalise la détection puis diffuse la liste à tous les rangs.
    """
    files = None

    if rank == 0:
        pattern = str(data_dir / "Batch_*.h5")
        detected = sorted(glob.glob(pattern), key=batch_index)

        if not detected:
            raise FileNotFoundError(
                f"Aucun fichier batch trouvé.\n"
                f"Répertoire : {data_dir}\n"
                f"Pattern recherché : {pattern}"
            )

        # Vérification de la numérotation.
        detected_indices = [batch_index(path) for path in detected]

        if any(index == sys.maxsize for index in detected_indices):
            raise ValueError(
                "Au moins un nom de fichier ne respecte pas le format "
                "'Batch_<indice>.h5'."
            )

        if requested_number is None:
            number_to_use = len(detected)
        else:
            if requested_number <= 0:
                raise ValueError("NUM_BATCHES doit être strictement positif.")
            number_to_use = min(int(requested_number), len(detected))

        files = detected[:number_to_use]

        print("\n==============================================")
        print("Détection des batches")
        print("==============================================")
        print(f"Répertoire                  : {data_dir}")
        print(f"Nombre de batches détectés  : {len(detected)}")
        print(f"Nombre de batches utilisés  : {len(files)}")
        print(f"Premier fichier             : {files[0]}")
        print(f"Dernier fichier             : {files[-1]}")
        print("==============================================\n", flush=True)

    files = comm.bcast(files, root=0)
    return files


def compute_local_row_range(global_rows: int):
    """
    Répartit global_rows lignes entre les rangs MPI.

    La différence entre deux rangs est au maximum d'une ligne.

    Retour
    ------
    start : int
        Première ligne globale du rang.
    stop : int
        Première ligne globale non incluse.
    local_rows : int
        Nombre de lignes locales.
    counts : ndarray
        Nombre de lignes de chaque rang.
    offsets : ndarray
        Décalage global de chaque rang.
    """
    base = global_rows // size
    remainder = global_rows % size

    counts = np.full(size, base, dtype=np.int64)
    if remainder > 0:
        counts[:remainder] += 1

    offsets = np.zeros(size, dtype=np.int64)
    if size > 1:
        offsets[1:] = np.cumsum(counts[:-1], dtype=np.int64)

    start = int(offsets[rank])
    local_rows = int(counts[rank])
    stop = start + local_rows

    return start, stop, local_rows, counts, offsets


def inspect_first_batch(batch_file: str, dataset_name: str):
    """
    Lit uniquement les métadonnées du premier batch et les diffuse.

    Cette étape vérifie :
        - que h5py possède le support MPI ;
        - que le dataset existe ;
        - que le dataset est bidimensionnel.
    """
    metadata = None

    if rank == 0:
        if not h5py.get_config().mpi:
            raise RuntimeError(
                "Cette installation de h5py ne possède pas le support MPI. "
                "Il faut utiliser une version de h5py compilée avec HDF5 parallèle."
            )

        with h5py.File(batch_file, "r") as h5file:
            if dataset_name not in h5file:
                available = list(h5file.keys())
                raise KeyError(
                    f"Dataset '/{dataset_name}' absent de {batch_file}. "
                    f"Objets disponibles à la racine : {available}"
                )

            dataset = h5file[dataset_name]

            if dataset.ndim != 2:
                raise ValueError(
                    f"Le dataset '/{dataset_name}' doit être bidimensionnel, "
                    f"mais sa forme est {dataset.shape}."
                )

            metadata = {
                "shape": tuple(int(value) for value in dataset.shape),
                "dtype": str(dataset.dtype),
            }

    metadata = comm.bcast(metadata, root=0)
    return metadata


def inspect_mean_file(mean_file: Path, dataset_name: str, expected_global_rows: int):
    """Vérifie le fichier de moyenne sur le rang 0 puis diffuse ses métadonnées."""
    metadata = None

    if rank == 0:
        if not mean_file.is_file():
            raise FileNotFoundError(
                f"Fichier de moyenne introuvable : {mean_file}"
            )

        with h5py.File(mean_file, "r") as h5file:
            if dataset_name not in h5file:
                raise KeyError(
                    f"Dataset '/{dataset_name}' absent de {mean_file}. "
                    f"Objets disponibles : {list(h5file.keys())}"
                )

            dataset = h5file[dataset_name]

            valid_shape = (
                dataset.ndim == 1
                or (dataset.ndim == 2 and dataset.shape[1] == 1)
            )
            if not valid_shape:
                raise ValueError(
                    f"Le champ moyen doit avoir la forme (N,) ou (N,1), "
                    f"mais sa forme est {dataset.shape}."
                )

            mean_rows = int(dataset.shape[0])
            if mean_rows != expected_global_rows:
                raise ValueError(
                    f"Taille du champ moyen incompatible : "
                    f"{mean_rows} lignes au lieu de {expected_global_rows}."
                )

            metadata = {
                "shape": tuple(int(v) for v in dataset.shape),
                "dtype": str(dataset.dtype),
            }

    return comm.bcast(metadata, root=0)


def read_local_mean_slice(
    mean_file: Path,
    dataset_name: str,
    expected_global_rows: int,
    start: int,
    stop: int,
):
    """
    Lit en parallèle uniquement la portion locale du champ moyen.

    Aucun rang ne charge le champ moyen global. Chaque rang lit exactement
    mean[start:stop], cohérent avec sa partition spatiale des batches.
    """
    with h5py.File(
        mean_file,
        "r",
        driver="mpio",
        comm=comm,
    ) as h5file:
        if dataset_name not in h5file:
            raise KeyError(
                f"[rang {rank}] Dataset '/{dataset_name}' absent de {mean_file}."
            )

        dataset = h5file[dataset_name]

        if int(dataset.shape[0]) != expected_global_rows:
            raise ValueError(
                f"[rang {rank}] Taille du champ moyen incompatible : "
                f"{dataset.shape[0]} au lieu de {expected_global_rows}."
            )

        if dataset.ndim == 1:
            local_mean = dataset[start:stop]
        elif dataset.ndim == 2 and dataset.shape[1] == 1:
            local_mean = dataset[start:stop, 0]
        else:
            raise ValueError(
                f"[rang {rank}] Forme du champ moyen non supportée : "
                f"{dataset.shape}."
            )

    return np.ascontiguousarray(np.asarray(local_mean).reshape(-1))


def center_local_batch(local_data: np.ndarray, local_mean: np.ndarray):
    """
    Centre localement toutes les colonnes du batch : X'_i = X_i - mean.

    local_data : (local_rows, n_snapshots_batch)
    local_mean : (local_rows,)
    """
    local_data = np.asarray(local_data)
    local_mean = np.asarray(local_mean).reshape(-1)

    if local_data.shape[0] != local_mean.size:
        raise ValueError(
            f"[rang {rank}] Dimensions incompatibles pour le centrage : "
            f"local_data={local_data.shape}, local_mean={local_mean.shape}."
        )

    # On garantit un type permettant la soustraction sans perte/cast interdit.
    centered_dtype = np.result_type(local_data.dtype, local_mean.dtype)
    if not (
        np.issubdtype(centered_dtype, np.floating)
        or np.issubdtype(centered_dtype, np.complexfloating)
    ):
        centered_dtype = np.float64

    if local_data.dtype != centered_dtype:
        local_data = np.asarray(local_data, dtype=centered_dtype)

    mean_for_subtraction = np.asarray(local_mean, dtype=centered_dtype)

    # Broadcasting : la même moyenne spatiale locale est soustraite
    # de chacune des colonnes/snapshots du batch.
    local_data -= mean_for_subtraction[:, None]

    return np.ascontiguousarray(local_data)


def read_local_hdf5_slice(
    batch_file: str,
    dataset_name: str,
    expected_global_rows: int,
    start: int,
    stop: int,
    output_dtype=None,
):
    """
    Ouvre collectivement un fichier HDF5 et lit la tranche locale de lignes.

    Tous les rangs ouvrent le même fichier avec le driver MPI-IO.
    """
    with h5py.File(batch_file, "r", driver="mpio", comm=comm) as h5file:
        if dataset_name not in h5file:
            raise KeyError(
                f"[rang {rank}] Dataset '/{dataset_name}' absent de {batch_file}."
            )

        dataset = h5file[dataset_name]

        if dataset.ndim != 2:
            raise ValueError(
                f"[rang {rank}] Dataset non bidimensionnel dans {batch_file} : "
                f"shape={dataset.shape}"
            )

        global_rows, batch_columns = map(int, dataset.shape)

        if global_rows != expected_global_rows:
            raise ValueError(
                f"[rang {rank}] Nombre de lignes incompatible dans {batch_file}. "
                f"Attendu : {expected_global_rows}, trouvé : {global_rows}."
            )

        # Lecture de la tranche locale.
        local_data = dataset[start:stop, :]

    # Le fichier peut être fermé après la lecture : local_data est un ndarray.
    if output_dtype is not None:
        local_data = np.asarray(local_data, dtype=output_dtype)
    else:
        local_data = np.asarray(local_data)

    # Plusieurs opérations BLAS/LAPACK fonctionnent mieux avec un tableau contigu.
    local_data = np.ascontiguousarray(local_data)

    return local_data, batch_columns


def read_local_first_snapshot(
    first_batch_file: str,
    dataset_name: str,
    expected_global_rows: int,
    start: int,
    stop: int,
    output_dtype=None,
):
    """
    Lit uniquement la partie locale du premier snapshot x1.

    Chaque rang MPI lit dataset[start:stop, 0]. Le snapshot complet
    n'est jamais rassemblé sur un seul processus.
    """
    with h5py.File(
        first_batch_file,
        "r",
        driver="mpio",
        comm=comm,
    ) as h5file:
        if dataset_name not in h5file:
            raise KeyError(
                f"[rang {rank}] Dataset '/{dataset_name}' absent de "
                f"{first_batch_file}."
            )

        dataset = h5file[dataset_name]

        if dataset.ndim != 2:
            raise ValueError(
                f"[rang {rank}] Dataset non bidimensionnel : "
                f"shape={dataset.shape}."
            )

        global_rows, batch_columns = map(int, dataset.shape)

        if global_rows != expected_global_rows:
            raise ValueError(
                f"[rang {rank}] Nombre de lignes incompatible pour x1. "
                f"Attendu : {expected_global_rows}, trouvé : {global_rows}."
            )

        if batch_columns < 1:
            raise ValueError(
                f"[rang {rank}] Le premier batch ne contient aucune colonne."
            )

        x1_local = dataset[start:stop, 0]

    if output_dtype is not None:
        x1_local = np.asarray(x1_local, dtype=output_dtype)
    else:
        x1_local = np.asarray(x1_local)

    return np.ascontiguousarray(x1_local.reshape(-1))


def tsqr_parallel(A_local, mpi_comm):
    """
    TSQR parallèle pour une matrice distribuée par blocs de lignes.

    Cette fonction suit la même structure que QR_version2 :
        A_i = q_i r_i
        [r_0; ...; r_p] = q_global r_final
        Q_i = q_i q_global_i

    Elle retourne uniquement Q_local et R_final, nécessaires pour
    calculer les amplitudes DMD.
    """
    A_local = np.asarray(A_local)

    if A_local.ndim != 2:
        raise ValueError(
            f"A_local doit être une matrice 2D, shape={A_local.shape}."
        )

    if A_local.shape[0] < A_local.shape[1]:
        raise ValueError(
            "La TSQR requiert local_rows >= nombre_de_modes. "
            f"Shape locale : {A_local.shape}."
        )

    q_first, r_local = np.linalg.qr(A_local, mode="reduced")

    r_list = mpi_comm.allgather(r_local)
    r_global = np.concatenate(r_list, axis=0)

    q_global, r_final = np.linalg.qr(r_global, mode="reduced")

    # Calcul robuste du bloc appartenant à chaque rang. On n'utilise pas
    # rank * rlocal_shape_0, car les tailles locales peuvent différer.
    r_row_counts = np.asarray(
        mpi_comm.allgather(int(r_local.shape[0])),
        dtype=np.int64,
    )
    r_offsets = np.zeros(len(r_row_counts), dtype=np.int64)
    if len(r_row_counts) > 1:
        r_offsets[1:] = np.cumsum(r_row_counts[:-1], dtype=np.int64)

    local_rank = mpi_comm.Get_rank()
    block_start = int(r_offsets[local_rank])
    block_stop = block_start + int(r_row_counts[local_rank])

    q_local = q_first @ q_global[block_start:block_stop, :]

    return np.ascontiguousarray(q_local), np.ascontiguousarray(r_final)


def get_parallel_qr(svd, Phi_local):
    """
    Utilise QR_version2 si elle retourne :
        qlocal, rfinal, unew, snew, vhnew

    Sinon, utilise la TSQR interne du présent script. Cette solution rend
    le fichier exécutable même si la classe n'a pas encore été modifiée
    pour retourner rfinal.
    """
    if hasattr(svd, "QR_version2"):
        try:
            result = svd.QR_version2(Phi_local)

            if isinstance(result, tuple) and len(result) == 5:
                Q_local = np.asarray(result[0])
                R_final = np.asarray(result[1])
                number_of_modes = int(Phi_local.shape[1])

                correct_q = (
                    Q_local.ndim == 2
                    and Q_local.shape == Phi_local.shape
                )
                correct_r = (
                    R_final.ndim == 2
                    and R_final.shape
                    == (number_of_modes, number_of_modes)
                )

                if correct_q and correct_r:
                    if rank == 0:
                        print(
                            "QR pour les amplitudes : utilisation de "
                            "svd.QR_version2().",
                            flush=True,
                        )
                    return Q_local, R_final

            if rank == 0:
                print(
                    "AVERTISSEMENT : QR_version2 ne retourne pas encore "
                    "(qlocal, rfinal, unew, snew, vhnew). La TSQR interne "
                    "du script sera utilisée.",
                    flush=True,
                )

        except Exception as exc:
            if rank == 0:
                print(
                    "AVERTISSEMENT : QR_version2 a échoué : "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                print(
                    "Utilisation de la TSQR interne du script.",
                    flush=True,
                )

    return tsqr_parallel(Phi_local, comm)


def compute_dmd_amplitudes_parallel(svd, x1_local):
    """
    Calcule les amplitudes DMD en parallèle avec :

        Phi = Q R
        rhs = Q^H x1
        R b = rhs

    Phi, Q et x1 sont distribués par blocs de lignes.
    """
    Phi_local = safe_getattr(svd, "_modes_DMD")
    if Phi_local is None:
        Phi_local = safe_getattr(svd, "ulocal_DMD")

    if Phi_local is None:
        raise AttributeError(
            "Modes DMD locaux introuvables. Attributs testés : "
            "'_modes_DMD' et 'ulocal_DMD'."
        )

    Phi_local = np.asarray(Phi_local)
    x1_local = np.asarray(x1_local).reshape(-1)

    if Phi_local.ndim != 2:
        raise ValueError(
            f"Phi_local doit être 2D, shape={Phi_local.shape}."
        )

    if Phi_local.shape[0] != x1_local.shape[0]:
        raise ValueError(
            f"[rang {rank}] Dimensions incompatibles : "
            f"Phi_local={Phi_local.shape}, x1_local={x1_local.shape}."
        )

    Q_local, R_final = get_parallel_qr(svd, Phi_local)

    # Contribution locale Q_i^H x_i.
    rhs_local = Q_local.conj().T @ x1_local

    # Somme globale : Q^H x = somme_i Q_i^H x_i.
    rhs_global = np.empty_like(rhs_local)
    comm.Allreduce(rhs_local, rhs_global, op=MPI.SUM)

    b = None
    solve_error = None

    if rank == 0:
        try:
            condition_number = np.linalg.cond(R_final)
            print(
                f"Conditionnement de R : {condition_number:.6e}",
                flush=True,
            )
            b = np.linalg.solve(R_final, rhs_global)
        except np.linalg.LinAlgError:
            print(
                "AVERTISSEMENT : R est singulière ou mal conditionnée. "
                "Utilisation de np.linalg.lstsq().",
                flush=True,
            )
            try:
                b = np.linalg.lstsq(
                    R_final,
                    rhs_global,
                    rcond=None,
                )[0]
            except Exception as exc:
                solve_error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            solve_error = f"{type(exc).__name__}: {exc}"

    solve_error = comm.bcast(solve_error, root=0)
    if solve_error is not None:
        raise RuntimeError(
            f"Échec du calcul des amplitudes DMD : {solve_error}"
        )

    b = comm.bcast(b, root=0)
    b = np.asarray(b)

    # Résidu distribué ||Phi b - x1|| / ||x1||.
    residual_local = Phi_local @ b - x1_local
    residual_sq_local = float(
        np.vdot(residual_local, residual_local).real
    )
    x1_sq_local = float(np.vdot(x1_local, x1_local).real)

    residual_sq = comm.allreduce(residual_sq_local, op=MPI.SUM)
    x1_sq = comm.allreduce(x1_sq_local, op=MPI.SUM)

    if rank == 0:
        residual_norm = np.sqrt(max(residual_sq, 0.0))
        x1_norm = np.sqrt(max(x1_sq, 0.0))
        relative_residual = (
            residual_norm / x1_norm if x1_norm > 0.0 else np.nan
        )

        print("\n==============================================")
        print("Amplitudes DMD calculées par TSQR")
        print("==============================================")
        print(f"R globale               : {R_final.shape}")
        print(f"b                       : {b.shape}")
        print(f"||Phi b - x1||_2        : {residual_norm:.6e}")
        print(f"Résidu relatif          : {relative_residual:.6e}")
        print("==============================================\n", flush=True)

    return b


def safe_getattr(obj, attribute_name, default=None):
    """Retourne un attribut s'il existe, sans lever d'exception."""
    try:
        return getattr(obj, attribute_name)
    except Exception:
        return default


def save_root_results(svd, amplitudes, output_dir: Path, elapsed_time: float) -> None:
    """
    Sauvegarde sur le rang 0 les petites quantités globales disponibles.

    Les modes DMD spatiaux ne sont pas sauvegardés ici en .npy :
    ils sont distribués entre les rangs et sont écrits séparément
    dans Phi_DMD.h5 avec write_U_parallel().
    """
    if rank != 0:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    amplitudes = np.asarray(amplitudes)
    np.save(output_dir / "b.npy", amplitudes)

    singular_values = safe_getattr(svd, "_singular_values")
    eigenvalues = safe_getattr(svd, "lamda")
    temporal_modes = safe_getattr(svd, "temporal_modes")

    print("\n==============================================")
    print("Résultats disponibles sur le rang 0")
    print("==============================================")
    print(f"Temps total du calcul : {elapsed_time:.6f} s")
    print(f"b : shape={amplitudes.shape}, dtype={amplitudes.dtype}")

    if singular_values is not None:
        singular_values = np.asarray(singular_values)
        np.save(output_dir / "Sigma.npy", singular_values)
        print(f"Sigma : shape={singular_values.shape}, dtype={singular_values.dtype}")
    else:
        print("Sigma : attribut '_singular_values' indisponible.")

    if eigenvalues is not None:
        eigenvalues = np.asarray(eigenvalues)
        np.save(output_dir / "lamda.npy", eigenvalues)
        print(f"Lambda : shape={eigenvalues.shape}, dtype={eigenvalues.dtype}")
    else:
        print("Lambda : attribut 'lamda' indisponible.")

    if temporal_modes is not None:
        temporal_modes = np.asarray(temporal_modes)
        temporal_modes_t = temporal_modes.T

        np.save(output_dir / "V.npy", temporal_modes)
        np.save(output_dir / "Vt.npy", temporal_modes_t)

        print(
            f"V : shape={temporal_modes.shape}, "
            f"dtype={temporal_modes.dtype}"
        )
        print(
            f"Vt : shape={temporal_modes_t.shape}, "
            f"dtype={temporal_modes_t.dtype}"
        )
    else:
        print("V/Vt : attribut 'temporal_modes' indisponible.")

    selected_rank = safe_getattr(svd, "_K")

    metadata = {
        "mpi_ranks": int(size),
        "elapsed_seconds": float(elapsed_time),
        "selected_rank": None if selected_rank is None else int(selected_rank),
        "forgetting_factor": float(FORGETTING_FACTOR),
        "adaptive_rank": bool(ADAPTIVE_RANK),
        "minimum_rank": int(MIN_RANK),
        "energy_fraction": float(ENERGY_FRACTION),
        "maximum_rank": None if MAX_RANK is None else int(MAX_RANK),
        "dmd_modes_file": str(DMD_MODES_FILE),
        "dmd_modes_dataset": DMD_MODES_DATASET,
        "amplitudes_file": str(output_dir / "b.npy"),
        "amplitude_method": "parallel_TSQR",
        "data_centered": True,
        "mean_file": str(MEAN_FILE),
        "mean_dataset": MEAN_DATASET_NAME,
    }

    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=4, ensure_ascii=False)

    print(f"\nFichiers sauvegardés dans : {output_dir}")
    print(" - b.npy")
    if singular_values is not None:
        print(" - Sigma.npy")
    if eigenvalues is not None:
        print(" - lamda.npy")
    if temporal_modes is not None:
        print(" - V.npy")
        print(" - Vt.npy")
    print(" - run_metadata.json")
    print(f" - {DMD_MODES_FILE.name} (dataset '/{DMD_MODES_DATASET}')")
    print("==============================================\n", flush=True)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main() -> None:
    """Point d'entrée principal du calcul."""

    # --------------------------------------------------------
    # Vérifications et création du répertoire de sortie
    # --------------------------------------------------------
    if rank == 0:
        if not DATA_DIR.exists():
            raise FileNotFoundError(
                f"Le répertoire de données n'existe pas : {DATA_DIR}"
            )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    comm.Barrier()

    # --------------------------------------------------------
    # Détection des fichiers Batch_*.h5
    # --------------------------------------------------------
    batch_files = discover_batch_files(DATA_DIR, NUM_BATCHES)

    # --------------------------------------------------------
    # Lecture des métadonnées du premier batch
    # --------------------------------------------------------
    first_metadata = inspect_first_batch(
        batch_files[0],
        DATASET_NAME,
    )

    global_rows, first_batch_columns = first_metadata["shape"]

    start, stop, local_rows, counts, offsets = compute_local_row_range(
        global_rows
    )

    # --------------------------------------------------------
    # Vérification et lecture DISTRIBUÉE du champ moyen
    # --------------------------------------------------------
    mean_metadata = inspect_mean_file(
        MEAN_FILE,
        MEAN_DATASET_NAME,
        global_rows,
    )

    local_mean = read_local_mean_slice(
        mean_file=MEAN_FILE,
        dataset_name=MEAN_DATASET_NAME,
        expected_global_rows=global_rows,
        start=start,
        stop=stop,
    )

    if local_mean.size != local_rows:
        abort_all(
            f"Taille locale du champ moyen incorrecte sur le rang {rank} : "
            f"{local_mean.size}, attendue {local_rows}."
        )

    if rank == 0:
        print("==============================================")
        print("Configuration des données")
        print("==============================================")
        print(f"Dataset                      : /{DATASET_NAME}")
        print(f"Nombre global de lignes      : {global_rows}")
        print(f"Colonnes du premier batch    : {first_batch_columns}")
        print(f"Type stocké dans le fichier  : {first_metadata['dtype']}")
        print(f"Nombre de rangs MPI          : {size}")
        print(f"Fichier de moyenne           : {MEAN_FILE}")
        print(f"Dataset de moyenne           : /{MEAN_DATASET_NAME}")
        print(f"Forme de la moyenne          : {mean_metadata['shape']}")
        print(f"Type de la moyenne           : {mean_metadata['dtype']}")
        print(f"Minimum de lignes par rang   : {int(counts.min())}")
        print(f"Maximum de lignes par rang   : {int(counts.max())}")
        print("==============================================\n", flush=True)

    print(
        f"[rang {rank:04d}] tranche globale "
        f"[{start}:{stop}] -> {local_rows} lignes",
        flush=True,
    )

    comm.Barrier()

    # --------------------------------------------------------
    # Création de l'objet SVD
    # --------------------------------------------------------
    svd = SVD_MPI(
        K=K,
        ff=FORGETTING_FACTOR,
        low_rank=LOW_RANK,
        adaptive_rank=ADAPTIVE_RANK,
        min_rank=MIN_RANK,
        energy_fraction=ENERGY_FRACTION,
        max_rank=MAX_RANK,
    )

    # Vérification facultative de la cohérence entre les rangs.
    svd_rank = safe_getattr(svd, "rank", rank)
    if int(svd_rank) != rank:
        abort_all(
            f"Incohérence de rang : MPI rank={rank}, SVD.rank={svd_rank}."
        )

    # --------------------------------------------------------
    # Lecture et traitement des batches
    # --------------------------------------------------------
    comm.Barrier()
    start_time = MPI.Wtime()

    total_snapshots = 0

    for batch_position, batch_file in enumerate(batch_files):
        batch_number = batch_index(batch_file)

        local_data, batch_columns = read_local_hdf5_slice(
            batch_file=batch_file,
            dataset_name=DATASET_NAME,
            expected_global_rows=global_rows,
            start=start,
            stop=stop,
            output_dtype=READ_DTYPE,
        )

        # ----------------------------------------------------
        # CENTRAGE PARALLÈLE DU BATCH
        #
        # Chaque rang possède :
        #   local_data : [ses lignes spatiales, toutes les colonnes du batch]
        #   local_mean : [les mêmes lignes spatiales]
        #
        # On effectue donc localement :
        #   X'_local = X_local - mean_local[:, None]
        # avant tout appel à la SVD.
        # ----------------------------------------------------
        local_data = center_local_batch(local_data, local_mean)

        total_snapshots += int(batch_columns)

        print(
            f"[rang {rank:04d}] "
            f"batch={batch_number}, "
            f"position={batch_position + 1}/{len(batch_files)}, "
            f"shape_locale_centree={local_data.shape}, "
            f"dtype={local_data.dtype}",
            flush=True,
        )

        if batch_position == 0:            svd.initialize(local_data)
        else:
            svd.incorporate_data(local_data)

        # Libération explicite de la matrice locale du batch.
        del local_data

        if BARRIER_AFTER_EACH_BATCH:
            comm.Barrier()

        if rank == 0:
            print(
                f"[rang 0] Batch {batch_number} traité "
                f"({batch_position + 1}/{len(batch_files)}).",
                flush=True,
            )

    comm.Barrier()

    if rank == 0:
        print("\n==============================================")
        print("Fin du traitement incrémental")
        print("==============================================")
        print(f"Nombre de batches traités : {len(batch_files)}")
        print(f"Nombre total de snapshots : {total_snapshots}")
        print("Début du calcul DMD...")
        print("==============================================\n", flush=True)

    # --------------------------------------------------------
    # Calcul DMD
    # --------------------------------------------------------
    svd.compute_dmd()

    comm.Barrier()

    # --------------------------------------------------------
    # Lecture distribuée du premier snapshot x1
    # --------------------------------------------------------
    x1_local = read_local_first_snapshot(
        first_batch_file=batch_files[0],
        dataset_name=DATASET_NAME,
        expected_global_rows=global_rows,
        start=start,
        stop=stop,
        output_dtype=READ_DTYPE,
    )

    # IMPORTANT : les modes DMD ont été calculés sur les fluctuations.
    # Les amplitudes b doivent donc être calculées avec le premier snapshot
    # centré x1' = x1 - mean, et non avec le champ total.
    x1_dtype = np.result_type(x1_local.dtype, local_mean.dtype)
    if not (
        np.issubdtype(x1_dtype, np.floating)
        or np.issubdtype(x1_dtype, np.complexfloating)
    ):
        x1_dtype = np.float64

    x1_local = np.asarray(x1_local, dtype=x1_dtype)
    x1_local -= np.asarray(local_mean, dtype=x1_dtype)
    x1_local = np.ascontiguousarray(x1_local)

    print(
        f"[rang {rank:04d}] x1_local CENTRÉ : "
        f"shape={x1_local.shape}, dtype={x1_local.dtype}",
        flush=True,
    )

    comm.Barrier()

    # --------------------------------------------------------
    # Calcul parallèle des amplitudes DMD b
    # --------------------------------------------------------
    b = compute_dmd_amplitudes_parallel(
        svd=svd,
        x1_local=x1_local,
    )

    del x1_local

    # Pour une Higher-Order DMD, décommenter si la méthode existe :
    # svd.compute_higher_dmd(1)

    comm.Barrier()

    # --------------------------------------------------------
    # Écriture parallèle des modes DMD
    # --------------------------------------------------------
    #
    # La méthode write_U_parallel() fournie dans la classe doit écrire
    # self.ulocal_DMD. Le paramètre path doit être un NOM DE FICHIER,
    # et non uniquement un répertoire.
    #
    svd.write_U_parallel(
        path=str(DMD_MODES_FILE),
        dset_name=DMD_MODES_DATASET,
    )

    comm.Barrier()
    end_time = MPI.Wtime()
    elapsed_time = end_time - start_time

    # --------------------------------------------------------
    # Sauvegarde des résultats globaux disponibles sur le rang 0
    # --------------------------------------------------------
    save_root_results(
        svd=svd,
        amplitudes=b,
        output_dir=RESULTS_DIR,
        elapsed_time=elapsed_time,
    )


# ============================================================
# GESTION COLLECTIVE DES ERREURS
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\n[rang {rank}] Une erreur est survenue : {exc}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        sys.stderr.flush()

        # Abort évite que les autres rangs restent bloqués dans un collectif.
        comm.Abort(1)

