import os
import numpy as np
import scipy.linalg as la


def rT(A):
    return A.T


def cT(A):
    return A.conj().T


def rdmd(A, k=None, p=10, q=2, sdist="uniform", order=True, trace=False, force_float32=True):
    """
    Randomized DMD returning only the discrete eigenvalues lambda_j.

    Parameters
    ----------
    A : ndarray
        Snapshot matrix.
    k : int
        Target rank.
    p : int
        Oversampling parameter.
    q : int
        Number of power iterations.
    sdist : str
        'uniform' or 'normal'.
    order : bool
        If True, sort eigenvalues by magnitude.
    trace : bool
        If True, print debug info.
    force_float32 : bool
        If True, convert real arrays to float32 and complex arrays to complex64.
    """
    A = np.asarray(A)

    if A.ndim != 2:
        raise ValueError("A must be a 2D array.")

    if force_float32:
        if np.iscomplexobj(A):
            A = A.astype(np.complex64, copy=False)
        else:
            A = A.astype(np.float32, copy=False)

    m, n = A.shape

    if k is None:
        raise ValueError("Target rank k must be specified.")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a strictly positive integer.")
    if p < 0:
        raise ValueError("p must be non-negative.")
    if q < 0:
        raise ValueError("q must be non-negative.")
    if n < 2:
        raise ValueError("A must contain at least 2 snapshots.")

    if np.issubdtype(A.dtype, np.floating):
        isreal = True
        real_type = np.float32
        dat_type = np.float32
        fT = rT
    elif np.issubdtype(A.dtype, np.complexfloating):
        isreal = False
        real_type = np.float32
        dat_type = np.complex64
        fT = cT
    else:
        raise ValueError(f"Unsupported dtype: {A.dtype}")

    # recast explicitly to target type
    A = A.astype(dat_type, copy=False)

    k = min(k, m, n - 1)

    if trace:
        print(f"[rdmd] A.shape = {A.shape}")
        print(f"[rdmd] A.dtype = {A.dtype}")
        print(f"[rdmd] rank k = {k}, oversampling p = {p}, power iterations q = {q}")

    rng_shape = (n, k + p)

    if sdist == "uniform":
        Omega = np.random.uniform(-1.0, 1.0, size=rng_shape).astype(dat_type)
        if not isreal:
            Omega = Omega + 1j * np.random.uniform(-1.0, 1.0, size=rng_shape).astype(real_type)

    elif sdist == "normal":
        Omega = np.random.standard_normal(size=rng_shape).astype(dat_type)
        if not isreal:
            Omega = Omega + 1j * np.random.standard_normal(size=rng_shape).astype(real_type)

    else:
        raise ValueError("sdist must be either 'uniform' or 'normal'.")

    Omega = Omega.astype(dat_type, copy=False)

    # ------------------------------------------------------------
    # Randomized range finder
    # ------------------------------------------------------------
    Y = (A @ Omega).astype(dat_type, copy=False)
    del Omega

    if q > 0:
        for _ in range(q):
            Y, _ = la.qr(Y, mode="economic", check_finite=False, overwrite_a=True)
            Y = Y.astype(dat_type, copy=False)

            Z, _ = la.qr(fT(A) @ Y, mode="economic", check_finite=False, overwrite_a=True)
            Z = Z.astype(dat_type, copy=False)

            Y = (A @ Z).astype(dat_type, copy=False)

    Q, _ = la.qr(Y, mode="economic", check_finite=False, overwrite_a=True)
    Q = Q.astype(dat_type, copy=False)
    del Y

    # ------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------
    B = (fT(Q) @ A).astype(dat_type, copy=False)

    X = B[:, :-1]
    Y = B[:, 1:]

    # ------------------------------------------------------------
    # SVD
    # ------------------------------------------------------------
    U, s, Vh = la.svd(
        X,
        compute_uv=True,
        full_matrices=False,
        overwrite_a=False,
        check_finite=True,
    )

    U = U[:, :k].astype(dat_type, copy=False)
    s = s[:k].astype(real_type, copy=False)
    Vh = Vh[:k, :].astype(dat_type, copy=False)

    eps = np.finfo(real_type).eps
    tol = eps * max(X.shape) * (s[0] if s.size > 0 else real_type(1.0))
    keep = s > tol

    if not np.any(keep):
        raise ValueError("All retained singular values are numerically zero.")

    U = U[:, keep]
    s = s[keep]
    Vh = Vh[keep, :]

    # ------------------------------------------------------------
    # Reduced operator
    # ------------------------------------------------------------
    Vscaled = (fT(Vh) / s).astype(dat_type, copy=False)
    G = (Y @ Vscaled).astype(dat_type, copy=False)
    M = (fT(U) @ G).astype(dat_type, copy=False)

    # ------------------------------------------------------------
    # Discrete eigenvalues
    # ------------------------------------------------------------
    lam, _ = la.eig(M, right=True)

    # en simple précision complexe
    lam = lam.astype(np.complex64, copy=False)

    if order:
        sort_idx = np.argsort(np.abs(lam))
        lam = lam[sort_idx]

    return lam


# ============================================================
# Main
# ============================================================
A = np.load("data/data_parallel/B.npy").astype(np.float32)

lam = rdmd(
    A,
    k=10,
    p=10,
    q=2,
    sdist="uniform",
    order=True,
    trace=True,
    force_float32=True,
)

out_dir = "/home/yaajanif/Projet_test/randomized_DMD"
os.makedirs(out_dir, exist_ok=True)

np.save(os.path.join(out_dir, "lambda_discrete_float32.npy"), lam)

print("Discrete eigenvalues saved in:")
print(os.path.join(out_dir, "lambda_discrete_float32.npy"))
print("lam shape =", lam.shape)
print("lam dtype =", lam.dtype)
