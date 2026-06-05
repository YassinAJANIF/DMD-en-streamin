import os
import sys
import numpy as np

# Add the working directory to the Python path for module imports
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import the base class
from serial_base import SVD_Base

# Define the current working directory
CWD = os.getcwd()

# Fix the random seed for reproducibility
np.random.seed(10)


class Serial_Incremental_SVD_Paper(SVD_Base):
    """
    Serial_Incremental_SVD_Paper class for performing incremental / streaming SVD
    with initialization consistent with the paper notation:

        Phi_q^{(-1)}   in R^{N x q}
        Sigma_q^{(-1)} in R^{q}
        Psi_q^{(-1)}   in R^{0 x q}

    In matrix form:
        A ≈ U diag(S) V^T

    Parameters
    ----------
    K : int
        Number of retained modes (q in the paper).
    ff : float
        Forget factor.
    low_rank : bool
        Kept for compatibility with the base class.
    """

    def __init__(self, K, ff=1.0, low_rank=False):
        super().__init__(K, ff, low_rank)

        self._V = None
        self._n_rows = None
        self._n_snapshots = 0

    def initialize(self, n_rows):
        """
        Initialize the incremental SVD exactly in the style of the paper:

            U in R^{n_rows x K}
            S in R^{K}
            V in R^{0 x K}

        Parameters
        ----------
        n_rows : int
            Number of rows of each batch.
        """
        self._n_rows = n_rows
        self._modes = np.zeros((n_rows, self._K))
        self._singular_values = np.zeros(self._K)
        self._V = np.zeros((0, self._K))
        self._n_snapshots = 0
        return self

    @staticmethod
    def _dstack(A):
        """
        Block diagonal concatenation:
            [[A0, 0 ],
             [0 , A1]]
        """
        A0, A1 = A
        Z0 = np.zeros((A0.shape[0], A1.shape[1]), dtype=A0.dtype)
        Z1 = np.zeros((A1.shape[0], A0.shape[1]), dtype=A0.dtype)
        return np.vstack((np.hstack((A0, Z0)), np.hstack((Z1, A1))))

    @classmethod
    def _dstack_eye(cls, A, k):
        """
        Build block diagonal matrix:
            [[A, 0],
             [0, I_k]]
        """
        Id = np.eye(k, dtype=A.dtype if A.size > 0 else float)
        return cls._dstack((A, Id))

    @staticmethod
    def _qr_update_full(Q, svals, B):
        """
        Build [Q diag(svals), B] then compute QR.

        This corresponds to the paper formula:
            Q^(k) R^(k) = [Phi_q^(k-1) Sigma_q^(k-1), S_k]
        """
        A = np.hstack((Q * svals[np.newaxis, :], B))
        return np.linalg.qr(A, mode="reduced")

    def incorporate_data(self, A):
        """
        Incorporate a new batch A.

        Parameters
        ----------
        A : ndarray of shape (n_rows, batch_size)
            New batch of snapshots.
        """
        if A.ndim == 1:
            A = A[:, None]

        if self._modes is None:
            self.initialize(A.shape[0])

        if A.shape[0] != self._n_rows:
            raise ValueError(
                f"Incompatible batch shape: got {A.shape[0]} rows, "
                f"expected {self._n_rows}."
            )

        chunk_size = A.shape[1]

        # ----------------------------------------------------
        # Step 1: QR of [U diag(S), A]
        # ----------------------------------------------------
        q_dash, r_dash = self._qr_update_full(
            self._modes,
            self._singular_values,
            A
        )

        # ----------------------------------------------------
        # Step 2: expand temporal matrix as in the paper
        #
        #   Psi_hat = [[Psi_old, 0],
        #              [0,      I_m]]
        # ----------------------------------------------------
        psi_hat = self._dstack_eye(self._V, chunk_size)

        # ----------------------------------------------------
        # Step 3: SVD of the small matrix R
        # ----------------------------------------------------
        g_phi, g_sigma, g_psi_t = np.linalg.svd(r_dash, full_matrices=False)

        # ----------------------------------------------------
        # Step 4: Keep only the first K columns
        # ----------------------------------------------------
        g_phi = g_phi[:, :self._K]
        g_sigma = g_sigma[:self._K]
        g_psi = g_psi_t.T[:, :self._K]

        # ----------------------------------------------------
        # Step 5: Update U, S, V according to the paper
        #
        #   Phi_q^(k) = [Q^(k) G_Phi^(k)]_{1:q}
        #   Psi_q^(k) = [Psi_hat^(k-1) G_Psi^(k)]_{1:q}
        # ----------------------------------------------------
        self._modes = q_dash @ g_phi
        self._singular_values = g_sigma
        self._V = psi_hat @ g_psi

        self._n_snapshots += chunk_size
        return self

    def reconstruct(self):
        """
        Reconstruct the accumulated snapshot matrix:
            A_rec = U diag(S) V^T
        """
        if self._modes is None or self._singular_values is None or self._V is None:
            return None

        return self._modes @ np.diag(self._singular_values) @ self._V.T

    @property
    def temporal_modes(self):
        """
        Return the temporal matrix V.
        """
        return self._V
