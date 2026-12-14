import os
import numpy as np
from mpi4py import MPI

from parallel_svd.base_parallel import SVD_Base


CWD = os.getcwd()


class SVD_MPI(SVD_Base):
    """
    Parallel incremental / streaming SVD using MPI.

    The accumulated matrix is approximated as:
        A ≈ U diag(S) V^T

    CASE B:
    -------
    initialize() does NOT consume the first real batch.
    The first real batch must be passed to incorporate_data(A).

    Parameters
    ----------
    K : int
        Number of retained modes.
    ff : float
        Forget factor.
    low_rank : bool
        If True, tries to use randomized low-rank SVD.
        Warning: for the temporal update, the right singular vectors are needed,
        so the standard SVD path is the safe/default choice.
    results_dir : str
        Optional output directory.
    """

    def __init__(self, K, ff, low_rank=False, results_dir="results"):
        super().__init__(K, ff, low_rank)

        self.results_dir = results_dir
        self.ulocal = None
        self._V = None
        Phi=None
        self.lamda=None
        self.ulocal_DMD=None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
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
        Build blockdiag(A, I_k).
        """
        dtype = A.dtype if (A is not None and A.size > 0) else float
        Id = np.eye(k, dtype=dtype)
        return cls._dstack((A, Id))

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def initialize(self):
        """
        Initialize the object WITHOUT consuming any real batch.

        After this call:
            - no spatial modes have been built yet
            - no singular values are available yet
            - Psi is empty

        The first real batch must be passed to:
            incorporate_data(A0)
        """
        self.ulocal = None
        self._singular_values = np.array([], dtype=float)
        self._V = np.zeros((0, 0), dtype=float)
        return self

    # ------------------------------------------------------------------
    # Streaming update
    # ------------------------------------------------------------------
    def incorporate_data(self, A):
        """
        Incorporate a new batch A in a streaming way.

        Parameters
        ----------
        A : ndarray
            Local block of the new batch on the current rank.
        """
        self._iteration += 1
        chunk_size = A.shape[1]

        print("la taille de A =================================", A.dtype)

        # --------------------------------------------------------------
        # FIRST REAL CHUNK
        # --------------------------------------------------------------
        # Since initialize() does not consume data, the first call to
        # incorporate_data(A) initializes U, S and Psi directly from A.
        if self.ulocal is None or self._singular_values is None or len(self._singular_values) == 0:
    #        print("Premier batch réel détecté : initialisation à partir de A")

            qlocal, Ur, Sr, Vh_r = self.parallel_qr(A)

            # parallel_qr already truncates to self._K
            print("la taille de qlocal",qlocal.shape)
            print("la taille de Ur",Ur.shape)
            self.ulocal = np.matmul(qlocal, Ur)
            self._singular_values = Sr
            self._V = Vh_r.T

   #         print("Init premier batch :")
#            print("  ulocal shape =", self.ulocal.shape)
 #           print("  singular values shape =", self._singular_values.shape)
  #          print("  Psi (_V) shape =", self._V.shape)

            return self

        # --------------------------------------------------------------
        # STANDARD STREAMING UPDATE
        # --------------------------------------------------------------
        # Build [ff * U * Sigma, A]
        ll = self._ff * np.matmul(self.ulocal, np.diag(self._singular_values))
        ll = np.concatenate((ll, A), axis=1)

      #  print("la taille de la matrice concaténée =", ll.shape)

        # Parallel QR + SVD of reduced R
        qlocal, Ur, Sr, Vh_r = self.parallel_qr(ll)

        # Expand temporal matrix as blockdiag(V_old, I_chunk)
        psi_hat = self._dstack_eye(self._V, chunk_size)
       # print("la taille de psi_hat =", psi_hat.shape)
       # print("la taille de Vh_r =", Vh_r.shape)

        # Right singular vectors of R
      #  Vr = Vh_r.T[:, :self._K]

        if self.rank==0:
            Vr = Vh_r.T[:, :self._K]
            self._V = psi_hat @ Vr

            print("la taille de Vr =", Vr.shape)

        # Psi^{(k)} = blockdiag(Psi^{(k-1)}, I_m) * G_Psi^{(k)}[:, :K]
        #self._V = psi_hat @ Vr

        # Update spatial modes and singular values
        self.ulocal = np.matmul(qlocal, Ur)
        self._singular_values = Sr

        #print("Après update :")
       # print("  ulocal shape =", self.ulocal.shape)
      #  print("  singular values shape =", self._singular_values.shape)
      #  print("  Psi (_V) shape =", self._V.shape)

        return self






    def compute_dmd(self):
        """
        Cette méthode permet de calculer la DMD
        en utilisant un seul passe sur les données.
        """

        Lambda = None
        U1 = None
        W = None
        self.ulocal_DMD=None

        # Ces quantités doivent déjà exister après ta SVD incrémentale
        Sigma = self._singular_values
     #   Vt = self._V.T

        if self.rank == 0:
            Vt = self._V.T
        # Construction de la matrice réduite temporelle
            T = np.diag(Sigma) @ Vt
            TL = T[:, :-1]
            TR = T[:, 1:]

       
       
       # SVD de TL
            U1, s1, Vt1 = np.linalg.svd(TL, full_matrices=False)
            V1 = Vt1.T

            # Inverse de la matrice diagonale des valeurs singulières
            tol = 1e-12
            s1_inv = np.array([1.0 / x if x > tol else 0.0 for x in s1])
            Sigma1_inv = np.diag(s1_inv)

            # Opérateur réduit
            A_tilde = U1.conj().T @ TR @ V1 @ Sigma1_inv

            print("la taille de A_tild",A_tilde.shape)

            # Valeurs propres et vecteurs propres
            Lambda, W = np.linalg.eig(A_tilde)

    # Diffusion à tous les processus
        Lambda = self.comm.bcast(Lambda, root=0)
        U1     = self.comm.bcast(U1, root=0)
        W      = self.comm.bcast(W, root=0)

    # ---------------------------------------------------------
    # Construction locale des modes DMD projetés
    # ---------------------------------------------------------
    # Remplace self._U par le vrai nom de ta base spatiale locale


        Phi = self.ulocal @ U1 @ W

        print("la taille de u_local est ",self.ulocal.shape)
        self.ulocal_DMD=Phi
        self.lamda=Lambda

        return self






    def compute_higher_dmd(self,d):
        """
        Cette méthode permet le calcul de Higher order dynamic 
        modes decomosition, il faut choir une valeur de d.
        """
        Lambda=None
        U1=None
        H=None
        

        Sigma = self._singular_values
        if self.rank == 0:
            tol=1e-12
            Vt=self._V.T
            T=np.diag(Sigma)@Vt
            print("la taille de T",T.shape)
            r,n=T.shape

            if d>n:
                raise ValueError(f"d={d} ne doit pas dépasser {n}")

            n_cols=n-d+1
            T_tilde=np.vstack([T[:, i:i+n_cols] for i in range(d)])
            U1,Sigma1,Vt1=np.linalg.svd(T_tilde,full_matrices=False)
            B=np.diag(Sigma1)@Vt1
            BL=B[:, :-1]
            BR=B[:, 1:]
            U2,Sigma2,Vt2=np.linalg.svd(BL,full_matrices=False)
            V2=Vt2.T
            Sigma2_inv=np.diag([1.0 / x if x > tol else 0.0 for x in Sigma2])
         #   Sigma2_inv=np.diag(Sigma2_inv)
            A_tilde=BR@V2@Sigma2_inv@U2.conj().T
            print("la taille de A_tild",A_tilde.shape)
            Lambda,Phi_r=np.linalg.eig(A_tilde)
            H=U1@Phi_r


        Lambda=self.comm.bcast(Lambda,root=0)
      #  U1=self.comm.bcast(U1,root=0)
        H=self.comm.bcast(H,root=0)  
        print("la taille de H",H.shape)
        print("la taille de u_local",self.ulocal.shape)
      #  Phi=self.ulocal@H
        Phi=self.ulocal@ H[:self._K, :]


        return Phi, Lambda







    # ------------------------------------------------------------------
    # Parallel QR + global SVD of final R
    # ------------------------------------------------------------------
    def parallel_qr(self, A):
        """
        Perform local QR on each rank, gather local R factors on rank 0,
        do a second QR on the stacked R, then compute the SVD of the final R.

        Returns
        -------
        qlocal : ndarray
            Updated local Q factor.
        unew : ndarray
            Truncated left singular vectors of rfinal.
        snew : ndarray
            Truncated singular values.
        vhnew : ndarray
            Truncated right singular vectors transposed.

        """
        # Local QR
        q, r = np.linalg.qr(A)
        local_r_rows = r.shape[0]

        # Gather local R factors and their row counts
        r_global = self.comm.gather(r, root=0)
    
        rlocal_shape_0=r.shape[0] 
        unew = None
        snew = None
        vhnew = None
        qglobal_local = None

        if self.rank == 0:
            # Stack all local R vertically
            temp = r_global[0]
            for i in range( self.nprocs-1):
                temp = np.concatenate((temp, r_global[i+1]), axis=0)
            r_global=temp

            # Second-level QR
            qglobal, rfinal = np.linalg.qr(r_global)

            # Optional sign consistency trick
            qglobal = -qglobal
            rfinal = -rfinal
            qlocal=np.matmul(q,qglobal[:rlocal_shape_0])

            # Final SVD of rfinal
            

 
            for rank in range(1, self.nprocs):
                self.comm.send(qglobal[rank*rlocal_shape_0: (rank+1)*rlocal_shape_0], dest=rank, tag=rank+10)





        
            unew, snew, vhnew = np.linalg.svd(rfinal, full_matrices=False)

                # Truncation
            unew = unew[:, :self._K]
            snew = snew[:self._K]
            vhnew = vhnew[:self._K, :]

            

        else:
            qglobal = self.comm.recv(source=0, tag=self.rank + 10)

        # Each rank builds its updated local Q
            qlocal = np.matmul(q, qglobal)
            unew=None
            snew=None
            vhnew=None

        # Broadcast final SVD factors
        unew = self.comm.bcast(unew, root=0)
        snew = self.comm.bcast(snew, root=0)
        vhnew = self.comm.bcast(vhnew, root=0)

        return qlocal, unew, snew, vhnew

    # ------------------------------------------------------------------
    # Optional low-rank randomized SVD
    # ------------------------------------------------------------------
    def low_rank_svd(self, A, K):
        """
        Randomized SVD.

        Parameters
        ----------
        A : ndarray
            Input matrix.
        K : int
            Truncation rank.

        Returns
        -------
        unew : ndarray
        snew : ndarray
        """
        M = A.shape[0]
        N = A.shape[1]

        omega = np.random.normal(size=(N, 2 * K))
        omega_pm = np.matmul(A, np.transpose(A))
        Y = np.matmul(omega_pm, np.matmul(A, omega))

        Qred, _ = np.linalg.qr(Y)
        B = np.matmul(np.transpose(Qred), A)
        ustar, snew, _ = np.linalg.svd(B, full_matrices=False)

        unew = np.matmul(Qred, ustar)
        unew = unew[:, :K]
        snew = snew[:K]

        return unew, snew

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @property
    def temporal_modes(self):
        """
        Return the temporal coefficient matrix V (= Psi).
        """
        return self._V

    def reconstruct_local(self):
        """
        Local reconstruction of the accumulated matrix block:
            A_local ≈ U_local diag(S) V^T
        """
        if self.ulocal is None or self._singular_values is None or self._V is None:
            return None

        if len(self._singular_values) == 0:
            return None

        return self.ulocal @ np.diag(self._singular_values) @ self._V.T

    def _gather_modes(self):
        """
        Gather local spatial modes on rank 0.
        """
        modes_global = self.comm.gather(self.ulocal, root=0)
        if self.rank == 0:
            self._modes = modes_global[0]
            for i in range(1, self.nprocs):
                self._modes = np.concatenate((self._modes, modes_global[i]), axis=0)




    def _gather_modes_DMD(self):
        """
        Gather local DMD modes
        """

        modes_global=self.comm.gather(self.ulocal_DMD,root=0)
        if self.rank==0:
            self._modes_DMD=modes_global[0]
            for i in range(1, self.nprocs):
                self._modes_DMD = np.concatenate((self._modes_DMD,modes_global[i]), axis=0)

    

