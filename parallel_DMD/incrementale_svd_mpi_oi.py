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

    Parameters
    ----------
    K : int
        User-defined truncation rank.
    ff : float
        Forget factor.
    low_rank : bool
        If True, tries to use randomized low-rank SVD.
    results_dir : str
        Optional output directory.
    adaptive_rank : bool
        If True, adapt the rank automatically using the energy criterion.
        If False, always use the user-defined rank K.
    min_rank : int
        Minimal admissible truncation rank when adaptive_rank=True.
    energy_fraction : float
        Fraction minimale d'énergie à conserver when adaptive_rank=True.
    max_rank : int or None
        Maximal admissible truncation rank when adaptive_rank=True.
    """

    def __init__(self, K, ff, low_rank=False, results_dir="results",
                 adaptive_rank=True, min_rank=None, energy_fraction=None, max_rank=None):
        super().__init__(K, ff, low_rank)

        self.results_dir = results_dir
        self.ulocal = None
        self._V = None
        self.Phi = None
        self.lamda = None
        self.ulocal_DMD = None

        # Rang fixé par l'utilisateur
        self._K_user = K

        # Option adaptation du rang
        self.adaptive_rank = adaptive_rank
        self.min_rank = min_rank
        self.energy_fraction = energy_fraction
        self.max_rank = max_rank

        # eta = énergie totale courante de la matrice accumulée
        # utilisée seulement si adaptive_rank=True
        self.eta = None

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

    def _choose_rank(self, s):
        """
        Return the rank to use:
        - adaptive rank if self.adaptive_rank=True
        - user-defined rank otherwise
        """
        if s is None or len(s) == 0:
            return 0

        if self.adaptive_rank:
            return self.adaptive_truncation(s)

        return min(self._K_user, len(s))

    # ------------------------------------------------------------------
    # Energy update (parallel)
    # ------------------------------------------------------------------
    def compute_global_batch_energy(self, Y):
        """
        Compute the global Frobenius energy of a distributed matrix Y using:
            ||Y||_F^2 = trace(Y^T Y)

        Since Y is distributed by rows across MPI ranks, each rank computes:
            G_local = Y_local^T Y_local

        Then:
            G = sum_ranks(G_local)

        and:
            ||Y||_F^2 = trace(G)
        """
        gram_local = np.matmul(Y.T, Y)
        gram_global = np.zeros_like(gram_local)
        self.comm.Allreduce(gram_local, gram_global, op=MPI.SUM)

        energy = np.trace(gram_global)
        energy = np.real_if_close(energy)

        return float(energy)

    def update_eta(self, A, initialization=False):
        """
        Update the total matrix energy eta each time a new batch arrives.

        If initialization=True:
            eta = ||A||_F^2

        Else:
            eta_new = ff^2 * eta_old + ||A||_F^2

        This is consistent with the update matrix:
            [ ff * U * Sigma , A ]
        """
        batch_energy = self.compute_global_batch_energy(A)

        if initialization or self.eta is None:
            self.eta = batch_energy
        else:
            self.eta = (self._ff ** 2) * self.eta + batch_energy

        if self.rank == 0:
            print("--------------------------------------------------")
            print("Mise à jour parallèle de eta")
            print("batch_energy =", batch_energy)
            print("eta courante =", self.eta)
            print("--------------------------------------------------")

        return self.eta

    def adaptive_truncation(self, s):
        """
        Choose automatically the truncation rank from the singular values s.

        We use:
            retained_energy(q) = (sum_{i=1..q} s_i^2) / eta

        where eta is the current total energy of the matrix, updated at each batch.

        We choose the smallest q such that:
            retained_energy(q) >= self.energy_fraction
        """
        if s is None or len(s) == 0:
            return 0

        r = len(s)

        if self.max_rank is None:
            rmax = r
        else:
            rmax = min(r, self.max_rank)

        if r <= self.min_rank:
            return rmax

        if self.eta is None or self.eta <= 0.0:
            eta_ref = np.sum(np.abs(s) ** 2)
        else:
            eta_ref = self.eta

        if eta_ref <= 0.0:
            return min(self.min_rank, rmax)

        cumulative_energy = 0.0
        q = self.min_rank

        for k in range(rmax):
            cumulative_energy += np.abs(s[k]) ** 2
            current_rank = k + 1

            if current_rank < self.min_rank:
                continue

            retained_energy_ratio = cumulative_energy / eta_ref
            print("l energie retenu est ",retained_energy_ratio)

            if retained_energy_ratio >= self.energy_fraction:
                q = current_rank
                break
        else:
            q = rmax

        return q

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def initialize(self, A):
        """
        Initialize the object using the first real batch A.
        """
        if self.adaptive_rank:
            self.update_eta(A, initialization=True)

        qlocal, Ur, Sr, Vh_r = self.QR_version2(A)

        print("la taille de qlocal", qlocal.shape)
        print("=====================check before truncation========")
        print("la taille de A    =", A.shape)
        print("la taille de Ur   =", Ur.shape)
        print("la taille de Sr   =", Sr.shape)
        print("la taille de Vh_r =", Vh_r.shape)

        # Choix du rang
        q_used = self._choose_rank(Sr)

       # if self.rank == 0:

            #le Morceau suivant du code est uniquement pour l'affiche et le debug.

           # if self.adaptive_rank:
               # available_energy = np.sum(np.abs(Sr) ** 2)
               # captured_ratio = available_energy / self.eta if self.eta is not None and self.eta > 0 else 0.0
               # print(f"[rank {self.rank}] adaptation du rang activée")
               # print(f"[rank {self.rank}] rang choisi à l'initialisation = {q_used}")
              #  print(f"[rank {self.rank}] énergie disponible via Sr = {available_energy}")
             #   print(f"[rank {self.rank}] énergie totale eta = {self.eta}")
            #    print(f"[rank {self.rank}] part d'énergie représentée = {captured_ratio}")
           # else:
          #      print(f"[rank {self.rank}] adaptation du rang désactivée")
         #       print(f"[rank {self.rank}] rang utilisateur utilisé = {q_used}")

        self._K = q_used

        Ur = Ur[:, :self._K]
        Sr = Sr[:self._K]
        Vh_r = Vh_r[:self._K, :]

        print("=====================après la troncature============")
        print("la taille de Ur   =", Ur.shape)
        print("la taille de Sr   =", Sr.shape)
        print("la taille de Vh_r =", Vh_r.shape)

        self.ulocal = np.matmul(qlocal, Ur)
        print("la taille de ulocal =", self.ulocal.shape)

        self._singular_values = Sr

        if self.rank == 0:
            self._V = Vh_r.T
        else:
            self._V = None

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

        # Mise à jour de l'énergie seulement si adaptation activée
        if self.adaptive_rank:
            self.update_eta(A, initialization=False)

        # --------------------------------------------------------------
        # STANDARD STREAMING UPDATE
        # --------------------------------------------------------------
        ll = self._ff * np.matmul(self.ulocal, np.diag(self._singular_values))
        ll = np.concatenate((ll, A), axis=1)

        qlocal, Ur, Sr, Vh_r = self.QR_version2(ll)

        # Choix du rang
        q_used = self._choose_rank(Sr)

        #if self.rank == 0:
         #   if self.adaptive_rank:
          #      available_energy = np.sum(np.abs(Sr) ** 2)
           #     captured_ratio = available_energy / self.eta if self.eta is not None and self.eta > 0 else 0.0
            #    print(f"[rank {self.rank}] adaptation du rang activée")
            #    print(f"[rank {self.rank}] rang adaptatif choisi = {q_used}")
            #    print(f"[rank {self.rank}] énergie disponible via Sr = {available_energy}")
            #    print(f"[rank {self.rank}] énergie totale eta = {self.eta}")
            #    print(f"[rank {self.rank}] part d'énergie représentée = {captured_ratio}")
            #else:
            #    print(f"[rank {self.rank}] adaptation du rang désactivée")
           #     print(f"[rank {self.rank}] rang utilisateur utilisé = {q_used}")

        self._K = q_used

        Ur = Ur[:, :self._K]
        Sr = Sr[:self._K]
        Vh_r = Vh_r[:self._K, :]

        # Expand temporal matrix as blockdiag(V_old, I_chunk)
        if self.rank == 0:
            psi_hat = self._dstack_eye(self._V, chunk_size)
            Vr = Vh_r.T[:, :self._K]
            self._V = psi_hat @ Vr

        # Update spatial modes and singular values
        self.ulocal = np.matmul(qlocal, Ur)
        self._singular_values = Sr

        return self

    # ------------------------------------------------------------------
    # DMD
    # ------------------------------------------------------------------
    def compute_dmd(self):
        """
        Cette méthode permet de calculer la DMD
        en utilisant un seul passe sur les données.
        """
        Lambda = None
        U1 = None
        W = None
        self.ulocal_DMD = None

        Sigma = self._singular_values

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

            # Valeurs propres et vecteurs propres
            Lambda, W = np.linalg.eig(A_tilde)

        # Diffusion à tous les processus
        Lambda = self.comm.bcast(Lambda, root=0)
        U1 = self.comm.bcast(U1, root=0)
        W = self.comm.bcast(W, root=0)

        # Construction locale des modes DMD projetés
        Phi = self.ulocal @ U1 @ W

        self.ulocal_DMD = Phi
        self.lamda = Lambda

        return self

    def compute_higher_dmd(self, d):
        """
        Cette méthode permet le calcul de Higher order dynamic
        modes decomposition, il faut choisir une valeur de d.
        """
        Lambda = None
        U1 = None
        H = None

        Sigma = self._singular_values
        if self.rank == 0:
            tol = 1e-12
            Vt = self._V.T
            T = np.diag(Sigma) @ Vt
            print("la taille de T", T.shape)
            r, n = T.shape

            if d > n:
                raise ValueError(f"d={d} ne doit pas dépasser {n}")

            n_cols = n - d + 1
            T_tilde = np.vstack([T[:, i:i+n_cols] for i in range(d)])

            U1, Sigma1, Vt1 = np.linalg.svd(T_tilde, full_matrices=False)
            B = np.diag(Sigma1) @ Vt1

            BL = B[:, :-1]
            BR = B[:, 1:]

            U2, Sigma2, Vt2 = np.linalg.svd(BL, full_matrices=False)
            V2 = Vt2.T
            Sigma2_inv = np.diag([1.0 / x if x > tol else 0.0 for x in Sigma2])


          # A_tilde = BR @ V2 @ Sigma2_inv @ U2.conj().T
            A_tilde= BR @ V2 @ Sigma2_inv@U2.conj().T
            print("la taille de A_tilde", A_tilde.shape)

            Lambda, Phi_r = np.linalg.eig(A_tilde)
            H = U1 @ Phi_r

        Lambda = self.comm.bcast(Lambda, root=0)
        H = self.comm.bcast(H, root=0)

        print("la taille de H", H.shape)
        print("la taille de u_local", self.ulocal.shape)
    #    r=len(self._singular_values)
   #     H0=H[:r,:]
        r=self.ulocal.shape[1]

        H0 = H[:r, :]
        Phi = self.ulocal @ H0
        self.ulocal_DMD=Phi
        self.lamda=Lambda

        return self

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
            Left singular vectors of rfinal.
        snew : ndarray
            Singular values.
        vhnew : ndarray
            Right singular vectors transposed.

        Remarque:
        Cette méthode de décomposition QR en parallèl appelée Direct TSQR, contient deux type de communication
        gather et Scater qui se font au niveau de l'éatpe 2, on peut utiliser uniquement le gather(à voir et à tester)
        """
        q, r = np.linalg.qr(A)
        rlocal_shape_0 = r.shape[0]

        r_global = self.comm.gather(r, root=0)

        unew = None
        snew = None
        vhnew = None

        if self.rank == 0:
            temp = r_global[0]
            for i in range(self.nprocs - 1):
                temp = np.concatenate((temp, r_global[i + 1]), axis=0)
            r_global = temp

            qglobal, rfinal = np.linalg.qr(r_global)

            qglobal = -qglobal
            rfinal = -rfinal

            qlocal = np.matmul(q, qglobal[:rlocal_shape_0])

            for rank in range(1, self.nprocs):
                self.comm.send(
                    qglobal[rank * rlocal_shape_0:(rank + 1) * rlocal_shape_0],
                    dest=rank,
                    tag=rank + 10
                )

            unew, snew, vhnew = np.linalg.svd(rfinal, full_matrices=False)

        else:
            qglobal = self.comm.recv(source=0, tag=self.rank + 10)
            qlocal = np.matmul(q, qglobal)

        unew = self.comm.bcast(unew, root=0)
        snew = self.comm.bcast(snew, root=0)
        vhnew = self.comm.bcast(vhnew, root=0)

        return qlocal, unew, snew, vhnew






    def QR_version(self, A):
        """
        Dans cette décomposition on veut que la matrice r_global
        soit complète sur chaque processus.
        """
        q, r = np.linalg.qr(A)
        rlocal_shape_0 = r.shape[0]

        # Tous les processus récupèrent tous les blocs R
        r_list = self.comm.allgather(r)

        # Construction de la matrice globale sur chaque processus
        r_global = np.concatenate(r_list, axis=0)

        # Chaque processus peut maintenant faire la même suite de calculs
        qglobal, rfinal = np.linalg.qr(r_global)
        unew, snew, vhnew = np.linalg.svd(rfinal, full_matrices=False)


        qlocal = np.matmul(q, qglobal[:rlocal_shape_0])

        print(f"la taille de qglobal {qglobal.shape}, la taille de q est {q.shape}")

        return qlocal, unew, snew, vhnew


    def QR_version2(self, A):
        q, r = np.linalg.qr(A)
        rlocal_shape_0 = r.shape[0]

        r_list = self.comm.allgather(r)
        r_global = np.concatenate(r_list, axis=0)

        qglobal, rfinal = np.linalg.qr(r_global)
        unew, snew, vhnew = np.linalg.svd(rfinal, full_matrices=False)

        # ✅ CORRECTION : chaque processus prend SON propre bloc
        rank = self.comm.Get_rank()
        start = rank * rlocal_shape_0
        end   = start + rlocal_shape_0
        qlocal = np.matmul(q, qglobal[start:end])

        print(f"la taille de qglobal {qglobal.shape}, "
              f"la taille de q est {q.shape}, "
              f"rank={rank}, bloc=[{start}:{end}]")

        return qlocal, unew, snew, vhnew




    def direct_dmd_parallel(self,A):
        """
        Cette méthode permet le calcul de la DMD directment sans streaming,
        la méthode utilise uniquement un seul passe sur les données, et calcul les modes DMD projeté
        """

        #calucl la décomposition qr localement.
        q,r=np.linalg.qr(A)
        rlocal_shape_0 = r.shape[0]

        r_list = self.comm.allgather(r)
        r_global = np.concatenate(r_list, axis=0)

        qglobal, rfinal = np.linalg.qr(r_global)

        unew, snew, vhnew = np.linalg.svd(rfinal, full_matrices=False)


        rank = self.comm.Get_rank()
        start = rank * rlocal_shape_0
        end   = start + rlocal_shape_0
        qlocal = np.matmul(q, qglobal[start:end])

        RL=rfinal [:, :-1]
        RR=rfinal[:, 1:]
        U_hat,Sigma,Vt=np.linalg.svd(RL)

        A_tild=U_hat@RR@V@Sigma

        lamda,Phi_r=np.linalg.eig(A_tild)

        Phi=qlocal@U_hat@Phi_r


        return Phi, lamda









    # ------------------------------------------------------------------
    # Optional low-rank randomized SVD
    # ------------------------------------------------------------------
    def low_rank_svd(self, A, K):
        """
        Randomized SVD.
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
        Gather local DMD modes.
        """
        modes_global = self.comm.gather(self.ulocal_DMD, root=0)
        if self.rank == 0:
            self._modes_DMD = modes_global[0]
            for i in range(1, self.nprocs):
                self._modes_DMD = np.concatenate((self._modes_DMD, modes_global[i]), axis=0)







    def write_U_parallel(self, path="Phi.h5", dset_name="Phi"):
        """
        Écriture parallèle des modes DMD (Phi) en HDF5.

        Chaque processus MPI écrit directement sa partie locale
        sans effectuer de gather.

        Parameters
        ----------
        path : str
            Nom complet du fichier HDF5.

        dset_name : str
            Nom du dataset HDF5.
        """

        import os
        import h5py
        import numpy as np

        if self.rank == 0:
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)

        self.comm.Barrier()

        ul = self.ulocal_DMD

        if ul is None:
            K = int(getattr(self, "_K", 0))
            ul = np.empty((0, K), dtype=np.float32)
        else:
            ul = np.asarray(ul)
            if ul.ndim == 1:
                ul = ul.reshape(-1, 1)

        ul = np.ascontiguousarray(ul)

        mloc, K = ul.shape

        counts = self.comm.allgather(mloc)

        offsets = np.zeros(len(counts), dtype=np.int64)
        if len(counts) > 1:
            offsets[1:] = np.cumsum(counts[:-1])

        M = int(np.sum(counts))

        with h5py.File(path, "w", driver="mpio", comm=self.comm) as f:

            dset = f.create_dataset(
                dset_name,
                shape=(M, K),
                dtype=ul.dtype
            )

            if mloc > 0:
                start = offsets[self.rank]
                stop = start + mloc
                dset[start:stop, :] = ul

        self.comm.Barrier()

        if self.rank == 0:
            print("--------------------------------------------")
            print("Modes DMD écrits dans :", path)
            print("Dataset               :", dset_name)
            print("Shape globale         :", (M, K))
            print("--------------------------------------------")

        return path, dset_name

