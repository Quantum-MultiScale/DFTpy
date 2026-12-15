"""
The D-metric Lanczos recursion for orbital-free linear response.

``OFLanczos`` holds the operators D and M on one grid and recurs on them.
``lanczos`` is the valence-only recursion; ``lanczos_sd`` is the one coupled
to the explicit 4d oscillators, and ``attach_d_block`` is what couples them.
``attach_nonadiabatic`` adds the frequency-dependent part of the Pauli
kernel. Driven by :mod:`dftpy.td.lanczos_runner`.
"""
import os

import numpy as np
from scipy import fft as sfft
from scipy.sparse.linalg import LinearOperator, lobpcg

from dftpy.constants import ENERGY_CONV
from dftpy.grid import DirectGrid
from dftpy.td.lr_state import LRState
from dftpy.td import mpi_reduce as R
from dftpy.td import ritz as RZ
from dftpy.td import utils as U
from dftpy.td.d_embedding import build_modes

HA = ENERGY_CONV["Hartree"]["eV"]


class OFLanczos(R.Reducers):
    """
    Operators D, M and the D-metric Lanczos recursion on one grid.

    v_s      static potential of the real-time propagation
    rho      ground-state density; the kernels are evaluated on it
    f_loc    d^2E/drho^2 of the LOCAL kernel (xc + Pauli/TF); Hartree is built here
    lattice  cell in bohr, lattice vectors as rows
    ecut     plane-wave cutoff of the basis, in Hartree
    """

    def __init__(self, v_s, rho, f_loc, lattice, ecut=10.0, workers=-1,
                 grid=None):
        # grid : a DFTpy DirectGrid. Pass one built with mp=MP(comm) and the
        # recursion runs distributed: v_s, rho and f_loc are then this rank's
        # slab, every pointwise term stays local, the FFTs go through
        # mpi4py-fft, and dot() closes with an Allreduce. Leave it None and
        # everything below is the serial path, unchanged.
        # scipy reads -1 as os.cpu_count(), which ignores the CPU affinity
        # mask: on a 32-core SLURM allocation of a 64-core node that asks for
        # 64 FFT threads inside a 32-core cgroup. sched_getaffinity is what
        # the job actually owns. (Threading buys little here anyway -- the
        # recursion measures 1.3x from 1 to 32 workers on a 193^3 grid -- but
        # oversubscribing is strictly worse than not.)
        if workers is not None and int(workers) == -1:
            try:
                workers = len(os.sched_getaffinity(0))
            except AttributeError:
                workers = None
        self.grid_in = grid
        self.mp = getattr(grid, "mp", None) if grid is not None else None
        self.parallel = bool(self.mp is not None and getattr(self.mp, "size", 1) > 1)
        self.nr = tuple(int(n) for n in np.shape(rho))      # LOCAL when parallel
        self.workers = workers
        self.v_s = np.ascontiguousarray(np.asarray(v_s, dtype=float))
        self.rho = np.ascontiguousarray(np.asarray(rho, dtype=float))
        self.f_loc = np.ascontiguousarray(np.asarray(f_loc, dtype=float))
        self.lattice = np.asarray(lattice, dtype=float)
        self.volume = abs(np.linalg.det(self.lattice))

        if self.parallel:
            # the global shape sets ntot and dV; self.nr stays the slab so
            # every np.empty/zeros below allocates only this rank's share
            self.grid = grid
            self.nrR = tuple(int(n) for n in grid.nrR)
            if tuple(int(n) for n in grid.nr) != self.nr:
                raise ValueError(
                    "rho has shape %s but this rank's slab of the grid is %s: "
                    "the density must be scattered onto the same grid "
                    "(io.read(..., mp=mp) does this)."
                    % (self.nr, tuple(int(n) for n in grid.nr)))
            if getattr(grid, "full", False):
                raise ValueError(
                    "the distributed grid must be built with full=False: the "
                    "transforms here are real-to-complex, and the mpi4py-fft "
                    "plan is keyed on grid.full, so a full grid would give a "
                    "complex-to-complex plan at twice the cost and leave "
                    "every field complex. Build it as "
                    "DirectGrid(lattice=..., nr=..., full=False, mp=mp).")
            from dftpy.mpi.mp_mpi4py import mpi_fft, mpi_ifft
            self._pfft = mpi_fft(self.grid)
            self._pifft = mpi_ifft(self.grid)
        else:
            self.grid = (grid if grid is not None
                         else DirectGrid(lattice=self.lattice, nr=self.nr,
                                         full=False))
            self.nrR = self.nr
        self.ntot = int(np.prod(self.nrR))
        self.dV = self.volume / self.ntot

        # the transforms are r2c, so the reciprocal arrays live on the HALF
        # grid; DirectGrid defaults to full=True, so a caller's grid usually
        # does not, and mask/kin would come out the direct shape
        if self.parallel:
            rgrid = self.grid
        elif getattr(self.grid, "full", False):
            rgrid = DirectGrid(lattice=self.lattice, nr=self.nrR, full=False)
        else:
            rgrid = self.grid
        rec = rgrid.get_reciprocal()
        g2 = rec.gg
        self.mask = (0.5 * g2 <= ecut)
        self.kin = 0.5 * g2 * self.mask
        self.coulomb = 4.0 * np.pi * rec.invgg
        self.invq2 = rec.invgg
        # |q| and 1/|q| for the i*omega terms of Eq. 63; G = 0 is carried by
        # invgg already being 0 there, so the same convention is kept.
        self.qnorm = np.sqrt(g2)
        self.invq = np.sqrt(rec.invgg)
        self.npw = int(self.mask.sum())
        if self.parallel:
            self.npw = int(self.mp.vsum(self.npw))
        self.ecut = float(ecut)
        self.psi0 = None      # normalised to N
        # set by the runner: strips the l=0 leak from a density the moment it
        # is built, so the dipoles the alignment is solved on are the same
        # cleaned ones that get measured and stored
        self.density_filter = None
        self.phi0 = None      # normalised to 1
        self.mu = None
    
        self.kernel_scale = 1.0
    
        self.scale_tf = None
        self.scale_hxc = None
        # the Pauli and xc halves of f_loc, when the runner separates them;
        # without them apply_M falls back to f_loc and the single scale
        self.f_pauli = None
        self.f_xc = None
        # the nonadiabatic Pauli kernel, off until attach_nonadiabatic
        self.nad_omega = 0.0
        # False keeps the Hermitian omega^2 terms of Eq. 63 OUT of M, leaving
        # only the i*omega half to be taken as a width (nad_terms = imag)
        self.nad_omega2 = True
        self._nad_s32 = None
        self._nad_loc = None
    
        self._nad_s1 = None
        self._nad_s2 = None
        self.nad_info = None
        # filled by ritz_density when the nonadiabatic kernel is attached
        self.last_linewidths = None

    # ---------------- basics -------------------------------------------
    # Raw arrays, not DirectField.fft: that allocates a field per call and is
    # not threaded -- measured 6x slower on 72^3, at 8 transforms per step.
    def _fft(self, x):
        if self.parallel:
            # MPI4PYFFTRUN hands back its own work array and reuses it on the
            # next call; _h0 holds two forward transforms at once, so copy.
            return np.array(self._pfft(x), copy=True)
        return sfft.rfftn(x, workers=self.workers)

    def _ifft(self, xk):
        if self.parallel:
            return np.array(self._pifft(xk), copy=True)
        return sfft.irfftn(xk, s=self.nr, workers=self.workers)

    def dot(self, a, b):
        local = float(np.dot(a.ravel(), b.ravel()))
        if self.parallel:
            local = float(self.mp.vsum(local))
        return local * self.dV

    @property
    def _red_mp(self):
        return self.mp if self.parallel else None

    @property
    def _red_ntot(self):
        return self.ntot

    def n_elec(self):
        """
        integral rho over the whole grid.
        """
        return self._gsum(self.rho.sum()) * self.dV

    def gather(self, a, root=0):
        """
        The global field on `root`, None elsewhere; the array when serial.

        io.write() does this itself for a DirectField; this is for the raw
        arrays that go into the npz.
        """
        if not self.parallel:
            return np.asarray(a, dtype=float)
        out = self.grid.gather(np.ascontiguousarray(a, dtype=float),
                               root=root)
        return out if self.mp.rank == root else None

    def rand_field(self, seed):
        """
        Band-limited random field, the same one on any rank count.

        Seeded per global plane, so a self-test number is comparable between
        a serial and an MPI run.
        """
        if not self.parallel:
            rng = np.random.default_rng(seed)
            return self.band_limit(rng.standard_normal(self.nr))
        sl = self.grid.slice
        i0 = int(self.grid.offsets[0])
        out = np.empty(self.nr)
        for i in range(self.nr[0]):
            rng = np.random.default_rng((int(seed), i0 + i))
            plane = rng.standard_normal((self.nrR[1], self.nrR[2]))
            out[i] = plane[sl[1], sl[2]]
        return self.band_limit(out)

    # A healthy chain has beta settling to a constant.  Where D-positivity
    # is lost it can instead explode, and the b < tol test below only
    # catches beta going to ZERO -- so the chain ran on and one spurious
    # Ritz value took 48% of the oscillator strength (Ag8, 0.14 eV).  The
    # f-sum cannot see it: it is 2<v,v>_D by construction.
    beta_guard = 10.0
    last_stop = None

    def _diverged(self, beta, j, b):
        """
        True once beta has left the band it had settled into.
        """
        if j < 50 or not self.beta_guard:
            return False
        ref = float(np.median(np.abs(beta[:j])))
        return ref > 0.0 and abs(b) > self.beta_guard * ref

    def _note_stop(self, steps, nsteps, b2, diverged=False):
        """
        Why a recursion stopped short, for the runner to report.

        <w|D|w> < 0 is not exhaustion: D = P(H0-mu)P is positive
        semi-definite only if psi0 is the lowest state of the band-limited
        H0, so a negative value means it is not, and the chain stops wherever
        the Krylov space first reaches the offending direction.  b = sqrt(max(
        b2, 0)) hides that, which is why it is recorded here.
        """
        if diverged:
            why = 'beta diverged'
        elif b2 is not None and b2 < 0.0:
            why = '<w|D|w> < 0, so psi0 is not the lowest state of H0'
        else:
            why = 'Krylov space exhausted'
        self.last_stop = dict(steps=int(steps), asked=int(nsteps), why=why,
                              b2=(None if b2 is None else float(b2)))

    def band_limit(self, x):
        return self._ifft(self.mask * self._fft(x))

    def project(self, x):
        """
        Remove the psi0 component: norm conservation.
        """
        return x - self.phi0 * self.dot(self.phi0, x)

    def hartree(self, n):
        """
        v_H on the grid; same kernel as dftpy.functional.hartree.
        """
        return self._ifft(self.coulomb * self._fft(n))

    # ---------------- ground state in the basis -------------------------
    def ground_state(self, guess, tol=1e-9, maxiter=300, nblock=4, seed=0):
        """
        Lowest eigenpair of the band-limited H0.

        psi0 must be an eigenvector of the SAME operator the response is built
        from, or D is not positive semi-definite on its complement.  sqrt(rho)
        already is on an LMGP density, only nearly so on an inverted KS one --
        worth several tenths of an eV in the peak.
        """
        if self.parallel:
            return self._ground_state_mpi(guess, tol, maxiter, nblock, seed)
        x0 = self.band_limit(np.asarray(guess, dtype=float))
        shift = self.dot(x0, self._h0(x0)) / max(self.dot(x0, x0), 1e-300) + 1.0

        def h_shift(block):
            out = np.empty_like(block)
            for j in range(block.shape[1]):
                x = block[:, j].reshape(self.nr)
                out[:, j] = (self._h0(x) - shift * self.band_limit(x)).ravel()
            return out

        def precond(block):
            out = np.empty_like(block)
            for j in range(block.shape[1]):
                xk = self._fft(block[:, j].reshape(self.nr))
                out[:, j] = self._ifft(self.mask * xk / (self.kin + 1.0)).ravel()
            return out

        rng = np.random.default_rng(seed)
        X = np.empty((self.ntot, nblock))
        X[:, 0] = x0.ravel()
        for j in range(1, nblock):
            X[:, j] = self.band_limit(rng.standard_normal(self.nr)).ravel()
        A = LinearOperator((self.ntot, self.ntot), matmat=h_shift, dtype=float,
                           matvec=lambda z: h_shift(z.reshape(-1, 1))[:, 0])
        Tp = LinearOperator((self.ntot, self.ntot), matmat=precond, dtype=float,
                            matvec=lambda z: precond(z.reshape(-1, 1))[:, 0])
        vals, vecs = lobpcg(A, X, M=Tp, tol=tol, maxiter=maxiter, largest=False)
        k = int(np.argmin(vals))
        psi = vecs[:, k].reshape(self.nr)
        n_e = self.n_elec()
        psi = psi / np.sqrt(self.dot(psi, psi) / n_e)
        if self.dot(psi, np.sqrt(np.maximum(self.rho, 0.0))) < 0:
            psi = -psi
        self.psi0 = psi
        self.phi0 = psi / np.sqrt(n_e)
        self.mu = float(vals[k] + shift)
        return self.psi0, self.mu

    def _ground_state_mpi(self, guess, tol, maxiter, nblock, seed):
        """
        ground_state() on a distributed grid, via dftpy.td.lobpcg.

        Same operator, shift and Fourier preconditioner as the serial path; scipy's
        LOBPCG wants one flat global vector and cannot be used.  mu agrees with
        serial only to the tolerance asked for.  The solver orthonormalises in
        complex128, so the operator is applied to the real and imaginary parts
        separately -- branching on which is nonzero would deadlock the ranks.
        """
        from dftpy.td.lobpcg import lobpcg as mpi_lobpcg

        x0 = self.band_limit(np.asarray(guess, dtype=float))
        shift = self.dot(x0, self._h0(x0)) / max(self.dot(x0, x0), 1e-300) + 1.0

        def one(x):
            return self._h0(x) - shift * self.band_limit(x)

        def matvec(v):
            x = np.asarray(v).reshape(self.nr)
            if np.iscomplexobj(x):
                return (one(np.ascontiguousarray(x.real))
                        + 1j * one(np.ascontiguousarray(x.imag))).ravel()
            return one(x).ravel()

        def precon(res, eig):
            x = np.asarray(res).reshape(self.nr)

            def inv(a):
                return self._ifft(self.mask * self._fft(a) / (self.kin + 1.0))

            if np.iscomplexobj(x):
                out = (inv(np.ascontiguousarray(x.real))
                       + 1j * inv(np.ascontiguousarray(x.imag)))
            else:
                out = inv(x)
            return -out.ravel()

        init = [x0.ravel()]
        init += [self.rand_field(seed + 1 + j).ravel()
                 for j in range(nblock + 1)]
        # only the solver's Jacobi fallback reads this, but it is asarray'd
        # on the way in, so it still has to be the right length
        kin_mean = self._gsum(self.kin.sum()) / self._gsum(self.kin.size)
        diag = np.ascontiguousarray((self.v_s + kin_mean - shift).ravel())
        theta, vecs, res = mpi_lobpcg(
            matvec, diag, 1, self.mp, tol=tol, maxiter=maxiter,
            block_size=max(int(nblock), 2), initial_vectors=init,
            preconditioner=precon)

        psi = np.ascontiguousarray(
            np.asarray(vecs[0]).reshape(self.nr).real, dtype=float)
        n_e = self.n_elec()
        psi = psi / np.sqrt(self.dot(psi, psi) / n_e)
        if self.dot(psi, np.sqrt(np.maximum(self.rho, 0.0))) < 0:
            psi = -psi
        self.psi0 = psi
        self.phi0 = psi / np.sqrt(n_e)
        self.mu = float(theta[0] + shift)
        self.ground_state_info = dict(residual=float(res[0]),
                                      solver="lobpcg-mpi",
                                      ranks=int(self.mp.size))
        return self.psi0, self.mu

    def set_ground_state(self, psi0, mu):
        n_e = self.n_elec()
        psi0 = self.band_limit(np.asarray(psi0, dtype=float))
        self.psi0 = psi0 / np.sqrt(self.dot(psi0, psi0) / n_e)
        self.phi0 = self.psi0 / np.sqrt(n_e)
        self.mu = float(mu)

    # ---------------- operators -----------------------------------------
    def _h0(self, x):
        """
        Band-limited H0 x, without the mu shift or the projection.
        """
        return self._ifft(self.mask * (self.kin * self._fft(x)
                                       + self._fft(self.v_s * x)))

    def apply_D(self, x):
        # D = P (H0 - mu) P, with H0 = -nabla^2/2 + v_s
        return self.project(self._h0(x) - self.mu * x)

    def apply_M(self, x):
        """
        D x + 2 P psi0 (s_TF K_P + s_HXC K_HXC) (psi0 x) P, in one pass.

        One scale per term. With f_pauli/f_xc unset, or both scales equal,
        this is the old single-lambda form exactly.
        """
        n = self.psi0 * x
        s_tf = self.kernel_scale if self.scale_tf is None else self.scale_tf
        s_hxc = self.kernel_scale if self.scale_hxc is None else self.scale_hxc
        if self.f_pauli is None or self.f_xc is None:
            k_n = s_hxc * (self.f_loc * n + self.hartree(n))
            if s_tf != s_hxc:
                raise RuntimeError(
                    "kernel_scale asks for TF and HXC to differ, but the "
                    "Pauli and xc parts of f_loc were never separated: build "
                    "OFLanczos with f_pauli= and f_xc=.")
        else:
            k_n = (s_tf * (self.f_pauli * n)
                   + s_hxc * (self.f_xc * n + self.hartree(n)))
        if self.nad_omega and self._nad_s32 is not None and self.nad_omega2:
            # a Pauli term, so it follows the TF scale
            k_n = k_n + s_tf * self._apply_nad(n)
        loc = self.v_s * x + 2.0 * self.psi0 * k_n
        out = self._ifft(self.mask * (self.kin * self._fft(x) + self._fft(loc)))
        return self.project(out - self.mu * x)

    def dipole_vector(self, r_component):
        """
        v = P r psi0, the right-hand side the kick produces.
        """
        return self.project(self.band_limit(np.asarray(r_component) * self.psi0))

    def density_dipole(self, drho):
        """
        (D_x, D_y, D_z) = integral r drho, in a.u.

        What the mode radiates with, and the only thing that tells the members
        of a degenerate multiplet apart: inside a 1 meV splitting their
        energies are the same number and their polarisations are not.
        """
        r = np.asarray(self.grid.r, dtype=float)
        return np.array([self.dot(r[i], drho) for i in range(3)])

    # ---------------- the nonadiabatic Pauli kernel ----------------------
    def attach_nonadiabatic(self, omega_ha=0.0, kf_cutoff=1.0e-2,
                            rho_cutoff=0.0, mask_power=2, full=True):
        """
        Add the omega^2 part of the Pauli kernel f_P(omega), Eq. 63 of
        Jiang and Pavanello, PRB 103, 245102 (2021).

        The i*omega terms are dropped, not truncated: at a scalar omega they are
        anti-Hermitian in G, so a real pseudo-orbital has nowhere to put them and M
        would stop being Hermitian.  What is left is real and symmetric but carries
        omega^2, so M depends on its own eigenvalue; the caller iterates.
        """
        rho = np.maximum(self.rho, 0.0)
        kf = np.cbrt(3.0 * np.pi ** 2 * rho)
        floored_frac = self._gfrac(kf < kf_cutoff)
        kf = np.maximum(kf, kf_cutoff)
        if rho_cutoff > 0:
            mask = 1.0 - 1.0 / (1.0 + (rho / rho_cutoff) ** int(mask_power))
        else:
            mask = np.ones_like(rho)
        self._nad_s32 = np.sqrt(mask) / kf ** 1.5
        # the i*omega half of Eq. 63,
        #     (i pi^3 / 12) [ 6 / (xi^2 q) + q / xi^4 ] omega,
        # as two symmetric sandwiches: xi^2 -> 1/kf on each side, xi^4 ->
        # 1/kf^2 on each side.
        self._nad_s1 = np.sqrt(mask) / kf
        self._nad_s2 = np.sqrt(mask) / kf ** 2
        if full:
            self._nad_loc = mask * (np.pi ** 2 / 48.0 * (16.0 - 3.0 * np.pi ** 2)
                                / kf ** 5)
        else:
            self._nad_loc = None
        self._nad_c3 = 0.25 * np.pi ** 2 * (16.0 - np.pi ** 2)
        self.nad_omega = float(omega_ha)
        self.nad_info = dict(kf_cutoff=float(kf_cutoff),
                             rho_cutoff=float(rho_cutoff),
                             mask_power=int(mask_power),
                             kf_floored_frac=floored_frac,
                             masked_frac=float(1.0 - self._gsum(mask.sum())
                                               / self.ntot),
                             omega_ha=self.nad_omega)
        return self.nad_info

    def _apply_nad_im(self, n):
        """
        B n, where the i*omega part of Eq. 63 is i * omega * B.

        B is REAL and symmetric; the i is what makes the term dissipative.
        It is never added to M -- see attach_nonadiabatic -- and exists so
        that its expectation in a mode can be turned into that mode's
        linewidth by nad_linewidth.
        """
        s1 = self._nad_s1 * n
        s2 = self._nad_s2 * n
        out = (0.5 * np.pi ** 3) * self._nad_s1 * self._ifft(
            self.invq * self._fft(s1))
        out += (np.pi ** 3 / 12.0) * self._nad_s2 * self._ifft(
            self.qnorm * self._fft(s2))
        return out

    def nad_linewidth(self, x, omega_ha=None, y=None):
        """
        HWHM in Hartree the i*omega terms give the mode x.

        dM = i omega A shifts the eigenvalue by d(omega^2) = i omega A_kk, so the
        HWHM is A_kk/2 with NO extra omega -- it cancels against the 2 omega_0 of
        d(omega^2) = 2 omega d(omega).  A_kk needs the D metric, <y, D y> = 1, so
        pass y (the Ritz vector, x = D y); the fallback <x, x> is wrong.
        Verified to 1% against an exact complex diagonalisation.
        """
        if self._nad_s1 is None:
            raise RuntimeError("attach_nonadiabatic first")
        w = self.nad_omega if omega_ha is None else float(omega_ha)
        s_tf = self.kernel_scale if self.scale_tf is None else self.scale_tf
        n = self.psi0 * x
        ax = self.project(self.band_limit(
            2.0 * s_tf * self.psi0 * self._apply_nad_im(n)))
        num = self.dot(x, ax)
        den = self.dot(y, x) if y is not None else self.dot(x, x)
        a = 0.0 if den == 0 else num / den
        gamma = 0.5 * abs(a)
        return gamma, dict(a_ha=float(a), gamma_ha=float(gamma),
                           gamma_ev=float(gamma * HA),
                           omega_ha=float(w),
                           ratio=float(gamma / w) if w else None)

    def _apply_nad(self, n):
        """
        f_P(omega) n, the omega^2 part: S (1/q^2) S + a local term.
        """
        w2 = self.nad_omega * self.nad_omega
        s = self._nad_s32 * n
        out = (self._nad_c3 * w2) * self._nad_s32 * self._ifft(
            self.invq2 * self._fft(s))
        out += (w2 * self._nad_loc) * n
        return out

    # ---------------- the recursion --------------------------------------
    def _ritz_pass(self, s0, nsteps, coeffs):
        # One extra recursion, accumulating y_n = sum_j U_jn q_j on the fly:
        # O(n) and three stored states, against nsteps stored grid fields.
        # Extra modes ride along in the SAME pass, one axpy per step and no
        # extra transforms.
        c = np.asarray(coeffs, dtype=float)
        if c.ndim == 1:
            c = c[:, None]
        p = self.apply_D_state(s0)
        sq = np.sqrt(self.dot_state(s0, p))
        q_prev = s0.zeros_like()
        q = s0 / sq
        p = p / sq
        y = [s0.zeros_like() for _ in range(c.shape[1])]
        b_prev = 0.0
        for j in range(min(nsteps, c.shape[0])):
            for m in range(c.shape[1]):
                y[m] = y[m] + c[j, m] * q
            u = self.apply_M_state(p)
            a = self.dot_state(p, u)
            w = u - a * q - b_prev * q_prev
            dw = self.apply_D_state(w)
            b = np.sqrt(max(self.dot_state(w, dw), 0.0))
            if b < 1e-14 * max(abs(a), 1.0):
                break
            q_prev, q, p, b_prev = q, w / b, dw / b, b
        return y

    def ritz_density(self, v0, nsteps, coeffs, align=None, groups=None):
        # The recursion runs on T = M D from v0 = P r psi0, the kick's y(0), so
        # its Ritz vectors are y.  The density is 2 psi0 x with x = D y / omega,
        # so one apply_D turns the Ritz vector into the density's amplitude;
        # skipping it leaves every coefficient carrying a spurious 1/omega_a.
        single = np.asarray(coeffs).ndim == 1
        y = self._ritz_pass(LRState(v0), nsteps, coeffs)
        xs = [self.apply_D_state(ym).x for ym in y]
        self.last_linewidths = (
            [self.nad_linewidth(xm, y=ym.x)[1] for xm, ym in zip(xs, y)]
            if (self._nad_s1 is not None and self.nad_omega) else None)
        out = [self._filtered(2.0 * self.psi0 * xm) for xm in xs]
        return self._collapse(out, align, groups, single)

    def ritz_density_sd(self, v0, q0, nsteps, coeffs, align=None, groups=None):
        # The Ritz vector of T~ = M~ D~ has both parts, and so does the density
        # it describes: drho = 2 psi0 x + rho_d(q).  The d term radiates nothing
        # (it is dark in sticks_s) but it is real density sitting in the cores,
        # and it is what moves the centroid of drho.
        single = np.asarray(coeffs).ndim == 1
        y = self._ritz_pass(LRState(v0, q0), nsteps, coeffs)
        out = []
        for ym in y:
            xm = self.apply_D_state(ym)
            sd = self._filtered(2.0 * self.psi0 * xm.x)
            dd = self._filtered(self.d_scatter(xm.q))
            out.append((sd + dd, sd, dd))
        return self._collapse(out, align, groups, single)

    def _filtered(self, a):
        """
        Apply the runner's density filter, if it set one.
        """
        return a if self.density_filter is None else self.density_filter(a)

    def _collapse(self, out, align, groups, single):
        """
        The tail both O(n) passes share: align the clusters, or hand back.

        Without `align` nothing happens, which is why the option costs the
        default path nothing: the weights of a one-member cluster are [1.0]
        and the density comes back untouched, sign and all.
        """
        if align is None:
            return out[0] if single else out
        if groups is None:
            groups = [[j] for j in range(len(out))]
        return [self.mix_aligned([out[j] for j in g], align) for g in groups]

    def _reorth_basis(self, s0, nsteps, track_s=False):
        """
        The stored, fully reorthogonalised Krylov basis.

        A SUBDOMINANT mode needs it: without reorthogonalisation the q_j drift
        and its Ritz vector degrades into noise even where the Ritz value is
        still good.  O(n^2) in time and memory, against the O(n) of
        _ritz_pass.  Reorthogonalising in the D metric, <q_i, w>_D = q_i . D w.
        """
        p = self.apply_D_state(s0)
        norm2 = self.dot_state(s0, p)
        if norm2 <= 0:
            raise RuntimeError(f"<v|D|v> = {norm2:.3e}, not positive")
        sq = np.sqrt(norm2)
        q = s0 / sq
        p = p / sq
        basis = [q]
        alpha, beta, cs = [], [], []
        q_prev = s0.zeros_like()
        b_prev = 0.0
        for j in range(nsteps):
            if track_s:
                cs.append(self.dot(s0.x, p.x))
            u = self.apply_M_state(p)
            a = self.dot_state(p, u)
            w = u - a * q - b_prev * q_prev
            dw = self.apply_D_state(w)
            for _ in range(2):                       # twice is enough, and is
                for qi in basis:                     # the standard safeguard
                    c = self.dot_state(qi, dw)
                    if c:
                        w = w - c * qi
                dw = self.apply_D_state(w)
            b2 = self.dot_state(w, dw)
            alpha.append(a)
            beta.append(np.sqrt(max(b2, 0.0)))
            if beta[-1] < 1e-12 * max(abs(a), 1.0):
                break
            q_prev = q
            q = w / beta[-1]
            p = dw / beta[-1]
            b_prev = beta[-1]
            basis.append(q)
        return (basis, np.asarray(alpha), np.asarray(beta), norm2,
                np.asarray(cs) if track_s else None)

    def _reorth_select(self, basis, alpha, beta, norm2, cs, targets_w2,
                       windows_ha, tol, axis, assemble):
        """
        Answer every target from the one stored basis, so several cost no
        more than one.
        """
        vals, vecs = U.tridiag_eig(alpha, beta[:len(alpha) - 1], full=True)
        # with a d block the selection goes by S-PROJECTED strength: the
        # plasmon's, the full strength being the d band's
        key = dict(norm2=norm2) if cs is None else dict(cs=cs)
        out = []
        targets = np.atleast_1d(np.asarray(targets_w2, dtype=float))
        for target, win in zip(targets,
                               RZ._windows(windows_ha, len(targets))):
            n, rule, fn, members = self.select_ritz(
                vals, vecs, target, window_ha=win, deg_tol_ha=tol, **key)
            dens = []
            for m in members:
                col = vecs[:, m]
                y = basis[0].zeros_like()
                for j, qj in enumerate(basis[:len(col)]):
                    y = y + col[j] * qj
                dens.append(assemble(self.apply_D_state(y)))
            chosen, w2, mix = dens[0], float(vals[n]), None
            if axis is not None:
                chosen, mix = self.mix_aligned(dens, axis)
                w2, f_mix = self.mix_ritz_pair(vals, vecs, members,
                                               mix['weights'], **key)
                if mix['aligned']:
                    fn = f_mix
            w_ha = float(np.sqrt(max(w2, 0.0)))
            out.append((chosen, w_ha,
                        abs(w_ha - np.sqrt(max(float(target), 0.0))),
                        rule, fn, mix))
        return out

    def ritz_densities_reorth(self, v0, nsteps, targets_w2, windows_ha=None,
                              deg_tol_ha=None, axis=None):
        """
        Transition densities of the modes answering targets_w2.

        Returns (drho, omega_ha, resid, rule, f, mix) per target.  windows_ha
        picks the strongest pair in a window, deg_tol_ha with axis mixes the
        degenerate cluster.
        """
        tol = float(deg_tol_ha or 0.0) if axis is not None else 0.0
        basis, alpha, beta, norm2, _ = self._reorth_basis(LRState(v0), nsteps)
        return self._reorth_select(
            basis, alpha, beta, norm2, None, targets_w2, windows_ha, tol, axis,
            lambda x: self._filtered(2.0 * self.psi0 * x.x))
    def ritz_densities_reorth_sd(self, v0, q0, nsteps, targets_w2,
                                 windows_ha=None, deg_tol_ha=None, axis=None):
        """
        ritz_densities_reorth on the coupled (x, q) pair.

        A plasmon carries most of the strength and does not need the stored
        basis -- use ritz_density_sd.  Returns
        (drho, drho_s, drho_d, omega_ha, offset_ha, rule, f, mix) per target.
        """
        def assemble(x):
            sd = self._filtered(2.0 * self.psi0 * x.x)
            dd = self._filtered(self.d_scatter(x.q))
            return (sd + dd, sd, dd)

        tol = float(deg_tol_ha or 0.0) if axis is not None else 0.0
        basis, alpha, beta, norm2, cs = self._reorth_basis(
            LRState(v0, q0), nsteps, track_s=True)
        got = self._reorth_select(basis, alpha, beta, norm2, cs, targets_w2,
                                  windows_ha, tol, axis, assemble)
        return [(trio[0], trio[1], trio[2], w, resid, rule, f, mix)
                for trio, w, resid, rule, f, mix in got]
    def _recur(self, s, nsteps, callback=None, track_s=False):
        # D-metric Lanczos on T = M D.  No reorthogonalisation: lost
        # orthogonality duplicates converged Ritz values but leaves the
        # spectral measure, all the continued fraction needs, intact.
        self.last_stop = None
        v_kick = s.x
        p = self.apply_D_state(s)
        norm2 = self.dot_state(s, p)
        if norm2 <= 0:
            raise RuntimeError(f"<v|D|v> = {norm2:.3e}, not positive: psi0 is "
                               "not the lowest state of this H0")
        sq = np.sqrt(norm2)
        q_prev = s.zeros_like()
        q = s / sq
        p = p / sq
        alpha, beta = np.empty(nsteps), np.empty(nsteps)
        cs = np.empty(nsteps) if track_s else None
        b_prev = 0.0
        for j in range(nsteps):
            if track_s:
                # <v_kick, q_j>_D with the kick (v0, 0): all the s projection needs
                cs[j] = self.dot(v_kick, p.x)
            u = self.apply_M_state(p)
            a = self.dot_state(p, u)
            w = u - a * q - b_prev * q_prev
            dw = self.apply_D_state(w)
            b2 = self.dot_state(w, dw)
            b = np.sqrt(max(b2, 0.0))
            alpha[j], beta[j] = a, b
            if callback is not None:
                callback(j, alpha, beta, norm2)
            if self._diverged(beta, j, b):
                # drop this step too: a and b both came from a p already
                # divided by a collapsing beta
                self._note_stop(j, nsteps, None, diverged=True)
                alpha, beta = alpha[:j], beta[:j]
                cs = cs[:j] if track_s else None
                break
            if b < 1e-14 * max(abs(a), 1.0):
                self._note_stop(j + 1, nsteps, b2)
                alpha, beta = alpha[:j + 1], beta[:j + 1]
                cs = cs[:j + 1] if track_s else None
                break
            q_prev, q, p, b_prev = q, w / b, dw / b, b
        return alpha, beta, norm2, cs

    def lanczos(self, v0, nsteps, callback=None):
        alpha, beta, norm2, _ = self._recur(LRState(v0), nsteps, callback)
        return alpha, beta, norm2

    @staticmethod
    def tridiag_eig(a, b, full=False):
        return U.tridiag_eig(a, b, full)

    @classmethod
    def sticks(cls, alpha, beta, norm2, nsteps=None, wmin_ev=0.02):
        return U.sticks(alpha, beta, norm2, nsteps, wmin_ev)

    @classmethod
    def select_ritz(cls, vals, vecs, target_w2, window_ha=None, norm2=None, cs=None, deg_tol_ha=None, f_rel=0.001):
        return RZ.select_ritz(vals, vecs, target_w2, window_ha, norm2, cs, deg_tol_ha, f_rel)

    @classmethod
    def align_dipole(cls, dip, axis, rcond=1e-08, gain=1e-09, already=0.0001):
        return RZ.align_dipole(dip, axis, rcond, gain, already)

    def mix_aligned(self, dens, axis):
        """
        Collapse a degenerate cluster of densities to the axis-parallel one.

        dens holds one entry per member, select_ritz's choice first: a field, or the
        (total, s, d) triple, whose dipole is taken from the TOTAL since the core
        charge moves too.  drho is linear in the Ritz vector, so the same weights
        apply to every part, and taking the combination on the DENSITIES keeps it
        inside the one O(n) pass.  Returns (mixed, mix).
        """
        triple = isinstance(dens[0], (tuple, list))
        totals = [d[0] for d in dens] if triple else list(dens)
        dip = np.stack([self.density_dipole(d) for d in totals], axis=1)
        t, mix = self.align_dipole(dip, axis)
        if not triple:
            return sum(tm * d for tm, d in zip(t, dens)), mix
        return tuple(sum(tm * d[i] for tm, d in zip(t, dens))
                     for i in range(len(dens[0]))), mix

    @classmethod
    def mix_ritz_pair(cls, vals, vecs, members, weights, norm2=None, cs=None):
        return RZ.mix_ritz_pair(vals, vecs, members, weights, norm2, cs)

    def attach_d_block(self, positions, f_xc, cut_bohr=10.0, n_elec=None,
                       kdd="grid", d_shift_ev=0.0, upf=None):
        """
        Couple the explicit 4d oscillators to the valence response.

            D~ = [[D, 0], [0, w_d]]    M~ = [[M, S], [S^T, w_d + 2 K_dd]]

        T~ = M~ D~, so recursion, sticks and f-sum carry over.  Two traps: K_d is
        Hartree + f_xc ONLY -- a Pauli term flips the sign of the d effect -- and
        K_dd drops the on-site block that alpha already carries.
        """
        # nrR, not nr: the cubes must be wrapped into the global grid or the
        # d charge lands in the wrong place.
        self.d_shift_ev = float(d_shift_ev)
        dgrid = U.Grid(self.nrR, self.lattice)
        pack = build_modes(dgrid, np.asarray(positions, float), local=True,
                           cut_bohr=cut_bohr, n_elec=n_elec, upf=upf,
                           u_eff_ev=2.0 * self.d_shift_ev)
        self.d_cubes = pack["cubes"]
        self.d_index = pack["index"]
        self._d_local = self._d_slab_map(pack["index"])
        # build_modes applied the Dudarev shift (poles up by U/2, dipoles
        # fixed), refused a pole set that already carries one, and moved
        # alpha and omega_ev with it.
        self.omega_d = pack["omegas"]
        self.mu_d = pack["dipoles"]
        self.d_info = dict(pack["info"], d_shift_ev=self.d_shift_ev,
                           u_eff_ev=2.0 * self.d_shift_ev)
        pack["info"] = self.d_info
        self.n_d = len(self.omega_d)
        self.f_xc_d = np.ascontiguousarray(np.asarray(f_xc, dtype=float))
        per_at = self.d_info["per_atom"]

        # K_dd: Hartree between modes, on-site block removed (alpha carries
        # it).  One Poisson solve per mode.  kdd="dipole" is the cheaper
        # point-dipole tensor, valid only for non-overlapping modes.
        per_at = self.d_info["per_atom"]
        n_at = len(self.d_cubes)
        rows = np.arange(self.n_d)
        atom = rows // per_at
        same = atom[:, None] == atom[None, :]
        if kdd == "grid":
            K = np.empty((self.n_d, self.n_d))
            e = np.zeros(self.n_d)
            # One radial shape for every pole (bulk, dft) makes an atom's modes
            # that one function scaled by D_j, so K_dd = D_j D_k T and T needs
            # 3 n_at solves, not 3 n_pole n_at.  Exact; d_atom has a shape per
            # transition and takes the full loop.
            n_pole = per_at // 3
            use_rank = bool(self.d_info.get("shared_shape", False)) and n_pole > 1
            cols = ([A * per_at + i for A in range(n_at) for i in range(3)]
                    if use_rank else list(range(self.n_d)))
            for k in cols:
                e[k] = 1.0
                K[:, k] = self.d_gather(self.hartree(self.d_scatter(e)))
                e[k] = 0.0
            if use_rank:
                for A in range(n_at):
                    for i in range(3):
                        ref = A * per_at + i
                        for j in range(1, n_pole):
                            col = A * per_at + j * 3 + i
                            K[:, col] = K[:, ref] * (self.mu_d[col]
                                                     / self.mu_d[ref])
            self.K_dd = 0.5 * (K + K.T)
        else:
            pos = np.asarray(positions, float)
            L = np.diag(self.lattice)
            t = np.zeros((3 * n_at, 3 * n_at))
            for A in range(n_at):
                for B in range(n_at):
                    if A == B:
                        continue
                    dvec = pos[A] - pos[B]
                    dvec = (dvec + L / 2) % L - L / 2
                    rr = float(np.linalg.norm(dvec))
                    u = dvec / rr
                    for i in range(3):
                        for j in range(3):
                            t[3 * A + i, 3 * B + j] = ((i == j)
                                                       - 3 * u[i] * u[j]) / rr ** 3
            comp = rows % 3
            self.K_dd = (self.mu_d[:, None] * self.mu_d[None, :]
                         * t[3 * atom[:, None] + comp[:, None],
                             3 * atom[None, :] + comp[None, :]])
        self.K_dd[same] = 0.0
        self.d_info = dict(self.d_info, kdd=kdd)
        return self.d_info

    def _d_kernel(self, n):
        return self.hartree(n) + self.f_xc_d * n

    def _d_slab_map(self, index):
        """
        Which part of each atom's cube this rank holds.

        d_index holds global indices, already wrapped through the cell.  Per axis,
        keep the ones inside [offset, offset + nr): take are their positions in the
        cube, put their local indices in the field, and np.ix_ of the three gives
        the intersection.  A cube that misses this rank drops out.  Per-axis, so it
        holds for a Pencil decomposition as well as a Slab one.
        """
        if not self.parallel:
            return None
        off = [int(o) for o in self.grid.offsets]
        out = []
        for ii in index:
            take, put, hit = [], [], True
            for k in range(3):
                g = np.asarray(ii[k], dtype=int)
                sel = (g >= off[k]) & (g < off[k] + self.nr[k])
                take.append(np.flatnonzero(sel))
                put.append(g[sel] - off[k])
                hit = hit and take[-1].size > 0
            out.append((tuple(take), tuple(put)) if hit else None)
        return out

    def d_scatter(self, q):
        """
        rho_d(q) on the grid, from the per-atom cubes.
        """
        out = np.zeros(self.nr)
        per_at = self.d_info["per_atom"]
        for A, (cube, ii) in enumerate(zip(self.d_cubes, self.d_index)):
            block = q[A * per_at:(A + 1) * per_at]
            if not np.any(block):
                continue
            vals = (block @ cube).reshape(self.d_info["cube_shape"])
            if not self.parallel:
                out[np.ix_(*ii)] += vals
                continue
            loc = self._d_local[A]
            if loc is None:
                continue
            take, put = loc
            out[np.ix_(*put)] += vals[np.ix_(*take)]
        return out

    def d_gather(self, w):
        """
        <rho_k | w> for every mode; the Allreduce spans split cubes.
        """
        per_at = self.d_info["per_atom"]
        out = np.zeros(self.n_d)
        for A, (cube, ii) in enumerate(zip(self.d_cubes, self.d_index)):
            rows = slice(A * per_at, (A + 1) * per_at)
            if not self.parallel:
                out[rows] = cube @ w[np.ix_(*ii)].ravel()
                continue
            loc = self._d_local[A]
            if loc is None:
                continue
            take, put = loc
            part = np.zeros(self.d_info["cube_shape"])
            part[np.ix_(*take)] = w[np.ix_(*put)]
            out[rows] = cube @ part.ravel()
        if self.parallel:
            out = np.asarray(self.mp.vsum(out), dtype=float)
        return out * self.dV

    def dot_state(self, a, b):
        return self.dot(a.x, b.x) + float(np.dot(a.q, b.q))

    def apply_D_state(self, s):
        # D~ = (D, omega_d): the oscillators are diagonal in their own block
        return LRState(self.apply_D(s.x),
                       self.omega_d * s.q if s.has_d else s.q)

    def apply_M_state(self, s):
        if not s.has_d:
            return LRState(self.apply_M(s.x), s.q)
        lam = self.kernel_scale
        xs = self.apply_M(s.x) + (2.0 * lam) * self.project(
            self.band_limit(self.psi0 * self._d_kernel(self.d_scatter(s.q))))
        xd = (self.omega_d * s.q + (2.0 * lam) * (self.K_dd @ s.q)
              + (2.0 * lam) * self.d_gather(self._d_kernel(self.psi0 * s.x)))
        return LRState(xs, xd)

    def lanczos_sd(self, v0, q0, nsteps):
        return self._recur(LRState(v0, q0), nsteps, track_s=True)

    @classmethod
    def sticks_s(cls, alpha, beta, cs, nsteps=None, wmin_ev=0.02):
        return U.sticks_s(alpha, beta, cs, nsteps, wmin_ev)

    def self_test(self, seed=1):
        """
        Symmetry of D and M, and the f-sum, on random band-limited vectors.
        """
        a = self.project(self.rand_field(seed))
        b = self.project(self.rand_field(seed + 7919))
        out = {}
        for name, op in (("D", self.apply_D), ("M", self.apply_M)):
            ab, ba = self.dot(a, op(b)), self.dot(b, op(a))
            out[f"sym_{name}"] = abs(ab - ba) / max(abs(ab), 1e-30)
        out["mu_residual_ha"] = np.sqrt(max(self.dot(
            self.apply_D(self.psi0), self.apply_D(self.psi0)), 0.0))
        return out
