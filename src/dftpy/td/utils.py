"""
Shared helpers for the time-dependent runners.

Three groups. The real-time kicks (``initial_kick`` and relatives); the
spectrum arithmetic every runner uses (``tridiag_eig``, ``sticks``,
``broaden``, ``peak_ev``); and the grid and cube machinery the d block needs
(``Grid``, ``cube_grid``, ``coordination``, ``LocalDModes``, ``kdd_dense``).
"""
from typing import Tuple, Optional

import numpy as np

from scipy import fft as sfft
from scipy.linalg import eigh_tridiagonal

from dftpy.constants import ENERGY_CONV, SPEED_OF_LIGHT
from dftpy.field import DirectField
from dftpy.grid import DirectGrid
from dftpy.td.d_data import element_data
from dftpy.td.operator import Operator

HA = ENERGY_CONV["Hartree"]["eV"]


def initial_kick(k: float, direction: int, psi: DirectField, mask: Optional[DirectField] = None) -> DirectField:
    x = psi.grid.r[direction]
    if mask is not None:
        x = x * mask
    psi1 = psi * np.exp(1j * k * x)
    psi1.cplx = True
    return psi1


def initial_kick_vector_potential(k: float, direction: int, psi: DirectField) -> Tuple[DirectField, np.ndarray]:
    psi1 = np.complex128(psi)
    psi1.cplx = True
    A = np.zeros[3]
    A[direction] = k * SPEED_OF_LIGHT
    return psi1, A


def vector_potential_energy(interval: float, volume: float, A: np.ndarray, A_prev: np.ndarray) -> float:
    energy = volume / 8.0 / np.pi / SPEED_OF_LIGHT ** 2 * (
            np.dot((A - A_prev), (A - A_prev)) / interval / interval)

    return energy


class PotentialOperator(Operator):

    def __init__(self, v: DirectField):
        self.v = v
        super().__init__(v.grid)

    def __call__(self, psi):
        return self.v * psi

    def energy(self, psi):
        return (self.v * np.real(np.conj(psi) * psi)).integral()

def calc_spectra_mu(mu, dt, kick = 1, sigma = 3E-5, sigma1=None, use_fft = True, de = 1E-3, emax=0.5):
    mu = mu - mu[0]
    nmax = int(2*np.pi/de/dt)
    if len(mu) < nmax and use_fft:
        mu = np.pad(mu, (0, nmax-len(mu)), 'constant')
    t = np.arange(len(mu)) * dt
    if sigma1 is not None:
        mu = mu * np.exp(-sigma*t)
    elif sigma is not None:
        mu = mu * np.exp(-sigma*t**2)
    if use_fft :
        omega = np.fft.rfftfreq(len(mu),d=dt)*2*np.pi
        spectra = np.fft.rfft(mu)
    else:
        omega = np.arange(0, emax, de)
        spectra = []
        for i, w in enumerate(omega):
            spectra.append(np.sum(mu*np.exp(-1.0j*w*t)))
        spectra = np.asarray(spectra)
    spectra = spectra.imag * omega * (-1.0 * dt / kick * 2.0 / np.pi)
    return omega, spectra


def tridiag_eig(a, b, full=False):
    # converged Ritz values repeat without reorthogonalisation, and those tight
    # clusters are what MRRR (stemr, scipy's default) fails on: fall through to
    # bisection, then to a dense solve, rather than lose them
    for driver in ("stemr", "stebz"):
        try:
            vals, vecs = eigh_tridiagonal(a, b, lapack_driver=driver)
            return vals, (vecs if full else vecs[0])
        except Exception:
            continue
    t = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
    vals, vecs = np.linalg.eigh(t)
    return vals, (vecs if full else vecs[0])


def sticks(alpha, beta, norm2, nsteps=None, wmin_ev=0.02):
    # sum f = 2 <v,v>_D = N at any recursion length
    k = len(alpha) if nsteps is None else min(int(nsteps), len(alpha))
    vals, first = tridiag_eig(alpha[:k], beta[:k - 1])
    w2 = np.asarray(vals, dtype=float)
    f = 2.0 * norm2 * np.asarray(first) ** 2
    keep = w2 > (wmin_ev / HA) ** 2
    return np.sqrt(w2[keep]), f[keep]


def sticks_s(alpha, beta, cs, nsteps=None, wmin_ev=0.02):
    # f_s,n = 2 <v_s, y_n>_D^2: the d oscillators stop radiating, energies
    # untouched.  Strengths drift off TRK without reorthogonalisation; peaks
    # survive.
    k = len(alpha) if nsteps is None else min(int(nsteps), len(alpha))
    vals, vecs = tridiag_eig(alpha[:k], beta[:k - 1], full=True)
    w2 = np.asarray(vals, dtype=float)
    f = 2.0 * (np.asarray(cs[:k]) @ vecs) ** 2
    keep = w2 > (wmin_ev / HA) ** 2
    return np.sqrt(w2[keep]), f[keep]


def broaden(omega_ev, f, window_ev, nomega, gamma_ev):
    # area-normalised Lorentzian: each line integrates to its own f, so the
    # spectrum obeys the sum rule the sticks do
    e = np.linspace(window_ev[0], window_ev[1], nomega)
    s = np.zeros_like(e)
    for oi, fi in zip(np.asarray(omega_ev, dtype=float),
                      np.asarray(f, dtype=float)):
        s += fi * (gamma_ev / np.pi) / ((e - oi) ** 2 + gamma_ev ** 2)
    return e, s


def peak_ev(e, s):
    return float(e[int(np.argmax(s))])


class Grid(DirectGrid):
    """
    DirectGrid plus the Poisson solve and minimum-image helper used here.

    Takes (nr, lattice) rather than DirectGrid's (lattice, nr).  Orthorhombic
    only: dist_vec wraps on the cell lengths.
    """

    def __init__(self, nr, lattice):
        lattice = np.asarray(lattice, float)
        off = lattice - np.diag(np.diag(lattice))
        if np.abs(off).max() > 1e-10 * max(np.abs(lattice).max(), 1.0):
            raise ValueError("Grid is orthorhombic only; lattice is not "
                             "diagonal")
        super().__init__(lattice=lattice, nr=tuple(int(n) for n in nr),
                         full=True)
        self.L = np.diag(lattice).copy()

    #-------Reciprocal and cartesian axes, lazily-------#
    # DirectGrid already caches r and the reciprocal grid, so these are views
    # on what DFTpy holds, not copies.  Materialising them in __init__ cost
    # 176 MiB at 128^3 before a single array was asked for.
    @property
    def X(self):
        return self.r[0]

    @property
    def Y(self):
        return self.r[1]

    @property
    def Z(self):
        return self.r[2]

    @property
    def coulomb(self):
        """
        4 pi / G^2 on the HALF grid, for the r2c transform poisson uses.

        self is full=True, so its own reciprocal grid is the full spectrum and
        the wrong shape for rfftn; this builds the r2c one once.
        """
        if getattr(self, "_coulomb", None) is None:
            half = DirectGrid(lattice=self.lattice,
                              nr=tuple(int(k) for k in self.nr), full=False)
            self._coulomb = 4.0 * np.pi * half.get_reciprocal().invgg
        return self._coulomb

    def poisson(self, rho, workers=-1):
        # r2c with threads, the same transform OFLanczos.hartree uses: half
        # the data and all the cores, so ~2x the full complex transform.  K_dd
        # is one of these per mode, which is where the d block spends its
        # setup.  DFTpy's Hartree functional is the same formula but wraps a
        # DirectField and returns a FunctionalOutput, slower again.
        return sfft.irfftn(self.coulomb * sfft.rfftn(rho, workers=workers),
                           s=tuple(int(k) for k in self.nr), workers=workers)

    def dist_vec(self, R):
        """
        Minimum-image vector from R to every grid point.
        """
        d = [self.X - R[0], self.Y - R[1], self.Z - R[2]]
        for k in range(3):
            d[k] = d[k] - self.L[k] * np.round(d[k] / self.L[k])
        return d


def cube_grid(grid, shape):
    """
    A DirectGrid of one cube, at the parent's spacing.

    All cubes share a shape, so this is built once and reused.  Lets the
    cube-local route integrate with DirectField like the full-grid routes, and
    it is built from the spacing rather than taken from the caller, so a
    non-DirectGrid parent is still fine.
    """
    h = np.asarray(grid.L, float) / np.asarray(grid.nr, int)
    return DirectGrid(lattice=np.diag(np.asarray(shape, float) * h),
                      nr=tuple(int(s) for s in shape), full=True)


# "atomic" = the atomic core -> virtual transitions, "bulk" = poles from
# D_POLES (an npz from poles_from_eps.py, or a UPF carrying them in PP_INFO --

