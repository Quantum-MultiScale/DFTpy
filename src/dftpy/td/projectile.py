"""Gaussian projectile moving at constant velocity."""

import numpy as np

from dftpy.field import DirectField
from dftpy.functional.hartree import Hartree

__all__ = ['Projectile', 'ExternalPotential']

# amu in Hartree atomic units of mass
AMU_TO_AU = 1822.888486209


class Projectile:
    """
    Charge ``Z`` on the trajectory ``R(t) = R0 + v t``.

    The charge is a normalised Gaussian of width ``sigma``. Electrons see
    ``-Hartree(rho_Z)``, the same Coulomb convention as the Hartree term.
    The projectile is not an ion: the velocity is held fixed, so it is not
    added to ``Ions`` or the local pseudopotential.
    """

    def __init__(self, Z, R0, velocity, sigma=0.4, mass_amu=None):
        self.Z = float(Z)
        self.R0 = np.asarray(R0, dtype=float)
        self.velocity = np.asarray(velocity, dtype=float)
        self.sigma = float(sigma)
        self.mass_amu = mass_amu
        self.speed = float(np.linalg.norm(self.velocity))
        self.vhat = self.velocity / self.speed if self.speed > 0 else np.zeros(3)
        self._hartree = Hartree()

    @classmethod
    def from_config(cls, config, cell_lengths=None):
        """``[PROJECTILE]``. ``position`` is fractional; ``cell_lengths`` are in bohr."""
        c = config["PROJECTILE"]
        R = np.asarray(c["position"], dtype=float)
        if cell_lengths is not None:
            R = R * np.asarray(cell_lengths, dtype=float)
        return cls(Z=c["charge"], R0=R, velocity=c["velocity"],
                   sigma=c["sigma"], mass_amu=c["mass"])

    def position(self, t):
        return self.R0 + self.velocity * t

    def _min_image(self, grid, R):
        """``r - R`` on an orthorhombic cell."""
        lat = np.asarray(grid.lattice)
        off = np.abs(lat - np.diag(np.diag(lat))).max()
        if off > 1e-8 * max(np.abs(lat).max(), 1.0):
            raise NotImplementedError("Projectile assumes an orthorhombic cell.")
        L = np.diag(lat)
        r = np.asarray(grid.r)
        d = np.empty_like(r)
        for i in range(3):
            di = r[i] - R[i]
            d[i] = di - L[i] * np.round(di / L[i])
        return d

    def charge_density(self, grid, t):
        """Gaussian of integral ``Z`` centred at ``R(t)``."""
        d = self._min_image(grid, self.position(t))
        d2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
        rho_p = DirectField(grid, rank=1,
                            griddata_3d=np.exp(-d2 / (2.0 * self.sigma ** 2)))
        return rho_p * (self.Z / rho_p.integral())

    def potential(self, grid, t):
        """Potential felt by electrons. Negative for ``Z > 0``."""
        return -self._hartree(self.charge_density(grid, t), calcType={"V"}).potential

    def force(self, rho, t):
        """``∫ rho ∇V``."""
        V = self.potential(rho.grid, t)
        gradV = V.gradient(flag='standard', force_real=True)
        return np.asarray((rho * gradV).integral(), dtype=float)

    def stopping_power(self, rho, t):
        """``S = -F · v̂`` in Ha/bohr."""
        if self.speed == 0.0:
            return 0.0
        return float(-np.dot(self.force(rho, t), self.vhat))

    def interaction_energy(self, rho, t):
        """``∫ rho V dr`` in Ha."""
        return float((rho * self.potential(rho.grid, t)).integral())

    def momentum(self):
        if self.mass_amu is None:
            return np.zeros(3)
        return self.velocity * self.mass_amu * AMU_TO_AU

    def info(self, grid=None):
        msg = (f"Projectile: Z = {self.Z}, |v| = {self.speed:.4f} a.u., "
               f"sigma = {self.sigma:.4f} bohr")
        if grid is not None:
            h = float(np.max(np.diag(np.asarray(grid.lattice)) / np.asarray(grid.nr)))
            msg += f", grid spacing = {h:.4f} bohr (sigma/h = {self.sigma / h:.2f})"
            if self.sigma < 1.2 * h:
                msg += "  [WARNING: sigma barely resolved, refine the grid]"
        return msg


class ExternalPotential:
    """
    Add ``v_ext`` on top of a total functional.

    PredictorCorrector rebuilds ``hamiltonian.v`` from the functional on every
    corrector iteration, so the projectile potential has to live here.
    ``dftpy.functional.external_potential.ExternalPotential`` is a single term
    inside a ``TotalFunctional``, not a wrapper around one.
    """

    def __init__(self, functionals, v_static=None):
        self._tf = functionals
        self.v_ext = None
        self.v_static = v_static

    def _extra(self):
        if self.v_static is None:
            return self.v_ext
        if self.v_ext is None:
            return self.v_static
        return self.v_static + self.v_ext

    def __call__(self, rho, calcType=('V',), current=None, **kwargs):
        out = self._tf(rho, calcType=calcType, current=current, **kwargs)
        extra = self._extra()
        if extra is not None:
            if 'V' in calcType:
                out.potential = out.potential + extra
            if 'E' in calcType:
                out.energy = out.energy + float((rho * extra).integral())
        return out

    def __getattr__(self, name):
        return getattr(self._tf, name)
