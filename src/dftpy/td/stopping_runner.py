"""Real-time electronic stopping power."""

import numpy as np

from dftpy.constants import FORCE_CONV
from dftpy.mpi import sprint, mp
from dftpy.td.orbital_potential import PotentialWithoutVW
from dftpy.td.projectile import Projectile, ExternalPotential
from dftpy.td.real_time_runner import RealTimeRunner

__all__ = ['StoppingRunner']


class StoppingRunner(RealTimeRunner):
    """
    Propagate with a projectile and write ``Stopping_Power.data``.

    Columns match SHRED: time, R, P, S(t), <S>, rho, rho/<rho>, F.
    Column 8 is ``-F · v̂`` with the Ewald force included. The running average
    uses the electronic force only. Host ions stay frozen.
    """

    def __init__(self, rho0, functionals, projectile=None, timestep=0.01,
                 tmax=1.0, max_pc=100, tol_pc=1.0e-8, atol_pc=1.0e-8,
                 propagator='crank-nicholson', v_static=None,
                 host_ion_positions=None, host_zion=1.0,
                 outfile='Stopping_Power.data', config=None):

        if config is None:
            if projectile is None:
                raise ValueError(
                    "StoppingRunner needs a projectile. Either pass "
                    "projectile=Projectile(...), or use "
                    "StoppingRunner.from_config(config, rho0, functionals).")
            config = self._build_config(timestep=timestep, tmax=tmax,
                                        max_pc=max_pc, tol_pc=tol_pc,
                                        atol_pc=atol_pc, propagator=propagator)
        elif projectile is None:
            cell_lengths = np.diag(np.asarray(rho0.grid.lattice))
            projectile = Projectile.from_config(config, cell_lengths)
        self.projectile = projectile

        # -1/2 ∇² in the propagator is vW, so drop v_vW from the scalar potential.
        # The projectile is updated on v_ext; PredictorCorrector overwrites hamiltonian.v.
        wrapped = ExternalPotential(PotentialWithoutVW(functionals), v_static=v_static)
        wrapped.v_ext = projectile.potential(rho0.grid, 0.0)
        config = _copy_config_without_kick(config)

        super().__init__(rho0, config, wrapped)
        self.propagator.hamiltonian.kinetic_sigma = 0.0

        self.stopping_outfile = outfile
        self.mean_rho = float(self.N0 / rho0.grid.volume)
        self.stopping_history = []
        self._sp_integral = 0.0
        self._last_time = 0.0
        self.stopping_power_average = 0.0
        self._host_ion_positions = (
            None if host_ion_positions is None
            else np.asarray(host_ion_positions, dtype=float).reshape(-1, 3))
        self._host_zion = host_zion
        self._projectile_ewald = None

        self._sp_file = None
        if mp.is_root:
            self._sp_file = open(self.stopping_outfile, 'w')
            self._sp_file.write(
                " 1:Time 2-4:R(a.u.) 5-7:P(a.u.)[3] 8:SP(t)(a.u.) "
                "9:<SP> (a.u) 10:rho(a.u.) 11:rho/<rho> 12:F(a.u.)\n")

        sprint(self.projectile.info(rho0.grid))
        self.attach(self.calc_stopping_power, before_log=True)

    @staticmethod
    def _build_config(timestep, tmax, max_pc, tol_pc, atol_pc, propagator):
        """Start from DFTpy defaults and set the keys this runner exposes."""
        from dftpy.config import DefaultOption, OptionFormat

        config = OptionFormat(DefaultOption())
        config["TD"]["timestep"] = timestep
        config["TD"]["tmax"] = tmax
        config["TD"]["max_pc"] = max_pc
        config["TD"]["tol_pc"] = tol_pc
        config["TD"]["atol_pc"] = atol_pc
        config["TD"]["strength"] = 0.0
        config["PROPAGATOR"]["propagator"] = propagator
        return config

    @classmethod
    def from_config(cls, config, rho0, functionals, projectile=None, v_static=None,
                    ions=None):
        """Build from ``[TD]``, ``[PROPAGATOR]`` and ``[PROJECTILE]``."""
        if projectile is None:
            cell_lengths = np.diag(np.asarray(rho0.grid.lattice))
            projectile = Projectile.from_config(config, cell_lengths)
        proj = config.get("PROJECTILE", {})
        outfile = proj.get("outfile", "Stopping_Power.data")
        host_positions, host_charges = _host_ewald_from_ions(proj, ions)
        return cls(rho0, functionals, projectile=projectile,
                   v_static=v_static, outfile=outfile, config=config,
                   host_ion_positions=host_positions, host_zion=host_charges)

    @property
    def time(self):
        return self.nsteps * self.int_t

    def step(self):
        """Crank-Nicolson at the midpoint, observables at ``t + dt``."""
        t_mid = self.time + 0.5 * self.int_t
        self.functionals.v_ext = self.projectile.potential(self.rho.grid, t_mid)
        super().step()
        self.functionals.v_ext = self.projectile.potential(self.rho.grid, self.time)
        self.update_hamiltonian()

    @staticmethod
    def _wrap_cartesian_orthorhombic(R, lattice):
        """Fold cartesian coordinates into ``[0, L_i)``."""
        lat = np.asarray(lattice, dtype=float)
        off = np.abs(lat - np.diag(np.diag(lat))).max()
        L = np.diag(lat)
        R = np.asarray(R, dtype=float).reshape(3).copy()
        if off > 1e-8 * max(np.abs(lat).max(), 1.0):
            raise NotImplementedError("Ewald projectile wrap assumes an orthorhombic cell.")
        for i in range(3):
            R[i] -= L[i] * np.floor(R[i] / L[i])
        return R

    def _ewald_calculator(self, grid, proj_zion):
        from dftpy.ewald import ProjectileEwald

        ew = self._projectile_ewald
        if ew is None or ew.grid is not grid or ew.proj_zion != float(proj_zion):
            ew = ProjectileEwald(
                grid, self._host_ion_positions, self._host_zion, proj_zion)
            self._projectile_ewald = ew
        return ew

    @staticmethod
    def ewald_force_on_projectile(grid, host_positions_bohr, R_proj_bohr, *,
                                  host_zion=1.0, proj_zion=2.0, cache=None):
        """Point-ion Ewald force on the projectile. ``cache`` reuses the host sum."""
        from dftpy.ewald import ProjectileEwald

        R = StoppingRunner._wrap_cartesian_orthorhombic(R_proj_bohr, grid.lattice)
        if cache is None:
            cache = ProjectileEwald(grid, host_positions_bohr, host_zion, proj_zion)
        return cache.force(R)

    def calc_stopping_power(self):
        t = self.time
        p = self.projectile
        R = p.position(t)
        F_e = p.force(self.rho, t)
        F_ew = np.zeros(3, dtype=float)
        if self._host_ion_positions is not None:
            F_ew = self._ewald_calculator(self.rho.grid, p.Z).force(
                self._wrap_cartesian_orthorhombic(R, self.rho.grid.lattice))
        F = F_e + F_ew
        # Column 8 follows SHRED (total force). <S> integrates the electronic force.
        S_elec = float(-np.dot(F_e, p.vhat)) if p.speed else 0.0
        S = float(-np.dot(F, p.vhat)) if p.speed else 0.0

        dt = t - self._last_time
        self._sp_integral += S_elec * dt
        self._last_time = t
        self.stopping_power_average = self._sp_integral / t if t > 0 else 0.0

        rho_at = self._density_at(R)
        self.stopping_history.append(
            dict(t=t, R=R.copy(), F=F.copy(), S=S_elec,
                 S_avg=self.stopping_power_average, S_out=S))

        if self._sp_file is not None:
            vals = ([t] + list(R) + list(p.momentum())
                    + [S, self.stopping_power_average, rho_at,
                       rho_at / self.mean_rho if self.mean_rho else 0.0]
                    + list(F))
            self._sp_file.write("".join(f"{v:20.11E}" for v in vals) + "\n")
            self._sp_file.flush()

    def _density_at(self, R):
        d = self.projectile._min_image(self.rho.grid, R)
        d2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
        local_min = float(np.min(d2))
        idx = np.unravel_index(np.argmin(d2), d2.shape)
        local_val = float(np.asarray(self.rho)[idx])
        if not mp.is_mpi:
            return local_val
        allmin = mp.comm.allgather((local_min, local_val))
        return min(allmin, key=lambda x: x[0])[1]

    def stop(self):
        if self._sp_file is not None:
            self._sp_file.close()
            self._sp_file = None

    def run(self):
        try:
            return super().run()
        finally:
            self.stop()
            s = self.stopping_power_average
            sprint(f"Final <S_elec> = {s:.6f} Ha/bohr = "
                   f"{s * FORCE_CONV['Ha/Bohr']['eV/A']:.4f} eV/Ang")


def _copy_config_without_kick(config):
    new = dict(config)
    td = dict(config["TD"])
    td["strength"] = 0.0
    new["TD"] = td
    return new


def _host_ewald_from_ions(proj_conf, ions):
    """Positions and PP valences for the projectile Ewald force. ``ewald`` defaults to true."""
    if proj_conf is not None and not proj_conf.get("ewald", True):
        return None, 1.0
    if ions is None:
        return None, 1.0
    return np.asarray(ions.positions, dtype=float), np.asarray(ions.charges, dtype=float)
