"""
``task = Lanczos``: orbital-free linear response, driven from an input file.

``LanczosRunner.from_config`` turns the ``[LANCZOS]`` section into a run.
``build`` makes the static potential and the kernel, ``setup`` the solver,
its ground state and the d block, and ``__call__`` drives the recursion --
one pass, or a self-consistent loop when the Pauli kernel depends on omega.
The algorithm itself is in :mod:`dftpy.td.of_lanczos`.
"""
import json
import os
import time
from contextlib import contextmanager

import numpy as np

from dftpy.constants import ENERGY_CONV
from dftpy.functional import Functional, TotalFunctional
from dftpy.functional.external_potential import ExternalPotential
from dftpy.mpi import sprint
from dftpy.td import lanczos_io as IO
from dftpy.td import mpi_reduce as R
from dftpy.td import utils as U
from dftpy.td.of_lanczos import HA, OFLanczos

__all__ = ['LanczosRunner']

#: Accepted spellings of the three routes. The aliases are the names the
#: real-time drivers these runs reproduce are known by.
# How v_s is made.  The kernel K = f_H + f_xc + f_P is the same in all
# three; a frozen term contributes to v_s and not to K, which is what
# "frozen" means.
#   scf        v_s = v[KEDF + XC + HARTREE + PSEUDO](rho)
#   nonlocal   the same, plus the frozen v[KEDF2](rho) - v[KEDF](rho)
#   inversion  v_s = -v_vW(rho), the exact inversion
ROUTE_ALIASES = {
    'scf': 'scf', 'of': 'scf', 'functional': 'scf', 'local': 'scf',
    'nonlocal': 'nonlocal', 'lmgp': 'nonlocal', 'embed': 'nonlocal',
    'kedf2': 'nonlocal',
    'inversion': 'inversion', 'ks': 'inversion', 'invert': 'inversion',
}


class LanczosRunner(R.Reducers):
    """
    Orbital-free Lanczos linear response for one density.

    rho0 must be a CONVERGED ground state: the recursion cannot relax it, and an
    unconverged one shows up as a small <phi0|sqrt(rho/N)> and a meaningless
    spectrum.  The KEDF of `functionals` must be the PAULI part, since the
    laplacian in H0 already supplies von Weizsacker.  Every keyword is a
    [LANCZOS] config entry; configentries.json carries the list.
    """

    def __init__(self, rho0, functionals, ions=None, route='scf', kedf_nl=None,
                 nsteps=1000, ecut=10.0, direc=(0, 1, 2), psi0='auto',
                 kernel_scale=1.0, gamma_ev=0.0816, window_ev=(0.0, 20.0),
                 nomega=2001, workers=-1, vac_rho=1.0e-9, vcap_ev=50.0,
                 tail=False, tden=None, tden_steps=800, tden_method='fast',
                 tden_axis=None, tden_deg_tol_ev=0.0, tden_project_l0=False,
                 nad_terms='omega2',
                 tden_l0_bins=40, d_block=False,
                 cut_bohr=10.0, u_eff_ev=0.0, d_source='atomic', d_poles=None,
                 d_pole_set=None, q0='full', upf=None, nonadiabatic=None,
                 omega_guess_ev=0.0, nad_maxiter=20, nad_tol_ev=0.01,
                 nad_mix=1.0, nad_kf_cutoff=1.0e-2, nad_rho_cutoff=1.0e-3,
                 nad_mask_power=2, provenance=None, outfile='lanczos'):
        self.rho0 = rho0
        self.functionals = functionals
        self.ions = ions

        key = str(route).lower()
        if key not in ROUTE_ALIASES:
            raise ValueError(
                f"unknown route {route!r}: use one of "
                f"{sorted(set(ROUTE_ALIASES.values()))} "
                f"(aliases {sorted(ROUTE_ALIASES)})")
        self.route = ROUTE_ALIASES[key]
        self.kedf_nl = kedf_nl

        self.nsteps = int(nsteps)
        self.ecut = float(ecut)
        self.direc = self._clean_direc(direc)
        self.psi0_mode = str(psi0).lower()
        if self.psi0_mode == 'auto':
            # On the inversion route sqrt(rho) IS the exact eigenstate of H0,
            # with eigenvalue 0; diagonalizing can then only lose accuracy.
            # Elsewhere it is only approximately stationary and LOBPCG is what
            # keeps D positive semi-definite on its complement.
            self.psi0_mode = 'sqrt' if self.route == 'inversion' else 'eig0'
        if self.psi0_mode not in ('eig0', 'sqrt'):
            raise ValueError(f"psi0 must be auto, eig0 or sqrt, got {psi0!r}")

        self.kernel_scale, self.scale_tf, self.scale_hxc = \
            self._parse_kernel_scale(kernel_scale)
        self.gamma_ev = float(gamma_ev)
        self.window_ev = (float(window_ev[0]), float(window_ev[1]))
        if self.window_ev[1] <= self.window_ev[0]:
            raise ValueError(f"window must be increasing, got {self.window_ev}")
        self.nomega = int(nomega)
        self.workers = int(workers)

        self.vac_rho = float(vac_rho)
        self.vcap_ev = float(vcap_ev)
        self.tail = bool(tail)
        self.tden = self._parse_tden(tden)
        self.tden_steps = int(tden_steps)
        self.tden_method = str(tden_method).lower()
        if self.tden_method not in ('fast', 'reorth'):
            raise ValueError("tden_method must be fast (O(n), the default) or "
                             "reorth (O(n^2), only a weak mode needs it), got "
                             "{!r}".format(tden_method))
        self.tden_axis = tden_axis
        self.tden_deg_tol_ev = float(tden_deg_tol_ev)
        if self.tden_deg_tol_ev < 0.0:
            raise ValueError("tden_deg_tol is a half-width in eV, got {!r}"
                             .format(tden_deg_tol_ev))
        self.nad_terms = str(nad_terms).lower()
        if self.nad_terms not in ('omega2', 'full', 'imag'):
            raise ValueError(
                "nad_terms must be 'omega2' (the Hermitian omega^2 terms of "
                "Eq. 63 alone), 'full' (those plus the i*omega terms, taken "
                "as a linewidth) or 'imag' (the i*omega terms ALONE, with the "
                "omega^2 terms left out of M), got {!r}".format(nad_terms))
        self.tden_project_l0 = bool(tden_project_l0)
        self.tden_l0_bins = int(tden_l0_bins)
        self._l0_idx = None
        self.tden_info = []

        self.d_block = bool(d_block)
        self.cut_bohr = float(cut_bohr)
        self.u_eff_ev = float(u_eff_ev)
        self.d_source = str(d_source).lower()
        self.d_poles = d_poles
        self.d_pole_set = d_pole_set
        self.q0 = str(q0).lower()
        if self.q0 not in ('full', 'valence'):
            raise ValueError(f"q0 must be full or valence, got {q0!r}")
        self.upf = upf

        self.nonadiabatic = (None if nonadiabatic is None
                             or str(nonadiabatic).lower() in
                             ('', 'none', 'off', 'false', 'no')
                             else str(nonadiabatic).lower())
        if self.nonadiabatic not in (None, 'qv'):
            raise ValueError(
                "nonadiabatic must be none or 'qv' (the frequency expansion of "
                "the dynamic Pauli kernel, dftpy.functional.nonadiabatic.qv), "
                "got {!r}".format(nonadiabatic))
        if self.nad_terms in ('full', 'imag') and not self.nonadiabatic:
            sprint("!WARN : nad_terms = {} has nothing to act on while "
                   "nonadiabatic is off; set nonadiabatic = qv or leave "
                   "nad_terms at omega2".format(self.nad_terms))
        self.omega_guess_ev = float(omega_guess_ev)
        self.nad_maxiter = int(nad_maxiter)
        self.nad_tol_ev = float(nad_tol_ev)
        self.nad_mix = float(nad_mix)
        if not 0.0 < self.nad_mix <= 1.0:
            raise ValueError("nad_mix must be in (0, 1], got {}"
                             .format(self.nad_mix))
        self.nad_kf_cutoff = float(nad_kf_cutoff)
        self.nad_rho_cutoff = float(nad_rho_cutoff)
        self.nad_mask_power = int(nad_mask_power)
        self.adiabatic_peak_ev = None
        self.self_test_nad = None
        self.nad_omega_ev = None
        # the width extracted from the i*omega half of Eq. 63, set after the
        # recursion when nad_terms == 'full'; None leaves broaden() untouched
        self.nad_gamma_ev = None
        self.nad_iterations = 0
        self.nad_converged = None
        if self.nonadiabatic:
            step = (self.window_ev[1] - self.window_ev[0]) / (self.nomega - 1)
            if self.nad_tol_ev < step:
                sprint("Note: the peak is read off a grid of {} points, i.e. "
                       "to {:.4f} eV, which is coarser than nad_tol = {:.4f} "
                       "eV. The iteration converges when the peak lands on the "
                       "same grid point twice; raise nomega to resolve it "
                       "finer.".format(self.nomega, step, self.nad_tol_ev))

        self.provenance = dict(provenance or {})
        self.outfile = str(outfile)

        self._funcs = self._split_functionals()
        self._check_grid()
        if self.route == 'nonlocal' and self.kedf_nl is None:
            raise ValueError(
                "route = nonlocal needs the nonlocal KEDF the density was "
                "converged with (kedf_nl=, or an active [KEDF2] section). "
                "Without it the frozen correction is identically zero and the "
                "route is just 'scf' under another name.")
        if self.tail and self.route != 'inversion':
            sprint("WARNING: tail = True only applies to route = inversion "
                   "(an scf or nonlocal density is the ground state of its own "
                   "functional, and replacing its tail would break that). "
                   "Ignored.")
            self.tail = False
        if self.route != 'inversion':
            
            self.vac_rho = 0.0
            self.vcap_ev = 0.0

        # filled in by build()/setup()
        self.v_s = None
        self.rho = None
        self.rho_inv = None
        self.f_loc = None
        self.f_pauli = None
        self.f_xc = None
        self.f_xc_d = None
        self.lz = None
        self.mu = None
        self.overlap = None
        self.self_test = None
        self.d_info = None
        self.tail_info = None
        self.n_electrons = None
        self.results = None

    # ------------------------------------------------------------------
    # setting up
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_kernel_scale(spec):
        """
        (overall, TF, HXC) from a float or from ``TF:0.5 HXC:1.0``.

        A bare number keeps the old meaning, one lambda on the whole kernel,
        so every lambda scan predating this reproduces exactly. Naming only
        one term leaves the other at 1.0 -- say so explicitly if that is not
        what is wanted.
        """
        if not isinstance(spec, str) or ":" not in spec:
            v = float(spec)
            return v, v, v
        got = {}
        for tok in spec.replace(",", " ").split():
            if ":" not in tok:
                raise ValueError(
                    "kernel_scale {!r}: expected TF:<x> HXC:<y>, got the bare "
                    "token {!r}".format(spec, tok))
            name, _, val = tok.partition(":")
            key = name.strip().upper()
            if key not in ("TF", "HXC"):
                raise ValueError(
                    "kernel_scale {!r}: unknown term {!r}, expected TF or HXC"
                    .format(spec, name))
            if key in got:
                raise ValueError(
                    "kernel_scale {!r}: {} given twice".format(spec, key))
            got[key] = float(val)
        tf = got.get("TF", 1.0)
        hxc = got.get("HXC", 1.0)
        # the overall figure reported in metadata and printed: only meaningful
        # when the two agree
        return (tf if tf == hxc else float("nan")), tf, hxc

    @staticmethod
    def _parse_tden(spec):
        """
        Which transition densities to save: 'off', 'peak', or frequencies.

        'peak' is the mode under the reported peak, a number is a frequency in
        eV, and any mixture of the two is allowed ('peak 3.0 4.5'). They all
        come out of ONE reorthogonalised recursion, so asking for several is
        no more expensive than asking for one.
        """
        if spec is None:
            return []
        items = spec.split() if isinstance(spec, str) else (
            list(spec) if np.iterable(spec) else [spec])
        out = []
        for item in items:
            s = str(item).strip().lower()
            if s in ('', 'off', 'none', 'false', 'no'):
                continue
            if s in ('peak', 'plasmon'):
                out.append(('peak', None))
                continue
            try:
                w = float(s)
            except ValueError:
                raise ValueError(
                    "tden takes 'off', 'peak' or frequencies in eV, got {!r}"
                    .format(item))
            if w <= 0:
                raise ValueError("a tden frequency must be positive (eV), "
                                 "got {}".format(w))
            out.append(('{:g}eV'.format(w), w))
        seen, unique = set(), []
        for label, w in out:
            if label not in seen:
                seen.add(label)
                unique.append((label, w))
        return unique

    @staticmethod
    def _clean_direc(direc):
        if np.isscalar(direc):
            direc = [direc]
        out = []
        for d in direc:
            d = int(d)
            if d not in (0, 1, 2):
                raise ValueError(f"direction must be 0, 1 or 2, got {d}")
            if d not in out:
                out.append(d)
        if not out:
            raise ValueError("no directions to kick")
        return out

    def _split_functionals(self):
        """
        The KEDF / XC / HARTREE / PSEUDO / EXT parts of the total functional.

        EXT is kept, and kept out of the kernel: an external potential is
        static by construction, which is exactly what belongs in v_s only.
        """
        found = {}
        self.externals = []
        func_dict = getattr(self.functionals, 'funcDict', None)
        if func_dict is None:
            raise TypeError("functionals must be a TotalFunctional")
        for key, func in func_dict.items():
            t = getattr(func, 'type', None)
            if t in ('KEDF', 'XC', 'HARTREE', 'PSEUDO'):
                found.setdefault(t, func)
            elif t == 'EXT':
                self.externals.append((key, func))
            elif t == 'DYNAMIC':
                sprint("WARNING: the DYNAMIC functional {!r} is a real-time "
                       "object - it needs the current, which linear response "
                       "does not have - so it is DROPPED from v_s and K. Its "
                       "frequency-domain counterpart is [LANCZOS] "
                       "nonadiabatic = qv.".format(getattr(func, 'name', key)))
            else:
                sprint("WARNING: functional {!r} of type {!r} is not one this "
                       "solver knows how to split into H0 and K, and is "
                       "DROPPED.".format(key, t))
        for t in ('KEDF', 'XC'):
            if t not in found:
                raise ValueError(
                    f"the total functional has no {t} part; the response "
                    f"kernel is f_Hartree + f_xc + f_Pauli and needs it")
        if 'HARTREE' not in found:
            found['HARTREE'] = Functional(type='HARTREE')
        return found

    # MPI: self.rho, self.v_s and every density are this rank's slab, so a
    # scalar off one goes through these.  No-ops on one rank.
    @property
    def _red_mp(self):
        return R.mp_of(self.rho0)

    @property
    def _red_ntot(self):
        return self._ntot_global

    @property
    def is_root(self):
        """
        True on one rank only: who writes the files.
        """
        mp = self._red_mp
        return True if mp is None else bool(mp.rank == 0)

    @property
    def _ntot_global(self):
        grid = self.rho0.grid
        return int(np.prod(getattr(grid, 'nrR', np.shape(self.rho0))))

    def _gather_field(self, a):
        """
        The global field on root, None elsewhere; for the raw npz arrays.
        """
        mp = self._red_mp
        if mp is None:
            return np.asarray(a, dtype=float)
        out = self.rho0.grid.gather(np.ascontiguousarray(a, dtype=float))
        return out if mp.rank == 0 else None

    def _check_grid(self):
        grid = self.rho0.grid
        mp = getattr(grid, 'mp', None)
        if mp is not None and getattr(mp, 'is_mpi', False) and mp.comm.size > 1:
            # The recursion, psi0 and the output are all distributed; the
            # analytic tail is not.  replace_tail fits kappa to the density's
            # shell medians and centre of mass with bare numpy reductions, so
            # on a slab it would fit a slice of the cluster and say nothing.
            if self.tail:
                raise RuntimeError(
                    "tail = True is still serial: replace_tail fits the "
                    "density's radial tail with reductions over the whole "
                    "grid (its centre of mass and its shell medians), and on "
                    "a distributed grid each rank would fit its own slab. "
                    "Run with tail off -- vac_rho and vcap handle the "
                    "vacuum of an inverted density and are MPI-correct -- or "
                    "run on one rank.")
        if getattr(grid, 'cplx', False):
            raise ValueError(
                "[GRID] cplx must be False for task = Lanczos. The pseudo "
                "orbital here is real (psi0 = sqrt(rho)); a complex grid is a "
                "real-time propagation setting.")
        if getattr(self.rho0, 'rank', 1) > 1:
            raise ValueError(
                "spin-polarized densities are not supported: the response is "
                "built on ONE real pseudo-orbital sqrt(rho).")

    @contextmanager
    def _d_environment(self):
        """
        Make the input file, not the environment, decide the d-pole source.

        :mod:`dftpy.td.d_embedding` reads ``D_SOURCE``, ``D_POLES`` and
        ``D_POLE_SET`` from the environment (it grew out of shell-driven runs).
        An input file that says ``d_source = bulk`` must win over a stale
        ``export`` in the caller's shell, so both the module globals and the
        environment are set here and restored afterwards.
        """
        from dftpy.td import d_embedding

        wanted = {'D_SOURCE': self.d_source,
                  'D_POLES': None if self.d_poles is None else str(self.d_poles),
                  'D_POLE_SET': None if self.d_pole_set is None
                  else str(self.d_pole_set)}
        old_env = {k: os.environ.get(k) for k in wanted}
        old_mod = {k: getattr(d_embedding, k, None) for k in wanted}
        try:
            for k, v in wanted.items():
                setattr(d_embedding, k, v)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            yield
        finally:
            for k, v in old_mod.items():
                setattr(d_embedding, k, v)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def _resolve_upf(self):
        """
        The pseudopotential carrying the d-shell data.
        """
        if self.upf:
            return str(self.upf)
        pp_list = getattr(self._funcs.get('PSEUDO'), 'PP_list', None) or {}
        for name in sorted(pp_list):
            if str(pp_list[name]).lower().endswith('.upf'):
                return str(pp_list[name])
        return None

    # ------------------------------------------------------------------
    # the Hamiltonian
    # ------------------------------------------------------------------
    def build(self):
        """
        Static potential, density, and the local part of the kernel.

        Returns
        -------
        (v_s, rho, rho_inv, f_loc): the potential H0 carries, the density the
        kernels are evaluated on, the density v_s was built from (they differ
        only when ``tail`` replaced it), and d^2(E_Pauli + E_xc)/drho^2.
        """
        from dftpy.td.real_time_runner import _warn_if_kedf_has_vw

        ke = self._funcs['KEDF']
        xc = self._funcs['XC']
        _warn_if_kedf_has_vw(TotalFunctional(KEDF=ke))

        rho = self.rho0
        rho_inv = rho
        if self.tail:
            from dftpy.td.tail_density import replace_tail
            try:
                rho_inv, self.tail_info = replace_tail(rho, verbose=False)
            except ValueError as err:
                raise ValueError(
                    "{} -- the analytic tail needs room between the density "
                    "and the cell boundary. Either use a bigger box or leave "
                    "tail off and let vac_rho/vcap handle the vacuum."
                    .format(err)) from err
            sprint("  tail replaced beyond r = {:.2f} bohr, kappa = {:.4f}"
                   .format(self.tail_info.get('r_match', float('nan')),
                           self.tail_info.get('kappa', float('nan'))))

        if self.route == 'inversion':
            # v_s = -v_vW makes H0 sqrt(rho) = 0 identically: the potential a
            # real-time run sees at t = 0 when the frozen -v_KS it carries
            # cancels everything the dynamics functional provides.
            vw = Functional(type='KEDF', name='vW')
            v_s = -vw(rho_inv, calcType={'V'}).potential
            for key, _ in self.externals:
                # An inverted v_s already accounts for every static potential
                # the density was produced under: adding one again would
                # double it. Say so rather than let it happen quietly.
                sprint("WARNING: external potential {!r} is NOT added to an "
                       "inverted v_s -- the inversion already contains every "
                       "static potential the input density was made with."
                       .format(key))
        else:
            parts = {'KEDF': ke, 'XC': xc, 'HARTREE': self._funcs['HARTREE']}
            if 'PSEUDO' in self._funcs:
                parts['PSEUDO'] = self._funcs['PSEUDO']
            for i, (_, func) in enumerate(self.externals):
                parts['EXT{}'.format(i)] = func
            total = TotalFunctional(**parts)
            if self.route == 'nonlocal':
                ext = ExternalPotential(
                    v=self.kedf_nl(rho, calcType={'V'}).potential
                    - ke(rho, calcType={'V'}).potential)
                total.UpdateFunctional(newFuncDict={'EXT': ext})
            v_s = total(rho_inv, calcType={'V'}).potential

        v_s = np.ascontiguousarray(np.asarray(v_s, dtype=float))
        if self.route == 'inversion':
            v_s = self._repair_vacuum(v_s, np.asarray(rho_inv, dtype=float))

        # The kernel is the second derivative of the functionals a propagation
        # UPDATES: the Pauli KEDF and xc here, Hartree inside OFLanczos. The
        # frozen part of v_s does not appear.
        f_loc = np.ascontiguousarray(np.asarray(
            TotalFunctional(KEDF=ke, XC=xc)(rho, calcType=['V2']).v2rho2,
            dtype=float))
        # the same thing split, so kernel_scale can scale the Pauli (TF) and
        # the Hartree+xc (HXC) terms by different amounts. f_pauli + f_xc is
        # f_loc to rounding, which setup checks.
        self.f_xc = np.ascontiguousarray(np.asarray(
            xc(rho, calcType=['V2']).v2rho2, dtype=float))
        self.f_pauli = np.ascontiguousarray(np.asarray(
            ke(rho, calcType=['V2']).v2rho2, dtype=float))
        if self.d_block:
            # the d modes see xc ONLY -- no Pauli term, which would flip the
            # sign of the d effect
            self.f_xc_d = np.ascontiguousarray(np.asarray(
                xc(rho, calcType=['V2']).v2rho2, dtype=float))

        self.v_s = v_s
        self.rho = np.ascontiguousarray(np.asarray(rho, dtype=float))
        self.rho_inv = np.ascontiguousarray(np.asarray(rho_inv, dtype=float))
        self.f_loc = f_loc
        self.n_electrons = float(rho.integral())
        return v_s, self.rho, self.rho_inv, f_loc

    def _repair_vacuum(self, v_s, rho_np):
        """
        Flatten and cap v_s where the inverted density is numerical noise.

        Inverting a density whose tail is at the 1e-10 floor gives a potential
        with hundreds of eV of structure in the vacuum. Real time never sees it
        (the density is zero there); a plane-wave basis does, because it sets
        the spectral width of H0 and therefore the recursion length.
        """
        if self.vac_rho > 0:
            far = rho_np < self.vac_rho
            shell = (rho_np >= self.vac_rho) & (rho_np < 10.0 * self.vac_rho)
            # one plateau for the whole vacuum: per rank it would step at
            # every slab boundary, inside the potential H0 is built from
            if self._gany(far) and self._gany(shell):
                plateau = self._gmedian(v_s[shell])
                deep = self._gmin(v_s[far]) * HA if self._gany(far) else 0.0
                v_s = np.where(far, plateau, v_s)
                sprint("  vacuum clamp: rho < {:g} on {:.1%} of the grid -> "
                       "v_s = {:.3f} eV (was as deep as {:.1f} eV)"
                       .format(self.vac_rho, self._gfrac(far),
                               plateau * HA, deep))
        if self.vcap_ev > 0:
            lim = self.vcap_ev / HA
            capped = np.abs(v_s) > lim
            frac = self._gfrac(capped)
            v_s = np.clip(v_s, -lim, lim)
            if frac:
                sprint("  potential capped at +-{:.1f} eV on {:.2%} of the grid"
                       .format(self.vcap_ev, frac))
        return np.ascontiguousarray(v_s)

    def setup(self):
        """
        Build the solver, its ground state and (optionally) the d block.
        """
        if self.v_s is None:
            self.build()
        grid = self.rho0.grid
        sprint("Lanczos linear response   route={}   grid={}   N={:.4f}   "
               "ecut={:.1f} eV".format(self.route, tuple(np.shape(self.rho)),
                                       self.n_electrons, self.ecut * HA))

        lz = OFLanczos(self.v_s, self.rho, self.f_loc, grid.lattice,
                       ecut=self.ecut, workers=self.workers, grid=grid)
        lz.kernel_scale = self.kernel_scale
        lz.f_pauli, lz.f_xc = self.f_pauli, self.f_xc
        lz.scale_tf = self.scale_tf
        lz.scale_hxc = self.scale_hxc
        drift = self._gmax(np.abs(self.f_pauli + self.f_xc - self.f_loc))
        scale = self._gmax(np.abs(self.f_loc)) or 1.0
        if drift / scale > 1e-10:
            raise RuntimeError(
                "f_pauli + f_xc differs from f_loc by {:.2e} of its scale: "
                "the split would change the kernel.".format(drift / scale))
        if (self.scale_tf, self.scale_hxc) != (self.kernel_scale,
                                               self.kernel_scale):
            sprint("  kernel_scale: TF {:g}, HXC {:g}"
                   .format(self.scale_tf, self.scale_hxc))
        if self.tden_project_l0:
            lz.density_filter = self._project_l0
        self.lz = lz
        sprint("  basis: {} plane waves of {} grid points".format(lz.npw, lz.ntot))
        if self.kernel_scale != 1.0:
            sprint("  kernel_scale (lambda) = {:g}".format(self.kernel_scale))

        guess = np.sqrt(np.maximum(self.rho_inv, 0.0))
        if self.psi0_mode == 'sqrt':
            lz.set_ground_state(guess, 0.0)
            lz.mu = lz.dot(lz.phi0, lz._h0(lz.phi0))
            self.mu = lz.mu
        else:
            _, self.mu = lz.ground_state(guess)
        norm = np.sqrt(self._gsum(np.sum(guess ** 2)) * lz.dV)
        self.overlap = lz.dot(lz.phi0, guess) / norm
        sprint("  psi0 ({}): mu = {:.6e} Ha ({:.4f} eV), "
               "<phi0|sqrt(rho/N)> = {:.6f}"
               .format(self.psi0_mode, self.mu, self.mu * HA, self.overlap))

        self.self_test = lz.self_test()
        sprint("  self-test: " + "  ".join("{}={:.2e}".format(k, v)
                                           for k, v in self.self_test.items()))

        if self.d_block:
            self._attach_d_block()
        return lz

    def _attach_d_block(self):
        if self.ions is None:
            raise ValueError("d_block needs the ions: the oscillators are "
                             "placed on the atoms.")
        upf = self._resolve_upf()
        if self.d_poles is None and upf is not None:
            from dftpy.td.d_data import upf_has_dblock
            if upf_has_dblock(upf):
                self.d_poles = upf
        positions = np.asarray(self.ions.positions, dtype=float)
        with self._d_environment():
            info = self.lz.attach_d_block(positions, self.f_xc_d,
                                          cut_bohr=self.cut_bohr,
                                          d_shift_ev=0.5 * self.u_eff_ev,
                                          upf=upf)
        self.d_info = info
        sprint("  d block: {} modes, {} transitions {}"
               .format(self.lz.n_d, info['n_trans'], info['labels']))
        sprint("    omega = {} eV, alpha = {:.2f} bohr^3, cube {} at {:.0f} bohr"
               .format(np.round(info['omega_ev'], 2), info['alpha'],
                       info['cube_shape'], info['cut_bohr']))
        if info.get('pole_set'):
            sprint("    poles  {} ({}) from {}"
                   .format(info['pole_set'], info.get('provenance', '?'),
                           self.d_poles))
            sprint("           {}".format(info.get('pole_source', '?')))
        if self.u_eff_ev:
            sprint("    U_eff = {:.2f} eV -> poles +{:.2f} eV, alpha {:.2f} -> "
                   "{:.2f} bohr^3".format(self.u_eff_ev, 0.5 * self.u_eff_ev,
                                          info['alpha_bare'], info['alpha']))
        return info

    # ------------------------------------------------------------------
    # spectra
    # ------------------------------------------------------------------
    def broaden(self, omega_ha, f):
        # With nad_terms == 'full' the width taken from the i*omega terms ADDS
        # to the nominal gamma: two Lorentzians convolve to a Lorentzian whose
        # half width is the SUM of theirs, quadrature being the Gaussian rule.
        g = self.gamma_ev + (self.nad_gamma_ev or 0.0)
        return U.broaden(np.asarray(omega_ha, dtype=float) * HA, f,
                         self.window_ev, self.nomega, g)

    def peak(self, omega_ha, f):
        e, s = self.broaden(omega_ha, f)
        return U.peak_ev(e, s), e, s

    def __call__(self):
        """
        Run it: one recursion per direction, or a self-consistent loop.
        """
        t0 = time.time()
        if self.lz is None:
            self.setup()
        if self.nonadiabatic and self.nad_terms == 'imag':
            # Only the i*omega half. It is not Hermitian and never enters M,
            # so it moves no eigenvalue and there is nothing to iterate: one
            # adiabatic recursion, then the width is evaluated at the peak
            # that recursion gives.
            self.lz.nad_omega2 = False
            sprint("  nad_terms = imag: the omega^2 terms are left out of M, "
                   "so this is one adiabatic recursion plus a width")
            # the attach normally happens inside the self-consistency loop,
            # which this branch skips -- without it _nad_s1 is None and the
            # Ritz pass has no operator to take the width from
            nad = dict(kf_cutoff=self.nad_kf_cutoff,
                       rho_cutoff=self.nad_rho_cutoff,
                       mask_power=self.nad_mask_power)
            self.lz.attach_nonadiabatic(omega_ha=0.0, **nad)
            res, history = self._run_once(), None
            self.lz.nad_omega = self._optical_peak(res) / HA
        elif self.nonadiabatic:
            res, history = self._self_consistent_omega()
        else:
            res, history = self._run_once(), None
        return self._finish(res, t0, history)

    def _run_once(self):
        """
        The recursion over every direction, and the sticks it gives.
        """
        lz = self.lz
        r = np.asarray(self.rho0.grid.r, dtype=float)
        npz = self.outfile + '.npz'
        raw, sticks, sticks_s = {}, {}, {}

        for d in self.direc:
            v0 = lz.dipole_vector(r[d])
            t1 = time.time()
            cs = None
            if self.d_block:
                q0 = (np.zeros(lz.n_d) if self.q0 == 'valence'
                      else np.where(np.arange(lz.n_d) % 3 == d, lz.mu_d, 0.0))
                alpha, beta, norm2, cs = lz.lanczos_sd(v0, q0, self.nsteps)
                raw['cs_{}'.format(d)] = cs
            else:
                alpha, beta, norm2 = lz.lanczos(v0, self.nsteps)
            raw['alpha_{}'.format(d)] = alpha
            raw['beta_{}'.format(d)] = beta
            raw['norm2_{}'.format(d)] = norm2
            # The recursion is the expensive part: get it on disk before
            # anything that can fail downstream (the tridiagonal solve can).
            if self.is_root:
                np.savez(npz, **raw)

            w, f = lz.sticks(alpha, beta, norm2)
            pk, _, _ = self.peak(w, f)
            sprint("  dir {}: {} steps in {:.0f} s, f-sum = {:.3f} of N={:.1f} "
                   "({:.1%}), peak = {:.3f} eV"
                   .format(d, len(alpha), time.time() - t1, 2 * norm2,
                           self.n_electrons, 2 * norm2 / self.n_electrons, pk))
            stop = getattr(lz, 'last_stop', None)
            if stop and stop['steps'] < stop['asked']:
                sprint("         stopped at {} of {} steps: {}"
                       .format(stop['steps'], stop['asked'], stop['why']))
            sticks[d] = (w, f)
            if cs is not None:
                ws, fs = lz.sticks_s(alpha, beta, cs)
                pks, _, _ = self.peak(ws, fs)
                sprint("         s-projected: f-sum = {:.3f} of N={:.1f}, "
                       "peak = {:.3f} eV  (d oscillators not radiating)"
                       .format(fs.sum(), self.n_electrons, pks))
                sticks_s[d] = (ws, fs)

        n_dir = len(self.direc)
        omega = np.concatenate([sticks[d][0] for d in self.direc])
        f = np.concatenate([sticks[d][1] for d in self.direc]) / n_dir
        peak_ev, e_grid, spectrum = self.peak(omega, f)
        sprint("")
        sprint("  ISOTROPIC peak = {:.3f} eV   f-sum = {:.3f} of N={:.1f}"
               .format(peak_ev, f.sum(), self.n_electrons))

        res = dict(raw=raw, omega=omega, f=f, peak_ev=peak_ev,
                   energy_ev=e_grid, spectrum=spectrum, omega_s=None,
                   f_s=None, spectrum_s=None, peak_s_ev=None)
        if sticks_s:
            omega_s = np.concatenate([sticks_s[d][0] for d in self.direc])
            f_s = np.concatenate([sticks_s[d][1] for d in self.direc]) / n_dir
            peak_s_ev, _, spectrum_s = self.peak(omega_s, f_s)
            sprint("  ISOTROPIC s-projected peak = {:.3f} eV   f-sum = {:.3f}"
                   .format(peak_s_ev, f_s.sum()))
            res.update(omega_s=omega_s, f_s=f_s, spectrum_s=spectrum_s,
                       peak_s_ev=peak_s_ev)
        return res

    # ------------------------------------------------------------------
    # the frequency-dependent kernel
    # ------------------------------------------------------------------
    def _usable(self, res):
        """
        Did this trial frequency give a spectrum with a peak in the window?

        The nonadiabatic term grows as omega^2 and can push M out of positive
        semi-definiteness, which shows up as the strength draining out of the
        window, or as a peak pinned against its edge. CasidaIterative watches
        for its pole going negative and halves the mixing; this is the same
        test on a spectrum rather than one eigenvalue.
        """
        lo, hi = self.window_ev
        inside = (res['omega'] * HA > lo) & (res['omega'] * HA < hi)
        if not inside.any() or res['f'][inside].sum() <= 0:
            return False
        pk = self._optical_peak(res)
        at_edge = pk <= lo + 1e-12 or pk >= hi - 1e-12
        return not at_edge

    @staticmethod
    def _optical_peak(res):
        """
        The peak the kernel should be evaluated at.

        With a d block the FULL sticks are dominated by the bare 4d
        oscillators at 6.8-10 eV, which are dark: the plasmon is what the
        s-projected sticks carry. Tracking the full peak made the
        self-consistency converge on the d band instead -- Ag4 iterated at
        6.53 eV while its plasmon sat at 3.30 eV.
        """
        return (res['peak_s_ev'] if res.get('peak_s_ev') is not None
                else res['peak_ev'])

    def _self_consistent_omega(self):
        """
        Iterate the trial frequency of f_P(omega) until the peak stops moving.

        M depends on the eigenvalue being solved for, so the fix is the one
        CasidaIterative uses: build the kernel at a trial omega, solve, take the
        pole, feed it back.  Converged means the peak agrees with the previous
        iteration AND with the frequency the kernel was built at; with mix = 1 those
        are one statement.  Every iteration is a full recursion.
        """
        lz = self.lz
        nad = dict(kf_cutoff=self.nad_kf_cutoff,
                   rho_cutoff=self.nad_rho_cutoff,
                   mask_power=self.nad_mask_power)
        history = []

        # Iteration 0 is the adiabatic run: it is the reference the shift is
        # quoted against, and the first trial frequency when none was given.
        sprint("")
        sprint("  nonadiabatic Pauli kernel ({}), self-consistent trial "
               "frequency".format(self.nonadiabatic))
        info = lz.attach_nonadiabatic(omega_ha=0.0, **nad)
        sprint("    k_F floored on {:.2%} of the grid, density mask off on "
               "{:.2%}".format(info['kf_floored_frac'], info['masked_frac']))
        sprint("  iteration 0 (adiabatic, omega = 0)")
        res = self._run_once()
        self.adiabatic_peak_ev = self._optical_peak(res)
        history.append((0, 0.0, self.adiabatic_peak_ev))

        guess = self.omega_guess_ev or self._optical_peak(res)
        guess_old, omega_new, omega_old = guess, self._optical_peak(res), None
        mix = self.nad_mix
        it = 0
        while it < self.nad_maxiter:
            it += 1
            while True:
                sprint("  iteration {} (kernel at omega = {:.4f} eV)"
                       .format(it, guess))
                lz.attach_nonadiabatic(omega_ha=guess / HA, **nad)
                if it == 1:
                    # M carries f_P(omega) now, and the recursion is only valid
                    # if it is still symmetric: the omega^2 kernel is a
                    # symmetric sandwich by construction, so this is the check
                    # that it was built that way.
                    self.self_test_nad = lz.self_test()
                    sprint("    self-test with f_P(omega): "
                           + "  ".join("{}={:.2e}".format(k, v) for k, v
                                       in self.self_test_nad.items()))
                trial = self._run_once()
                if self._usable(trial):
                    break
                mix *= 0.5
                if mix < 1.0e-3:
                    raise RuntimeError(
                        "the nonadiabatic kernel leaves no peak in the window "
                        "[{:.2f}, {:.2f}] eV even at mixing {:.1e}. The omega^2 "
                        "term grows without bound, so either the window is "
                        "wrong, or k_F/rho cutoffs are letting the kernel "
                        "diverge in the vacuum.".format(*self.window_ev, mix))
                guess = guess_old * (1.0 - mix) + omega_new * mix
                sprint("    no usable peak: mixing -> {:.3f}, retrying at "
                       "omega = {:.4f} eV".format(mix, guess))
            res = trial
            omega_old, omega_new = omega_new, self._optical_peak(res)
            history.append((it, guess, omega_new))
            done = (abs(omega_new - omega_old) < self.nad_tol_ev
                    and abs(omega_new - guess) < self.nad_tol_ev)
            guess_old = guess
            guess = guess_old * (1.0 - mix) + omega_new * mix
            if done:
                break
        else:
            sprint("  !! not self-consistent after {} iterations: the peak is "
                   "{:.4f} eV for a kernel built at {:.4f} eV"
                   .format(self.nad_maxiter, omega_new, guess_old))

        self.nad_iterations = it
        self.nad_converged = bool(it < self.nad_maxiter)
        self.nad_omega_ev = guess_old
        sprint("")
        sprint("  self-consistency: {} iterations, kernel at {:.4f} eV, "
               "peak {:.4f} eV".format(it, guess_old, omega_new))
        sprint("  {:>5}{:>14}{:>12}{:>10}".format('iter', 'kernel (eV)',
                                                  'peak (eV)', 'd (eV)'))
        for k, (i, g, pk) in enumerate(history):
            d = '' if k == 0 else '{:10.4f}'.format(pk - history[k - 1][2])
            sprint("  {:>5}{:>14}{:>12.4f}{}"
                   .format(i, '-' if k == 0 else '{:.4f}'.format(g), pk, d))
        sprint("  nonadiabatic shift: {:+.4f} eV on the adiabatic {:.4f} eV"
               .format(omega_new - self.adiabatic_peak_ev,
                       self.adiabatic_peak_ev))
        return res, history

    def _finish(self, res, t0, history=None):
        """
        Convergence table, transition density, output files.
        """
        r = np.asarray(self.rho0.grid.r, dtype=float)
        conv = self._convergence_table(res['raw'])
        extra = {}
        if self.tden:
            extra.update(self._transition_densities(r, res))
        elif self.nad_terms in ('full', 'imag') and self.nonadiabatic:
            # gamma comes out of the Ritz vector, which only the density pass
            # builds.  Rather than returning nothing when no density was
            # asked for, take the ONE extra O(n) pass for the peak mode and
            # write no files: the recursion is already paid for, so this is
            # the cheapest honest way to get the width.
            sprint("  nad_terms = {} with tden off: one extra Ritz pass for "
                   "the peak mode, to get the linewidth"
                   .format(self.nad_terms))
            self._transition_densities(r, res, targets_spec=[('peak', None)],
                                       write_files=False)
        if self.nad_terms in ('full', 'imag'):
            self._apply_nad_linewidth(res)

        meta = self._metadata(res['peak_ev'], res['peak_s_ev'], conv, extra)
        meta['f_sum'] = float(res['f'].sum())
        meta['nad_terms'] = self.nad_terms
        meta['nad_gamma_ev'] = self.nad_gamma_ev
        meta['gamma_total_ev'] = self.gamma_ev + (self.nad_gamma_ev or 0.0)
        # what a cost comparison needs, recorded with the run rather than
        # left to be dug out of a scheduler log that ages out
        meta['wall_s'] = float(time.time() - t0)
        meta['n_dir'] = len(self.direc)
        meta['workers'] = int(self.workers or 0)
        meta['npw'] = int(getattr(self.lz, 'npw', 0))
        meta['ntot'] = int(getattr(self.lz, 'ntot', 0))
        if history is not None:
            meta['nad_history'] = [[int(i), float(g), float(pk)]
                                   for i, g, pk in history]
        npz = self.outfile + '.npz'
        # the s-projected sticks go in too: with a d block they are the
        # plasmon, and every plot and comparison wants them, not the full
        # omega/f whose strength includes the dark d oscillators
        proj = {} if res.get('omega_s') is None else dict(
            omega_s=res['omega_s'], f_s=res['f_s'])
        if self.is_root:
            # a gathered field is None off root; nothing else in extra is
            keep = {k: v for k, v in extra.items() if v is not None}
            np.savez(npz, omega=res['omega'], f=res['f'],
                     metadata=json.dumps(meta), **proj, **keep,
                     **res['raw'])
            self._write_sticks(res['omega'], res['f'], meta)
            self._write_spectrum(res['energy_ev'], res['spectrum'],
                                 res['spectrum_s'], meta)
        sprint("  wrote {0}.dat, {0}_spectrum.dat, {0}.npz   [{1:.0f} s]"
               .format(self.outfile, time.time() - t0))

        # the returned dict is the npz, in memory: the spectrum, the
        # recursion coefficients and the transition densities
        self.results = dict(res, convergence=conv, metadata=meta,
                            **res['raw'], **extra)
        self.results.pop('raw', None)
        return self.results

    def _apply_nad_linewidth(self, res):
        """
        Turn the i*omega half of Eq. 63 into a width on the spectrum.

        The omega^2 terms are Hermitian and already went into M.  The i*omega terms
        are not, so adding them would break the Casida eigenproblem; they are taken
        instead as the mode's damping, gamma = |a|/2 with a = <x|A|x>/<x|x> * omega,
        and simply widen the Lorentzian.  Stick positions are untouched.
        """
        lw = next((e['linewidth'] for e in (self.tden_info or [])
                   if e.get('linewidth')), None)
        if lw is None:
            sprint("  nad_terms = {}: no linewidth available (the Ritz pass "
                   "produced none) -- the spectrum keeps gamma = {:.4f} eV"
                   .format(self.nad_terms, self.gamma_ev))
            return
        g = float(lw['gamma_ev'])
        self.nad_gamma_ev = g
        before = res['peak_ev']
        res['energy_ev'], res['spectrum'] = self.broaden(res['omega'],
                                                         res['f'])
        res['peak_ev'] = float(res['energy_ev'][int(np.argmax(res['spectrum']))])
        if res.get('omega_s') is not None:
            res['peak_s_ev'], _, res['spectrum_s'] = self.peak(res['omega_s'],
                                                               res['f_s'])
        sprint("  nad_terms = {}: linewidth {:.4f} eV from the i*omega "
               "terms, gamma {:.4f} -> {:.4f} eV (added, not in quadrature: "
               "Lorentzian widths add)"
               .format(self.nad_terms, g, self.gamma_ev, self.gamma_ev + g))
        sprint("            peak {:.4f} -> {:.4f} eV (the sticks did not move)"
               .format(before, res['peak_ev']))

    def _convergence_table(self, raw):
        return IO.convergence_table(self, raw)

    def _tden_axis(self):
        """
        The kick direction for the transition densities, as a unit vector.

        Nearest-eigenvalue selection is ambiguous the moment the bright mode is
        degenerate: a tetrahedral Ag20 splits its T2 plasmon by about 1 meV and
        argmin then picks a member by numerical noise -- which is what an offset of
        0.1-0.3 eV that more steps do not fix really means.  A kick along n couples
        only to the member polarised along n, so the direction selects.
        """
        if self.tden_axis is None:
            n = np.zeros(3)
            n[self.direc[0]] = 1.0
            return n
        n = np.asarray(self.tden_axis, dtype=float)
        if n.shape != (3,) or not np.any(n):
            raise ValueError("tden_axis must be a non-zero 3-vector, got {!r}"
                             .format(self.tden_axis))
        return n / np.linalg.norm(n)

    def _tden_kick(self, r, axis):
        """
        (v0, q0) for a kick along axis, matching what the spectrum used.
        """
        v0 = self.lz.dipole_vector(axis[0] * r[0] + axis[1] * r[1]
                                   + axis[2] * r[2])
        if not self.d_block:
            return v0, None
        if self.q0 == 'valence':
            return v0, np.zeros(self.lz.n_d)
        # the kick reaches each oscillator through its own Cartesian component
        comp = np.arange(self.lz.n_d) % 3
        return v0, self.lz.mu_d * axis[comp]

    def _tden_reuse(self, res, axis):
        """
        (alpha, beta, norm2, cs) from the spectrum, for a kick it already ran.

        norm2 and cs come along because the Ritz strengths need them, and they
        are length-independent: norm2 is <v,v>_D of the kick, cs[j] the s
        dipole's overlap with Lanczos vector j.
        """
        raw = res.get('raw') or {}
        # ANY direction the spectrum already ran, not just the first: a
        # tden_axis along y must reuse the y recursion, or it falls through
        # to a fresh one -- which, for a nonadiabatic run replayed outside
        # the self-consistency loop, would be the ADIABATIC operator and
        # would silently hand back the wrong density.
        for d0 in self.direc:
            unit = np.zeros(3)
            unit[d0] = 1.0
            if not np.allclose(axis, unit):
                continue
            keys = ['alpha_{}'.format(d0), 'beta_{}'.format(d0),
                    'norm2_{}'.format(d0)]
            if any(k not in raw for k in keys):
                continue
            self._tden_reused_dir = d0
            return (raw[keys[0]], raw[keys[1]], raw[keys[2]],
                    raw.get('cs_{}'.format(d0)))
        return None

    @property
    def _l0_bins(self):
        """
        Radial shell index of every grid point, about the density centroid.

        Built once and shared by the total, s and d parts, which keeps the
        projection LINEAR: a per-array centre would make project(s) +
        project(d) differ from project(s + d).
        """
        if self._l0_idx is None:
            r = np.asarray(self.rho0.grid.r, dtype=float)
            rho = np.asarray(self.rho0, dtype=float)
            lat = np.diag(np.asarray(self.rho0.grid.lattice, dtype=float))
            tot = self._gsum(rho.sum())
            c = [self._gsum((r[i] * rho).sum()) / tot for i in range(3)]
            d2 = 0.0
            for i in range(3):
                di = (r[i] - c[i] + lat[i] / 2) % lat[i] - lat[i] / 2
                d2 = d2 + di * di
            rad = np.sqrt(d2)
            edges = np.linspace(0.0, float(lat.min()) / 2, self.tden_l0_bins + 1)
            self._l0_idx = np.clip(np.digitize(rad, edges) - 1, 0,
                                   self.tden_l0_bins - 1)
        return self._l0_idx

    def _project_l0(self, a):
        """
        Remove the shell-wise angular mean of a transition density.

        Off by default, and measured: on the corrected Ag20T densities the monopole
        is already 1e-15, the shell-wise leak 0.33% of |drho|, and removing it moves
        the dipole by 0.02%.  It does subtract a piecewise-constant function of r
        whose 1.2e-6 a.u. steps show up as concentric rings in the figures.  The
        2.6% that motivated it was measured on the wrong amplitude.
        """
        if not self.tden_project_l0:
            return np.asarray(a, dtype=float)
        idx = self._l0_bins
        out = np.array(a, dtype=float)
        n = self.tden_l0_bins
        flat = idx.ravel()
        cnt = np.bincount(flat, minlength=n)
        tot = np.bincount(flat, weights=out.ravel(), minlength=n)
        # a shell is a sphere and a slab cuts through it, so neither count
        # nor sum is complete on one rank
        mp = self._red_mp
        if mp is not None:
            cnt = np.asarray(mp.vsum(cnt))
            tot = np.asarray(mp.vsum(tot))
        mean = np.where(cnt > 20, tot / np.maximum(cnt, 1), 0.0)
        return out - mean[idx]

    def _dipole(self, drho):
        """
        (D_x, D_y, D_z) = integral r drho, in a.u.
        """
        r = np.asarray(self.rho0.grid.r, dtype=float)
        dV = self.rho0.grid.dV
        return np.array([self._gsum((r[i] * drho).sum()) * dV
                         for i in range(3)])

    @property
    def _tden_window_ev(self):
        """
        Half-width of the feature around a target: +-5 gamma.

        One width for two jobs -- summing f over the feature for the plot
        scale, and choosing the strongest member inside it for `peak` -- so the
        reported f and the mode it belongs to always refer to the same window.
        """
        return 5.0 * self.gamma_ev

    def _tden_strength(self, res, omega_ev):
        """
        (sum f over the feature, the window used): the normalisation.

        A saved density is RAW, so a plot scales it by sqrt(f / 2 omega) / |D|.  Two
        traps: the recursion duplicates converged Ritz values and emits near-zero
        ghosts beside them, so f must be summed over the FEATURE rather than taken
        from one stick; and the window must be centred on the DENSITY's own mode,
        not the spectrum maximum, which at small kernel_scale can sit elsewhere.
        """
        omega, f = res['omega'], res['f']
        if res.get('omega_s') is not None:
            omega, f = res['omega_s'], res['f_s']      # the plasmon, not the d band
        half = self._tden_window_ev
        inside = np.abs(np.asarray(omega) * HA - omega_ev) <= half
        return float(np.asarray(f)[inside].sum()), half

    def _transition_densities(self, r, res, targets_spec=None,
                              write_files=True):
        """
        The transition densities asked for, from one recursion.

        `peak` means the peak of the S-PROJECTED spectrum when there is one: with a
        d block the full sticks peak on the d band at 6.8-10 eV while the plasmon is
        what omega_s/f_s carry.  It then takes the strongest Ritz mode within +-5
        gamma; a typed frequency takes the nearest.  tden_deg_tol mixes the
        degenerate pairs, so a multiplet gives the member the kick drives.
        """
        lz = self.lz
        axis = self._tden_axis()
        v0, q0 = self._tden_kick(r, axis)
        nst = min(self.tden_steps, self.nsteps)
        peak_ev = res['peak_s_ev'] if res.get('peak_s_ev') is not None \
            else res['peak_ev']
        tden = self.tden if targets_spec is None else targets_spec
        targets = [(label, peak_ev if w is None else w)
                   for label, w in tden]
        w2 = [(w / HA) ** 2 for _, w in targets]
        # `peak` means the plasmon, and under a broadened peak that is the
        # STRONGEST mode of the feature, not the one nearest the maximum: a
        # degenerate multiplet straddles its own peak, so argmin lands on
        # whichever member happens to sit closest.  A frequency someone typed
        # keeps nearest -- that is what asking for a frequency means.
        windows_ev = [self._tden_window_ev if w is None else None
                      for _, w in tden]
        windows = [None if h is None else h / HA for h in windows_ev]
        # the degeneracy tolerance is a property of the MODE, not of the
        # feature: it has to be far below the +-5 gamma the selection uses
        # (a few meV against a few hundred) or the mix would reach across the
        # peak and average unrelated modes into the density
        deg_tol = self.tden_deg_tol_ev / HA
        coupled = self.d_block
        sprint("  transition densities: {} mode(s), {} method, {} steps, kick "
               "along [{:.3f} {:.3f} {:.3f}]{}"
               .format(len(targets), self.tden_method, nst, *axis,
                       ", coupled s+d" if coupled else ""))

        if self.tden_method == 'reorth':
            sprint("    reorthogonalised: O(n^2), ~{:.1f} GB of stored basis"
                   .format(nst * lz.ntot * 8 / 2 ** 30))
            if coupled:
                got = lz.ritz_densities_reorth_sd(v0, q0, nst, w2, windows,
                                                  deg_tol_ha=deg_tol,
                                                  axis=axis)
            else:
                got = [(d, d, None, w, o, rule, fn, mix)
                       for d, w, o, rule, fn, mix
                       in lz.ritz_densities_reorth(v0, nst, w2, windows,
                                                   deg_tol_ha=deg_tol,
                                                   axis=axis)]
        else:
            # The Ritz coefficients need alpha/beta for this kick. Along a
            # direction the spectrum already ran, they are the ones it
            # produced: the coefficients of step j do not depend on how many
            # steps follow, so alpha[:nst] IS the nst-step recursion. That
            # makes the default path one extra O(n) pass rather than two.
            reused = self._tden_reuse(res, axis)
            if reused is not None:
                alpha, beta, norm2, cs = reused
                sprint("    coefficients reused from the direction {} "
                       "recursion".format(getattr(self, '_tden_reused_dir',
                                                  self.direc[0])))
            elif coupled:
                alpha, beta, norm2, cs = lz.lanczos_sd(v0, q0, nst)
            else:
                alpha, beta, norm2 = lz.lanczos(v0, nst)
                cs = None
            k = min(len(alpha), nst)
            vals, vecs = lz.tridiag_eig(alpha[:k], beta[:k - 1], full=True)
            # every member of every cluster becomes a column of C and so rides
            # along in the ONE extra pass; `groups` says which columns belong
            # to which target, and the pass hands back one aligned density per
            # group.  With the tolerance at 0 a group is one column and this
            # is the single Ritz vector it always was.
            cols, groups, omegas, chosen = [], [], [], []
            for target, win in zip(w2, windows):
                n, rule, fn, members = lz.select_ritz(
                    vals, vecs, target, window_ha=win, norm2=norm2, cs=cs,
                    deg_tol_ha=deg_tol)
                groups.append(list(range(len(cols), len(cols) + len(members))))
                cols.extend(vecs[:, m] for m in members)
                omegas.append(float(np.sqrt(max(vals[n], 0.0))))
                chosen.append((rule, fn, members))
            C = np.stack(cols, axis=1)
            if coupled:
                dens = lz.ritz_density_sd(v0, q0, k, C, align=axis,
                                          groups=groups)
            else:
                dens = [((d, d, None), mix) for d, mix
                        in lz.ritz_density(v0, k, C, align=axis,
                                           groups=groups)]
            got = []
            for ((a, b, c), mix), w, t, (rule, fn, members) \
                    in zip(dens, omegas, w2, chosen):
                if mix['aligned']:
                    w2_mix, fn = lz.mix_ritz_pair(vals, vecs, members,
                                                  mix['weights'],
                                                  norm2=norm2, cs=cs)
                    w = float(np.sqrt(max(w2_mix, 0.0)))
                got.append((a, b, c, w, abs(w - np.sqrt(t)), rule, fn, mix))

        extra, info = {}, []
        dV = self.rho0.grid.dV
        for i, ((label, w_req),
                (tot, s_part, d_part, w_ha, _, rule, f_mode, mix)) \
                in enumerate(zip(targets, got)):
            w_ev = w_ha * HA
            win_ev = windows_ev[i]
            if rule == 'strongest':
                how = "strongest within +-{:.2f} eV".format(win_ev)
            elif win_ev is not None:
                how = ("nearest eigenvalue: nothing within +-{:.2f} eV"
                       .format(win_ev))
            else:
                how = "nearest eigenvalue, as asked for a frequency"
            if mix is not None and mix['aligned']:
                how += (", then aligned over {} degenerate members within "
                        "+-{:.1f} meV".format(mix['members'],
                                              self.tden_deg_tol_ev * 1.0e3))
            off = abs(w_ev - w_req)
            # collective, so every rank calls it and only root keeps it
            extra['tden_{}'.format(i)] = self._gather_field(tot)
            files = {} if not write_files else {'total': self._write_field(
                '{}_tden_{}.xsf'.format(self.outfile, label), tot)}
            if d_part is not None:
                extra['tden_{}_s'.format(i)] = self._gather_field(s_part)
                extra['tden_{}_d'.format(i)] = self._gather_field(d_part)
                if write_files:
                    files['s'] = self._write_field(
                        '{}_tden_{}_s.xsf'.format(self.outfile, label), s_part)
                    files['d'] = self._write_field(
                        '{}_tden_{}_d.xsf'.format(self.outfile, label), d_part)

            # the i*omega terms of Eq. 63, as a width rather than a shift
            lw = None
            if self.nad_terms in ('full', 'imag'):
                got_lw = getattr(self.lz, 'last_linewidths', None)
                if got_lw and i < len(got_lw):
                    lw = got_lw[i]
                    sprint("              linewidth from the i*omega terms: "
                           "{:.4f} eV (HWHM), {:.1%} of the mode"
                           .format(lw['gamma_ev'], lw['ratio'] or 0.0))
            dip = self._dipole(tot)
            norm = np.linalg.norm(dip)
            cos = float(abs(dip @ axis) / norm) if norm > 0 else 0.0
            f_sum, half = self._tden_strength(res, w_ev)
            # The scale is the MODE's own strength, per direction. f_sum is
            # every direction's sticks concatenated and divided by n_dir, so
            # it equals the mode's f only for an isotropic multiplet -- true
            # at large lambda, false where the manifold is reducible.
            f_scale = float(f_mode) if f_mode else f_sum
            scale = (float(np.sqrt(f_scale / (2.0 * max(w_ha, 1e-30))) / norm)
                     if norm > 0 and f_scale > 0 else None)
            entry = dict(index=i, label=label, npz_key='tden_{}'.format(i),
                         requested_ev=float(w_req), omega_ev=float(w_ev),
                         offset_ev=float(off), method=self.tden_method,
                         rule=rule, rule_explained=how,
                         rule_window_ev=(None if win_ev is None
                                         else float(win_ev)),
                         f_mode=(None if f_mode is None else float(f_mode)),
                         f_mode_s_projected=bool(coupled),
                         axis=[float(x) for x in axis],
                         dipole_au=[float(x) for x in dip],
                         cos_with_axis=cos,
                         deg_tol_ev=(float(self.tden_deg_tol_ev)
                                     if self.tden_deg_tol_ev > 0 else None),
                         deg_members=(None if mix is None
                                      else int(mix['members'])),
                         deg_aligned=bool(mix is not None and mix['aligned']),
                         deg_weights=(None if mix is None
                                      else list(mix['weights'])),
                         # the |cos| of the pair select_ritz chose, i.e. what
                         # the density would have been without the mix
                         cos_single=(None if mix is None
                                     else float(mix['cos_single'])),
                         charge=self._gsum(tot.sum()) * dV,
                         f_in_window=f_sum, f_window_half_ev=float(half),
                         f_scale=float(f_scale), l0_projected=bool(
                             self.tden_project_l0),
                         linewidth=(None if lw is None else lw),
                         plot_scale=scale, files=files, steps=int(nst))
            sprint("    {:>8}: asked {:.4f} eV, got {:.4f} eV (off by {:.4f}), "
                   "|cos| with the kick = {:.3f}"
                   .format(label, w_req, w_ev, off, cos))
            sprint("              mode chosen by {}{}"
                   .format(how, "" if f_mode is None else
                           ", {}f of the mode = {:.4f}"
                           .format("s-projected " if coupled else "", f_mode)))
            if mix is not None and mix['aligned']:
                sprint("              aligned over {} members: |cos| {:.3f} "
                       "-> {:.3f}, weights [{}]"
                       .format(mix['members'], mix['cos_single'], mix['cos'],
                               " ".join("{:+.4f}".format(x)
                                        for x in mix['weights'])))
            sprint("              dipole [{:.3f} {:.3f} {:.3f}] a.u., charge "
                   "{:+.2e}, f in +-{:.2f} eV = {:.3f}{}"
                   .format(*dip, entry['charge'], half, f_sum,
                           ", scale by {:.4g} to match it".format(scale)
                           if scale else ""))
            if d_part is not None:
                w_s = self._gsum(np.abs(s_part).sum()) * dV
                w_d = self._gsum(np.abs(d_part).sum()) * dV
                dip_d = float(self._dipole(d_part) @ axis)
                entry.update(weight_s=w_s, weight_d=w_d,
                             dipole_d_au=dip_d,
                             d_fraction=w_d / max(w_s + w_d, 1e-30))
                sprint("              s part {:.4f} e, d part {:.4f} e "
                       "({:.1%} of |drho|), d dipole {:+.4f} a.u."
                       .format(w_s, w_d, entry['d_fraction'], dip_d))
            if rule == 'strongest' and off > 0.05:
                sprint("    -- {:.3f} eV from the peak, deliberately: the "
                       "strongest mode of the feature, which is what a "
                       "multiplet straddling its own peak looks like."
                       .format(off))
            elif off > 0.05:
                sprint("    !! {:.3f} eV off what was asked for. With a "
                       "symmetric cluster suspect a DEGENERATE mode first -- "
                       "kick along the axis you want (tden_axis) rather than "
                       "hunting the energy; otherwise raise tden_steps (now "
                       "{}).".format(off, nst))
            if cos < 0.9:
                sprint("    !! the density's dipole is {:.0f} degrees off the "
                       "kick axis: it is not the mode that kick drives"
                       .format(np.degrees(np.arccos(min(cos, 1.0)))))
            info.append(entry)
        extra['tden_omega_ev'] = np.array([d['omega_ev'] for d in info])
        extra['tden_requested_ev'] = np.array([d['requested_ev'] for d in info])
        extra['tden_f_mode'] = np.array(
            [np.nan if d['f_mode'] is None else d['f_mode'] for d in info])
        self.tden_info = info
        return extra

    def _write_field(self, path, data):
        return IO.write_field(self, path, data)

    def _metadata(self, peak_ev, peak_s_ev, conv, extra):
        return IO.metadata(self, peak_ev, peak_s_ev, conv, extra)

    def _header_lines(self, meta):
        return IO.header_lines(self, meta)

    def _write_sticks(self, omega_ha, f, meta):
        return IO.write_sticks(self, omega_ha, f, meta)

    def _write_spectrum(self, e, s, s_valence, meta):
        return IO.write_spectrum(self, e, s, s_valence, meta)

    @classmethod
    def from_config(cls, config, rho0, ions=None, functionals=None):
        """
        Build from a DFTpy config. Entry point of ``task = Lanczos``.

        Energies in ``[LANCZOS]`` are in eV, as everywhere else in an input
        file; the class itself takes the cutoff in Hartree, like OFLanczos.
        """
        c = config['LANCZOS']
        ev2ha = ENERGY_CONV['eV']['Hartree']
        ecut_ev = float(c['ecut'])
        if ecut_ev < 20.0:
            raise ValueError(
                "[LANCZOS] ecut = {} is in eV, like [GRID] ecut, and {} eV is "
                "no basis at all. 10 Ha is 272.11 eV.".format(ecut_ev, ecut_ev))
        route = ROUTE_ALIASES.get(str(c['route']).lower(), str(c['route']))
        kedf_nl = None
        if route == 'nonlocal' and config.get('KEDF2'):
            k2 = dict(config['KEDF2'])
            k2.pop('active', None)
            name = k2.pop('kedf', None)
            if name:
                if not k2.get('x', 1.0):
                    # [KEDF2] defaults x to 0 (it was added as an additive
                    # correction for real-time runs), while this route needs
                    # the WHOLE functional the density was converged with.
                    sprint("WARNING: [KEDF2] x = {} switches the TF part of "
                           "the nonlocal KEDF off, so the frozen correction is "
                           "v_nl - v_TF with no TF in v_nl. Set x = 1 (and "
                           "y = 0, the Pauli convention) unless you mean it."
                           .format(k2.get('x')))
                kedf_nl = Functional(type='KEDF', name=name, **k2)
        window = c['window']
        na = config.get('NONADIABATIC') or {}
        cell = config.get('CELL') or {}
        dens = config.get('DENSITY') or {}
        # where the density came from, so a spectrum can be traced back to it
        # without the input file
        prov = dict(densityini=dens.get('densityini'),
                    densityfile=dens.get('densityfile'),
                    cellfile=(os.path.join((config.get('PATH') or {})
                                           .get('cellpath', ''),
                                           cell['cellfile'])
                              if cell.get('cellfile') else None))
        return cls(
            rho0, functionals, ions=ions, route=route, kedf_nl=kedf_nl,
            nsteps=c['nsteps'], ecut=ecut_ev * ev2ha, direc=c['direc'],
            psi0=c['psi0'], kernel_scale=c['kernel_scale'],
            gamma_ev=c['gamma'], window_ev=(window[0], window[-1]),
            nomega=c['nomega'], workers=c['workers'], vac_rho=c['vac_rho'],
            vcap_ev=c['vcap'], tail=c['tail'], tden=c['tden'],
            tden_method=c['tden_method'], tden_axis=c['tden_axis'],
            tden_deg_tol_ev=c['tden_deg_tol'],
            tden_project_l0=c['tden_project_l0'], nad_terms=c['nad_terms'],
            tden_steps=c['tden_steps'], d_block=c['d_block'],
            cut_bohr=c['cut_bohr'], u_eff_ev=c['u_eff'],
            d_source=c['d_source'], d_poles=c['d_poles'],
            d_pole_set=c['d_pole_set'], q0=c['q0'], upf=c['upf'],
            nonadiabatic=c['nonadiabatic'], omega_guess_ev=c['omega_guess'],
            nad_maxiter=c['nad_maxiter'], nad_tol_ev=c['nad_tol'],
            nad_mix=c['nad_mix'],
            # the k_F floor and the density mask are the same quantities the
            # real-time nonadiabatic potentials use, so they stay in their own
            # section rather than being duplicated here
            nad_kf_cutoff=na.get('cutoff', 1.0e-2),
            nad_rho_cutoff=na.get('rho_cutoff', 1.0e-3),
            nad_mask_power=na.get('k', 2), provenance=prov,
            outfile=config['TD']['outfile'])
