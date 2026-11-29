"""
Real-time OF-TDDFT driver for the inelastic dynamic structure factor (linear response).

Applies a scalar perturbation through ExternalPotential.v_ext,
V_ext(r, t) = v0 * g(t) * 2 cos(q·r), with a narrow Gaussian g(t).
Static ions are a PSEUDO functional (LocalPseudo) already in the total functional.
The driving q is the reciprocal mesh vector closest to
``dsf_q_target[dsf_drive_q_index]`` (default index 0).
White Eq. (3) readouts ``2 Re(δρ̃(G)+δρ̃(−G))`` at mesh ``G`` per shell are recorded
for each target q; after the run,
:root saves plain-text DSF files (``dsf_delta_rho_out``, ``dsf_im_chi_out``,
``dsf_S_out``, ``dsf.meta.json``) or legacy ``dsf_output`` ``.npz``.

Definitions follow A. J. White, *Electron. Struct.* 7, 014001 (2025).
"""

from __future__ import annotations

import numpy as np

from dftpy.field import DirectField
from dftpy.mpi import mp
from dftpy.td.orbital_potential import PotentialWithoutVW
from dftpy.td.projectile import ExternalPotential
from dftpy.td.dsf_utils import (
    build_shell_masks,
    compute_dsf_spectra_from_delta_rho,
    cos_q_r,
    delta_rho_cosine,
    drive_mode_from_meta,
    drive_q_cart_from_target,
    DSF_FFT_TIME_DAMP_DEFAULT,
    gaussian_impulse,
    save_dsf_npz,
    save_dsf_text,
    build_eq3_fft_index_pairs_from_targets,
    delta_rho_eq3_fft_series,
    dsf_serial_planning_grid,
    eq3_fft_indices_for_q_target,
    shell_mask_point_count,
    shell_average_delta_rho_fft,
    list_shell_g_points,
    fft_coeffs_at_indices,
    perturbation_coupling_fft,
    write_dsf_delta_rho_row,
    write_dsf_delta_rho_title,
)
from dftpy.td.real_time_runner import RealTimeRunner

__all__ = ["DSFRunner"]


class DSFRunner(RealTimeRunner):
    """
    Extend :class:`RealTimeRunner` with a cos(q·r) impulse potential and DSF recording.

    Extra ``config["TD"]`` keys
    ----------------------------
    dsf_active : bool, optional
        Default True. If False, only zero kick is applied (no useful DSF).
    dsf_q_target : list of float, optional
        Target |q| values (1/bohr); one spectrum per entry.
    dsf_q_half_width : float, optional
        Half-width for binning |G| around each target (default 0.05).
    dsf_v0 : float, optional
        Perturbation amplitude in Hartree (default 1e-4).
    dsf_tw : float, optional
        Gaussian width for g(t) in atomic units of time (default 0.2).
    dsf_t0 : float, optional
        Center of g(t) (default 0.0).
    dsf_temperature : float, optional
        Electronic temperature T (Ha) for S(omega) (default ~0.002 Hartree).
    dsf_output : str, optional
        Legacy ``.npz`` path. Default text outputs use ``dsf_*_out`` filenames.
    dsf_delta_rho_out, dsf_im_chi_out, dsf_S_out, dsf_meta : str, optional
        Plain-text output paths (streamed ``dsf_delta_rho_out`` during propagation).
    dsf_drive_q_index : int, optional
        Index into ``dsf_q_target`` for choosing the **driving** wavevector (nearest
        mesh :math:`|\\mathbf G|` to ``dsf_q_target[dsf_drive_q_index]``). Default ``0``
        uses the first entry (e.g. :math:`q\\sim 1\,\mathrm{\\AA}^{-1}` when that is
        listed first).
    """

    def __init__(self, rho0, config, functionals):
        td = config.setdefault("TD", config.get("TD", {}))
        self._dsf_active = td.get("dsf_active", True)
        self._dsf_output = td.get("dsf_output", "")
        self._dsf_delta_rho_out = td.get("dsf_delta_rho_out", "dsf_delta_rho_out")
        self._dsf_im_chi_out = td.get("dsf_im_chi_out", "dsf_im_chi_out")
        self._dsf_S_out = td.get("dsf_S_out", "dsf_S_out")
        self._dsf_meta_path = td.get("dsf_meta", "dsf.meta.json")
        self._dsf_use_npz = bool(
            self._dsf_output and str(self._dsf_output).endswith(".npz")
        )
        self._dsf_format = str(td.get("dsf_format", "text")).strip().lower()
        self._dsf_binary = str(td.get("dsf_binary", "dsf"))
        self._dsf_dr_file = None
        self._dsf_temperature = float(td.get("dsf_temperature", 0.002))
        self._dsf_v0 = float(td.get("dsf_v0", 1e-3))
        self._dsf_tw = float(td.get("dsf_tw", 0.2))
        self._dsf_t0 = float(td.get("dsf_t0", 0.0))
        _gamma = td.get("dsf_fft_time_gamma")
        if _gamma is None:
            self._dsf_fft_time_gamma: float | None = float(DSF_FFT_TIME_DAMP_DEFAULT)
        elif float(_gamma) <= 0.0:
            self._dsf_fft_time_gamma = None
        else:
            self._dsf_fft_time_gamma = float(_gamma)
        self._dsf_q_targets = np.asarray(td.get("dsf_q_target", [1.0]), dtype=np.float64)
        _hw = td.get("dsf_q_half_width", 0.05)
        if isinstance(_hw, (list, tuple, np.ndarray)):
            self._dsf_q_half_width = [float(x) for x in _hw]
        else:
            self._dsf_q_half_width = float(_hw)
        self._dsf_drive_q_index = int(td.get("dsf_drive_q_index", 0))

        rg = rho0.grid.get_reciprocal()
        n_t = int(self._dsf_q_targets.size)
        if n_t == 0:
            raise ValueError("dsf_q_target must list at least one |q| (1/bohr).")
        drive_i = int(self._dsf_drive_q_index)
        if drive_i < 0 or drive_i >= n_t:
            raise IndexError(
                f"dsf_drive_q_index={drive_i} out of range for dsf_q_target length {n_t}."
            )
        q_tgt = float(self._dsf_q_targets[drive_i])
        drive_axis = str(td.get("dsf_drive_axis", "z"))
        self._perturbation_mode = str(td.get("dsf_perturbation", "cos")).strip().lower()
        if self._perturbation_mode not in ("cos", "kick", "dipole"):
            raise ValueError(
                "dsf_perturbation must be 'cos', 'kick' (phase impulse), "
                f"or 'dipole' (explicit δV(t)), got {self._perturbation_mode!r}"
            )
        if self._perturbation_mode == "cos" and self._dsf_v0 > 0.01:
            import warnings

            warnings.warn(
                f"dsf_v0={self._dsf_v0:g} Ha is large for linear-response DSF; "
                "use ~1e-3 Ha (TFvW) or ~1e-4 Ha (JP1). |q| belongs in cos(q·r), not v0.",
                UserWarning,
                stacklevel=2,
            )

        self._q_drive_cart = drive_q_cart_from_target(
            rho0.grid, q_tgt, axis=drive_axis
        )
        # White (2025): real scalar drive uses 2 cos(q·r) for ±q degeneracy.
        self._cos_qr = 2.0 * cos_q_r(rho0.grid, self._q_drive_cart)

        # Ions are the PSEUDO entry already on the total functional.
        # ExternalPotential is reserved for the time-dependent drive (v_ext only).
        if getattr(functionals, "v_static", None) is not None:
            raise ValueError(
                "Static ions must be a PSEUDO functional (LocalPseudo) inside "
                "the total functional. ExternalPotential is only the drive."
            )
        built = getattr(functionals, "_tf", functionals)
        # −½∇² in the propagator is the von Weizsäcker operator. Drop v_vW
        # from the scalar potential and use the unsmeared Laplacian, the same
        # operator as the ground-state functional.
        built = PotentialWithoutVW(built)
        self._dipole_k = 0.0
        self._dipole_coord = None
        self._drive_v = None
        if self._perturbation_mode in ("cos", "dipole"):
            self._drive_v = DirectField(
                grid=rho0.grid,
                rank=1,
                griddata_3d=np.zeros(rho0.grid.nr, dtype=np.float64),
                cplx=False,
            )
            self.functionals = ExternalPotential(built)
            self.functionals.v_ext = self._drive_v
            td["strength"] = 0.0
            if self._perturbation_mode == "dipole":
                # Same kick as initial_kick: ∫ δV dt = -k z, applied on the first step only.
                kick_k = float(td.get("dsf_kick_k", td.get("strength", 1.0e-3)))
                direc = int(td.get("direc", 2))
                self._dipole_k = kick_k
                self._dipole_coord = np.array(rho0.grid.r[direc], copy=True)
        else:
            # Phase impulse exp(i V_0 G·r). Do not also apply initial_kick(k).
            self.functionals = built
            td["strength"] = 0.0

        super().__init__(rho0, config, self.functionals)
        self.propagator.hamiltonian.kinetic_sigma = 0.0

        self._shell_masks, q_eff_init = build_shell_masks(
            rg,
            list(self._dsf_q_targets),
            self._dsf_q_half_width,
            use_mask=True,
        )
        gmp = rho0.grid.mp
        self._npy_q_carts = [
            drive_q_cart_from_target(rho0.grid, float(qt), axis=drive_axis)
            for qt in self._dsf_q_targets
        ]
        if self._dsf_format != "npy":
            for i, qt in enumerate(self._dsf_q_targets):
                if shell_mask_point_count(self._shell_masks[i], mp=gmp) == 0:
                    raise ValueError(
                        f"DSF shell {i} is empty for |q| target {float(qt):.6g} 1/bohr; "
                        "snap targets to FFT |G| (DSF_SNAP_Q_TO_GRID) or widen DSF_Q_HALF_WIDTH."
                    )
        self._drive_axis = drive_axis
        self._dsf_observable = str(td.get("dsf_observable", "white_eq3")).strip().lower()
        observable_axis = str(td.get("dsf_observable_axis", "mesh")).strip().lower()
        self._observable_axis = observable_axis
        obs_axis = drive_axis if self._dsf_observable == "shell_fft" else observable_axis
        plan_grid = dsf_serial_planning_grid(rho0.grid)
        self._q_carts, self._eq3_fft_pairs = build_eq3_fft_index_pairs_from_targets(
            plan_grid, self._dsf_q_targets.tolist(), axis=obs_axis
        )
        _, self._drive_fft_plus, self._drive_fft_minus = eq3_fft_indices_for_q_target(
            plan_grid,
            float(self._dsf_q_targets[self._dsf_drive_q_index]),
            axis=drive_axis,
        )
        self._perturbation_coupling = perturbation_coupling_fft(
            rho0.grid, self._drive_fft_plus, self._drive_fft_minus
        )
        # Legacy shell-FFT denominator (``dsf_observable=shell_fft`` only).
        cf = self._cos_qr.fft()
        self._cos_fft_coefs = shell_average_delta_rho_fft(cf, self._shell_masks)

        self._g_series = None
        self._delta_rho_shell_series = None
        self._raw_g_points: list[dict] = []
        self._raw_g_index = np.zeros((0, 3), dtype=int)
        if self._dsf_observable == "raw_fft_g":
            # Full |G| star (both G and -G), not the FFT half-sphere mask.
            self._raw_g_points = list_shell_g_points(
                plan_grid.get_reciprocal(),
                self._dsf_q_targets.tolist(),
                self._dsf_q_half_width,
                use_mask=False,
            )
            if not self._raw_g_points:
                raise ValueError(
                    "raw_fft_g: no reciprocal-mesh G points in the requested |q| shells."
                )
            self._raw_g_index = np.asarray(
                [[p["gi"], p["gj"], p["gk"]] for p in self._raw_g_points],
                dtype=int,
            )
            if mp.is_root:
                import json
                from pathlib import Path

                cat = {
                    "quantity": "FT[rho-rho_0](G)",
                    "note": (
                        "Each column of dsf_delta_rho_out is the raw DFTpy FFT "
                        "coefficient at one mesh G. Not a White 2 cos projection "
                        "and not a shell average. Full |G| star (G and -G)."
                    ),
                    "n_points": len(self._raw_g_points),
                    "G_drive": [float(x) for x in np.asarray(self._q_drive_cart).reshape(3)],
                    "V_0": float(self._dsf_v0),
                    "points": self._raw_g_points,
                }
                Path("dsf_g_points.json").write_text(json.dumps(cat, indent=2))
                print(
                    f"  DSF raw FFT[rho-rho_0] at {len(self._raw_g_points)} G points "
                    f"across {len(self._dsf_q_targets)} |q| shells -> dsf_delta_rho_out",
                    flush=True,
                )

        if self._dsf_active:
            self.attach(self._dsf_record, before_log=True)
            # Fire once when nsteps == max_steps (see Dynamics.call_observers).
            self.attach(self._dsf_finalize, interval=-self.max_steps, before_log=False)

    @classmethod
    def from_config(cls, config, rho0, functionals):
        """Build the White cos drive from ``[DSF]`` and write raw ``.npy`` files."""
        from dftpy.constants import ENERGY_CONV

        td = config.setdefault("TD", {})
        dsf = config.get("DSF") or {}
        q = dsf.get("q", None)
        if q is not None:
            td["dsf_q_target"] = [float(x) for x in np.atleast_1d(q)]
        for src, dst in (("v0", "dsf_v0"), ("tw", "dsf_tw"), ("t0", "dsf_t0")):
            if dsf.get(src) is not None:
                td[dst] = float(dsf[src])
        if dsf.get("temperature") is not None:
            td["dsf_temperature"] = (
                float(dsf["temperature"]) * ENERGY_CONV["eV"]["Hartree"]
            )
        td["dsf_perturbation"] = "cos"
        td["dsf_observable"] = "white_eq3"
        td["dsf_drive_axis"] = "z"
        td["dsf_active"] = True
        td["dsf_format"] = "npy"
        td["strength"] = 0.0
        stem = str(dsf.get("outfile") or "dsf")
        if stem.endswith(".npy"):
            stem = stem[:-4]
        td["dsf_binary"] = stem
        return cls(rho0, config, functionals)

    def apply_initial_field(self):
        """Ground-state orbitals, then the phase impulse exp(i V_0 G·r) for kick."""
        self.psi = np.sqrt(self.rho0) + 0.0j
        self.psi.cplx = True
        if self._perturbation_mode != "kick":
            return
        g = np.asarray(self._q_drive_cart, dtype=np.float64).reshape(3)
        r = self.rho0.grid.r
        g_dot_r = (
            g[0] * np.asarray(r[0])
            + g[1] * np.asarray(r[1])
            + g[2] * np.asarray(r[2])
        )
        self.psi *= np.exp(1j * float(self._dsf_v0) * g_dot_r)
        self.psi.cplx = True

    def _ensure_series(self):
        if self._g_series is not None:
            return
        n = self.max_steps + 1
        times = np.arange(n, dtype=np.float64) * self.int_t
        self._g_series = gaussian_impulse(times, self._dsf_tw, self._dsf_t0, normalize=True)
        if self._dsf_format == "npy":
            n_sh = len(self._npy_q_carts)
        elif self._dsf_observable == "raw_fft_g":
            n_sh = len(self._raw_g_points)
        else:
            n_sh = len(self._shell_masks)
        self._delta_rho_shell_series = np.zeros((n, n_sh), dtype=np.complex128)

    def _perturbation_scale_at(self, t: float) -> float:
        return float(
            gaussian_impulse(np.array([t]), self._dsf_tw, self._dsf_t0, normalize=True)[0]
        )

    def _apply_perturbation_potential(self, t: float):
        g = self._perturbation_scale_at(t)
        np.copyto(np.asarray(self._drive_v), np.asarray(self._cos_qr) * (self._dsf_v0 * g))

    def _apply_dipole_delta(self, istep: int):
        """One-step δV = -(k/Δt) z so ∫δV dt = -k z, matching the phase impulse."""
        v = np.asarray(self._drive_v)
        if int(istep) == 0:
            np.copyto(v, -self._dipole_k * self._dipole_coord / float(self.int_t))
        else:
            v.fill(0.0)

    def _dsf_record(self):
        if not self._dsf_active:
            return
        self._ensure_series()
        it = int(self.nsteps)
        if it >= self._delta_rho_shell_series.shape[0]:
            return
        d_rho = self.rho - self.rho0
        if self._dsf_format == "npy":
            coeffs = np.array(
                [delta_rho_cosine(d_rho, qc) for qc in self._npy_q_carts],
                dtype=np.complex128,
            )
        elif self._dsf_observable == "raw_fft_g":
            coeffs = fft_coeffs_at_indices(d_rho.fft(), self._raw_g_index)
        elif self._dsf_observable == "shell_fft":
            coeffs = shell_average_delta_rho_fft(d_rho.fft(), self._shell_masks)
        else:
            vals = delta_rho_eq3_fft_series(d_rho.fft(), self._eq3_fft_pairs)
            coeffs = vals.astype(np.complex128)
        self._delta_rho_shell_series[it, :] = coeffs
        if self._dsf_format == "npy":
            return
        if mp.is_root and not self._dsf_use_npz:
            if self._dsf_dr_file is None:
                self._dsf_dr_file = open(self._dsf_delta_rho_out, "w", encoding="utf-8")
                write_dsf_delta_rho_title(self._dsf_dr_file, coeffs.size)
            write_dsf_delta_rho_row(self._dsf_dr_file, it * self.int_t, coeffs)

    def step(self):
        if self._dsf_active and self._drive_v is not None:
            if self._perturbation_mode == "cos":
                t_mid = (self.nsteps + 0.5) * self.int_t
                self._apply_perturbation_potential(t_mid)
            elif self._perturbation_mode == "dipole":
                self._apply_dipole_delta(int(self.nsteps))
        super().step()

    def _dsf_finalize(self):
        if not (self._dsf_active and mp.is_root):
            return
        if self._delta_rho_shell_series is None:
            return
        if self._dsf_format == "npy":
            series = np.real(self._delta_rho_shell_series)
            if series.shape[1] == 1:
                series = series[:, 0]
            t = np.arange(series.shape[0], dtype=np.float64) * float(self.int_t)
            np.save(self._dsf_binary + "_t.npy", t)
            np.save(self._dsf_binary + "_delta_rho.npy", series)
            return
        if self._dsf_observable == "raw_fft_g":
            # Columns are individual G, not one White/shell observable per |q|.
            # Spectra are post-processed from dsf_delta_rho_out + dsf_g_points.json.
            if self._dsf_dr_file is not None:
                self._dsf_dr_file.close()
                self._dsf_dr_file = None
            import json
            from pathlib import Path

            meta = {
                "quantity": "FT[rho-rho_0](G)",
                "dsf_observable": "raw_fft_g",
                "dsf_perturbation": self._perturbation_mode,
                "n_g": int(self._delta_rho_shell_series.shape[1]),
                "n_time": int(self._delta_rho_shell_series.shape[0]),
                "timestep": float(self.int_t),
                "q_targets": self._dsf_q_targets.tolist(),
                "q_half_width": self._dsf_q_half_width,
                "points": self._raw_g_points,
                "spectra": "not computed; columns are raw FFT coefficients",
            }
            Path(self._dsf_meta_path).write_text(json.dumps(meta, indent=2))
            return
        n_sh = self._delta_rho_shell_series.shape[1]
        # Full-grid |G| means for q_eff (root finalize; avoid MPI-local rg indexing).
        plan = dsf_serial_planning_grid(self.rho0.grid)
        rg_full = plan.get_reciprocal()
        q_eff = np.zeros(n_sh)
        for i, mk in enumerate(self._shell_masks):
            if np.any(mk):
                q_eff[i] = np.mean(rg_full.q[mk])
            else:
                q_eff[i] = np.nan

        grid = self.rho0.grid
        post_meta = {
            "dt": float(self.int_t),
            "nr": int(grid.nr[0]),
            "lattice_side_bohr": float(grid.lattice[0, 0]),
            "dsf_q_targets_bohr": [float(x) for x in self._dsf_q_targets],
            "dsf_q_half_width": self._dsf_q_half_width,
            "dsf_drive_index": int(self._dsf_drive_q_index),
            "dsf_v0": float(self._dsf_v0),
            "dsf_tw": float(self._dsf_tw),
            "dsf_t0": float(self._dsf_t0),
            "dsf_temperature_Ha": float(self._dsf_temperature),
            "dsf_fft_time_gamma": self._dsf_fft_time_gamma,
            "dsf_perturbation": self._perturbation_mode,
            "dsf_observable": self._dsf_observable,
            "dsf_observable_axis": self._observable_axis,
            "dsf_drive_axis": self._drive_axis,
            "dsf_drive_fft_plus": list(self._drive_fft_plus),
            "dsf_drive_fft_minus": (
                list(self._drive_fft_minus)
                if self._drive_fft_minus is not None
                else None
            ),
        }
        # White: χ = F[δρ_G] / F[v0 g(t)] with δρ_G = 2 Re[ρ̃(G)+ρ̃(-G)].
        # No late-time baseline removal; a linear pulse rings about zero by itself.
        omega_ref, im_chi_arr, _, S_arr = compute_dsf_spectra_from_delta_rho(
            self._delta_rho_shell_series,
            post_meta,
            time_damp_gamma=self._dsf_fft_time_gamma,
            subtract_baseline=False,
            drive_mode=drive_mode_from_meta(post_meta),
        )

        meta = {
            "dsf_v0": self._dsf_v0,
            "dsf_tw": self._dsf_tw,
            "dsf_t0": self._dsf_t0,
            "temperature": self._dsf_temperature,
            "q_targets": self._dsf_q_targets.tolist(),
            "dsf_drive_q_index": self._dsf_drive_q_index,
            "q_drive_cart": self._q_drive_cart.tolist(),
            "q_carts_bohr": [qc.tolist() for qc in self._q_carts],
            "dsf_observable": self._dsf_observable,
            "dsf_observable_axis": self._observable_axis,
            "perturbation_coupling": float(self._perturbation_coupling),
            "dsf_eq3_fft_index_pairs": [
                [list(ip), list(im) if im is not None else None]
                for ip, im in self._eq3_fft_pairs
            ],
            "dsf_drive_fft_plus": list(self._drive_fft_plus),
            "dsf_drive_fft_minus": (
                list(self._drive_fft_minus)
                if self._drive_fft_minus is not None
                else None
            ),
            "q_half_width": self._dsf_q_half_width,
            "timestep": self.int_t,
            "tmax": self.t_max,
        }
        if self._dsf_dr_file is not None:
            self._dsf_dr_file.close()
            self._dsf_dr_file = None

        if self._dsf_use_npz:
            save_dsf_npz(
                self._dsf_output,
                omega=omega_ref,
                q_targets=self._dsf_q_targets,
                q_eff=q_eff,
                im_chi=im_chi_arr,
                S=S_arr,
                meta=meta,
                delta_rho_shell_t=self._delta_rho_shell_series,
                timestep=self.int_t,
            )
        else:
            save_dsf_text(
                delta_rho_path=self._dsf_delta_rho_out,
                im_chi_path=self._dsf_im_chi_out,
                S_path=self._dsf_S_out,
                meta_path=self._dsf_meta_path,
                omega=omega_ref,
                q_targets=self._dsf_q_targets,
                q_eff=q_eff,
                im_chi=im_chi_arr,
                S=S_arr,
                meta=meta,
                delta_rho_shell_t=self._delta_rho_shell_series,
                timestep=self.int_t,
            )
