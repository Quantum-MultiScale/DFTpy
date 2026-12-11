"""
Utilities for real-time OF-TDDFT linear-response dynamic structure factor (DSF).

Workflow follows the time-domain construction in A. J. White, *Electron. Struct.* 7, 014001
(2025): a scalar perturbation delta V(r,t) = v0 * g(t) * cos(q·r) with a narrow Gaussian
envelope g(t), density response delta rho_q(t) from Eq. (3) (isotropic 2 cos projection),
then division in frequency space by the transform of the perturbation to obtain chi, and
finally the inelastic DSF via the fluctuation-dissipation relation (atomic units, k_B=1).

This module is intentionally self-contained and does not depend on SHRED.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import json
from pathlib import Path

import numpy as np

from dftpy.field import DirectField, ReciprocalField
from dftpy.grid import ReciprocalGrid

# Gaussian ``exp(-gamma_t * t^2)`` on :math:`\\delta\\rho(t)` before FFT (post-process only).
# Stronger than legacy ``3e-5`` (``calc_spectra_mu``); replaces former ω-axis Γ broadening.
DSF_FFT_TIME_DAMP_DEFAULT = 1.5e-4
# Optional ω convolution (eV); default off — use :data:`DSF_FFT_TIME_DAMP_DEFAULT` instead.
DSF_SPECTRUM_BROADEN_EV_DEFAULT = 0.0


def drive_mode_from_meta(meta: dict) -> str:
    """
    Cos scalar drives: :math:`\\mathcal F[v_0 g(t)]`.
    Phase-kick TD (``kick``) and the matching one-step potential (``dipole``,
    :math:`\\delta V=-(k/\\Delta t)\\,z` on the first step): flat
    :math:`\\tilde V(\\omega)` with ``dsf_kick_k`` (see ``impulse_dipole``).
    """
    pert = str(meta.get("dsf_perturbation", "cos")).strip().lower()
    if pert == "cos":
        return "envelope_ft"
    if pert in ("kick", "dipole"):
        return "impulse_dipole"
    return "kick"


__all__ = [
    "cos_q_r",
    "gaussian_impulse",
    "drive_q_cart_z_commensurate",
    "drive_q_cart_from_target",
    "reciprocal_q_magnitudes",
    "snap_q_targets_to_reciprocal_magnitudes",
    "auto_shell_half_widths",
    "build_shell_masks",
    "shell_mask_point_count",
    "shell_average_delta_rho_fft",
    "list_shell_g_points",
    "fft_coeffs_at_indices",
    "delta_rho_cosine",
    "delta_rho_eq3_fft_symmetric",
    "build_eq3_fft_index_pairs",
    "build_eq3_fft_index_pairs_from_targets",
    "dsf_serial_planning_grid",
    "perturbation_coupling",
    "perturbation_coupling_fft",
    "q_carts_from_targets",
    "drive_mode_from_meta",
    "fft_eiwt",
    "fluctuation_dissipation_S",
    "chi_from_response",
    "save_dsf_npz",
    "save_dsf_text",
    "load_dsf_delta_rho_out",
    "load_dsf_spectrum_out",
    "load_dsf_run_dir",
    "compute_dsf_spectra_from_delta_rho",
    "subtract_delta_rho_baseline",
    "driven_shell_index_from_meta",
    "DSF_FFT_TIME_DAMP_DEFAULT",
    "DSF_SPECTRUM_BROADEN_EV_DEFAULT",
    "gaussian_broaden_axis",
]


def drive_q_cart_z_commensurate(lattice_side_bohr: float, q_target_bohr: float) -> tuple[float, np.ndarray]:
    """
    Nearest **cell-commensurate** wavevector along **z**:

    q_z = 2π n / L with integer n, choosing n so |q_z| ≈ ``q_target_bohr``.

    Returns (q_z, q_cart) with q_cart = (0, 0, q_z). Same units as ``cos_q_r``.
    """
    L = float(lattice_side_bohr)
    if L <= 0:
        raise ValueError("lattice_side_bohr must be positive.")
    qt = float(q_target_bohr)
    if qt <= 0:
        raise ValueError("q_target_bohr must be positive.")
    # Pick integer n≥1 minimizing |2π n/L − qt| (not round(qt L/2π), which can
    # collapse distinct targets onto the same harmonic, e.g. qt≈0.7 and ≈1.0 on H64).
    n_hi = max(2, int(np.ceil(qt * L / (2.0 * np.pi))) + 2)
    ns = np.arange(1, n_hi + 1, dtype=np.int64)
    qzs = 2.0 * np.pi * ns / L
    n = int(ns[int(np.argmin(np.abs(qzs - qt)))])
    qz = 2.0 * np.pi * n / L
    q_cart = np.array([0.0, 0.0, qz], dtype=np.float64)
    return qz, q_cart


def drive_q_cart_from_target(
    grid,
    q_target_bohr: float,
    *,
    axis: str = "z",
) -> np.ndarray:
    """
    Pick a driving **q** for scalar cos(q·r) / dipole kick along a cell axis.

    Default: commensurate ``q_z`` (dipole kick uses the same ``k = q_z`` in
    ``initial_kick``).  Fallback if axis is ``mesh``: old behaviour (nearest |G|).
    """
    ax = axis.strip().lower()
    L = float(np.asarray(grid.lattice).reshape(3, 3)[2, 2])
    if ax in ("z", "2"):
        _, q_cart = drive_q_cart_z_commensurate(L, q_target_bohr)
        return q_cart
    if ax == "mesh":
        rg = grid.get_reciprocal()
        q_flat = rg.q.ravel()
        mask_flat = np.asarray(rg.mask, dtype=bool).ravel() & (q_flat > 1e-12)
        idx = np.nanargmin(np.where(mask_flat, np.abs(q_flat - q_target_bohr), np.inf))
        gi, gj, gk = np.unravel_index(int(idx), rg.nr)
        return rg.g[:, gi, gj, gk].copy()
    raise ValueError(f"axis must be 'z' or 'mesh', got {axis!r}")


def cos_q_r(grid, q_cart: np.ndarray) -> DirectField:
    """
    cos(q·r) on a real-space grid.

    ``grid.r`` uses the same Cartesian convention as ``ReciprocalGrid.g`` (physics,
    2*pi in reciprocal lattice), so ``q_cart`` must be a reciprocal-space vector in
    those units (e.g. one column of the reciprocal lattice matrix times an integer
    Miller triplet / FFT index).

    Parameters
    ----------
    grid : DirectGrid
        Real-space grid.
    q_cart : (3,) float array
        Cartesian wavevector (1/bohr).

    Returns
    -------
    DirectField
        Real field of cos(q·r) on ``grid``.
    """
    q = np.asarray(q_cart, dtype=np.float64).reshape(3)
    phase = np.einsum("i,i...->...", q, grid.r, optimize=True)
    data = np.cos(phase)
    return DirectField(grid=grid, rank=1, griddata_3d=data, cplx=False)


def gaussian_impulse(
    t: np.ndarray, tw: float, t0: float = 0.0, normalize: bool = True
) -> np.ndarray:
    """
    Gaussian envelope g(t). With ``normalize=True`` this is ``dftpy.math_utils.gaussian``
    in one dimension, so the continuous integral of g is 1.

    Parameters
    ----------
    t : ndarray
        Time samples (a.u.).
    tw : float
        Width parameter sigma (a.u.); not FWHM.
    t0 : float
        Center (a.u.).
    normalize : bool
        If True, divide by sqrt(2*pi)*tw.

    Returns
    -------
    ndarray
        Same shape as ``t``.
    """
    from dftpy.math_utils import gaussian

    t = np.asarray(t, dtype=np.float64)
    tw = float(tw)
    if tw <= 0:
        raise ValueError("tw must be positive.")
    if normalize:
        return np.asarray(gaussian(t, sigma=tw, mu=float(t0), dim=1), dtype=np.float64)
    return np.exp(-0.5 * ((t - float(t0)) / tw) ** 2)


def reciprocal_q_magnitudes(
    reciprocal_grid: ReciprocalGrid,
    *,
    use_mask: bool = True,
) -> np.ndarray:
    """Sorted unique |G| (1/bohr) on the FFT reciprocal mesh (excluding G=0)."""
    q_flat = np.asarray(reciprocal_grid.q, dtype=np.float64).ravel()
    if use_mask:
        m = np.asarray(reciprocal_grid.mask, dtype=bool).ravel()
    else:
        m = np.ones_like(q_flat, dtype=bool)
    m = m & (q_flat > 1e-12)
    if not np.any(m):
        return np.array([], dtype=np.float64)
    return np.unique(q_flat[m])


def snap_q_targets_to_reciprocal_magnitudes(
    reciprocal_grid: ReciprocalGrid,
    q_targets: Sequence[float],
    *,
    use_mask: bool = True,
    distinct: bool = True,
) -> Tuple[List[float], List[float]]:
    """
    Map requested |q| values to actual mesh magnitudes |G|.

    Returns (snapped, requested) lists of equal length.
    """
    req = [float(x) for x in q_targets]
    avail = reciprocal_q_magnitudes(reciprocal_grid, use_mask=use_mask)
    if avail.size == 0:
        return req, req
    pool = avail.copy()
    snapped: List[float] = []
    for qt in req:
        if distinct and pool.size > 0:
            idx = int(np.argmin(np.abs(pool - qt)))
            snapped.append(float(pool[idx]))
            pool = np.delete(pool, idx)
        else:
            idx = int(np.argmin(np.abs(avail - qt)))
            snapped.append(float(avail[idx]))
    return snapped, req


def auto_shell_half_widths(
    snapped_q: Sequence[float],
    avail: np.ndarray,
    *,
    fill_fraction: float = 0.49,
) -> List[float]:
    """
    Per-shell half-widths so each snapped |q| bin stays inside FFT |G| shells.

    Uses ``fill_fraction`` × spacing to the nearest distinct |G| neighbour.
    """
    avail = np.sort(np.asarray(avail, dtype=np.float64))
    if avail.size == 0:
        return [max(1e-8, 0.05 * float(q)) for q in snapped_q]
    out: List[float] = []
    for q in snapped_q:
        q = float(q)
        idxs = np.where(np.abs(avail - q) <= max(1e-9, 1e-6 * max(1.0, q)))[0]
        if idxs.size == 0:
            if avail.size == 0:
                out.append(max(1e-8, 0.05 * q))
                continue
            idx = int(np.argmin(np.abs(avail - q)))
        else:
            idx = int(idxs[0])
        left = float(avail[idx - 1]) if idx > 0 else 0.0
        right = float(avail[idx + 1]) if idx < avail.size - 1 else float(avail[idx])
        dl = q - left if idx > 0 else right - q
        dr = right - q if idx < avail.size - 1 else q - left
        hw = fill_fraction * min(dl, dr)
        if hw <= 0 or not np.isfinite(hw):
            hw = max(1e-8, 0.25 * q if q > 0 else 1e-8)
        out.append(hw)
    return out


def build_shell_masks(
    reciprocal_grid: ReciprocalGrid,
    q_targets: Sequence[float],
    half_width: float | Sequence[float],
    *,
    use_mask: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Bin reciprocal mesh points by |G| around each target magnitude.

    Parameters
    ----------
    reciprocal_grid : ReciprocalGrid
        Grid matching ``DirectField.fft()`` for delta rho.
    q_targets : sequence of float
        Target |q| values (1/bohr), one shell per target.
    half_width : float or sequence of float
        Half-width per shell (or one value for all): include |G| with
        abs(|G|-q_target) <= half_width.
    use_mask : bool
        If True, restrict to ``reciprocal_grid.mask`` (standard FFT half-sphere).

    Returns
    -------
    masks : list of ndarray bool
        One boolean mask (same shape as reciprocal grid nr) per target.
    q_eff : list of ndarray float
        Per-shell effective |G| (mean of |G| over included points), shape (n_shell,).
    """
    q_flat = np.asarray(reciprocal_grid.q, dtype=np.float64).ravel()
    if use_mask:
        m = np.asarray(reciprocal_grid.mask, dtype=bool).ravel()
    else:
        m = np.ones_like(q_flat, dtype=bool)
    # exclude G=0 from shells (q=0 is not a DSF wavevector here)
    g0 = (reciprocal_grid.q < 1e-14).ravel()
    m = m & (~g0)

    if isinstance(half_width, (int, float, np.floating)):
        widths = [float(half_width)] * len(q_targets)
    else:
        widths = [float(x) for x in half_width]
        if len(widths) != len(q_targets):
            raise ValueError("half_width sequence length must match q_targets.")

    masks: List[np.ndarray] = []
    q_eff: List[np.ndarray] = []
    for qt, hw in zip(q_targets, widths):
        qt = float(qt)
        sel = m & (np.abs(q_flat - qt) <= hw)
        mask3 = sel.reshape(reciprocal_grid.nr)
        masks.append(mask3)
        if np.any(sel):
            q_eff.append(np.array([np.mean(q_flat[sel])]))
        else:
            q_eff.append(np.array([np.nan]))

    return masks, q_eff


def shell_mask_point_count(mask: np.ndarray, *, mp) -> int:
    """Total True entries in a shell mask (summed over MPI ranks)."""
    n = int(np.count_nonzero(mask))
    if getattr(mp, "is_mpi", False):
        return int(mp.comm.allreduce(n, op=mp.MPI.SUM))
    return n


def shell_average_delta_rho_fft(
    delta_rho_fft: ReciprocalField,
    shell_masks: Sequence[np.ndarray],
) -> np.ndarray:
    """
    Average delta rho(G, t) over each |q| shell (complex).

    Parameters
    ----------
    delta_rho_fft : ReciprocalField
        FFT of delta rho(r, t) on ``delta_rho_fft.grid``.
    shell_masks : sequence
        From :func:`build_shell_masks`.

    Returns
    -------
    ndarray, shape (n_shell,)
        Complex shell averages.
    """
    d = np.asarray(delta_rho_fft, dtype=np.complex128)
    grid = getattr(delta_rho_fft, "grid", None)
    comm = grid.mp.comm if grid is not None and grid.mp.is_mpi else None
    out = np.zeros(len(shell_masks), dtype=np.complex128)
    for i, mk in enumerate(shell_masks):
        vals = d[mk]
        if comm is not None:
            n_loc = int(vals.size)
            n_glob = int(comm.allreduce(n_loc, op=grid.mp.MPI.SUM))
            if n_glob == 0:
                continue
            s_loc = np.sum(vals) if n_loc else 0.0 + 0.0j
            s_glob = comm.allreduce(s_loc, op=grid.mp.MPI.SUM)
            out[i] = s_glob / n_glob
        elif vals.size:
            out[i] = np.mean(vals)
    return out


def list_shell_g_points(
    reciprocal_grid: ReciprocalGrid,
    q_targets: Sequence[float],
    half_width: float | Sequence[float],
    *,
    use_mask: bool = False,
) -> list[dict]:
    """
    Every reciprocal-mesh :math:`\\mathbf G` in each ``|q|`` shell.

    ``use_mask=False`` (default) keeps the full star, including both
    :math:`\\mathbf G` and :math:`-\\mathbf G` when the mesh stores them.
    Order is shell index, then ``(gi, gj, gk)``.
    """
    masks, _ = build_shell_masks(
        reciprocal_grid, q_targets, half_width, use_mask=use_mask
    )
    points: list[dict] = []
    col = 0
    for ish, mk in enumerate(masks):
        idxs = np.argwhere(np.asarray(mk, dtype=bool))
        if idxs.size == 0:
            continue
        order = np.lexsort((idxs[:, 2], idxs[:, 1], idxs[:, 0]))
        for gi, gj, gk in idxs[order]:
            gi, gj, gk = int(gi), int(gj), int(gk)
            g = np.asarray(reciprocal_grid.g[:, gi, gj, gk], dtype=np.float64).copy()
            points.append(
                {
                    "col": col,
                    "shell": int(ish),
                    "gi": gi,
                    "gj": gj,
                    "gk": gk,
                    "G": [float(g[0]), float(g[1]), float(g[2])],
                    "G_abs": float(np.linalg.norm(g)),
                }
            )
            col += 1
    return points


def fft_coeffs_at_indices(coeff_field: ReciprocalField, indices: np.ndarray) -> np.ndarray:
    """
    Raw FFT coefficients at global mesh indices.

    ``indices`` has shape ``(n, 3)``. One MPI sum gathers every point; the
    returned complex vector is identical on every rank. This is
    :math:`\\widetilde{\\delta\\rho}(\\mathbf G)`, not a :math:`2\\cos` projection
    and not a shell average.
    """
    idx = np.asarray(indices, dtype=int).reshape(-1, 3)
    out = np.zeros(idx.shape[0], dtype=np.complex128)
    grid = coeff_field.grid
    arr = np.asarray(coeff_field, dtype=np.complex128)
    if not grid.mp.is_mpi:
        for n, (gi, gj, gk) in enumerate(idx):
            out[n] = arr[int(gi), int(gj), int(gk)]
        return out
    s0, s1, s2 = grid.slice
    for n, (gi, gj, gk) in enumerate(idx):
        gi, gj, gk = int(gi), int(gj), int(gk)
        if s0.start <= gi < s0.stop and s1.start <= gj < s1.stop and s2.start <= gk < s2.stop:
            out[n] = arr[gi - s0.start, gj - s1.start, gk - s2.start]
    return grid.mp.comm.allreduce(out, op=grid.mp.MPI.SUM)


def mesh_g_index_nearest_cart(
    reciprocal_grid: ReciprocalGrid,
    q_cart: np.ndarray,
) -> Tuple[int, int, int]:
    """Nearest reciprocal-mesh index to Cartesian ``q_cart`` (global serial grid)."""
    q_cart = np.asarray(q_cart, dtype=np.float64).reshape(3)
    diff = reciprocal_grid.g - q_cart.reshape(3, 1, 1, 1)
    dist2 = np.sum(diff * diff, axis=0)
    gi, gj, gk = np.unravel_index(int(np.argmin(dist2)), reciprocal_grid.nr)
    return int(gi), int(gj), int(gk)


def reciprocal_index_for_q_target(
    grid,
    q_target_bohr: float,
    *,
    axis: str = "mesh",
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    Mesh **G** index and Cartesian vector for a target :math:`|q|` (serial plan grid).
    """
    rg = grid.get_reciprocal()
    ax = axis.strip().lower()
    if ax == "mesh":
        q_flat = np.asarray(rg.q, dtype=np.float64).ravel()
        mask_flat = np.asarray(rg.mask, dtype=bool).ravel() & (q_flat > 1e-12)
        idx = int(
            np.nanargmin(np.where(mask_flat, np.abs(q_flat - float(q_target_bohr)), np.inf))
        )
        gi, gj, gk = np.unravel_index(idx, rg.nr)
        q_cart = np.asarray(rg.g[:, gi, gj, gk], dtype=np.float64).copy()
        return q_cart, (gi, gj, gk)
    q_cart = drive_q_cart_from_target(grid, q_target_bohr, axis=ax)
    ip = mesh_g_index_nearest_cart(rg, q_cart)
    return q_cart, ip


def minus_g_index(
    reciprocal_grid: ReciprocalGrid,
    gi: int,
    gj: int,
    gk: int,
    *,
    tol: float = 1e-5,
) -> Optional[Tuple[int, int, int]]:
    """
    Indices for ``-G`` on the stored mesh, or ``None`` if ``-G`` is only implied
    by Hermitian symmetry (common for real fields on a half sphere).
    """
    g_neg = -np.asarray(reciprocal_grid.g[:, gi, gj, gk], dtype=np.float64)
    diff = reciprocal_grid.g - g_neg.reshape(3, 1, 1, 1)
    dist2 = np.sum(diff * diff, axis=0)
    mi, mj, mk = np.unravel_index(int(np.argmin(dist2)), reciprocal_grid.nr)
    if float(np.sqrt(dist2[mi, mj, mk])) > tol:
        return None
    return int(mi), int(mj), int(mk)


def _fft_coeff_at_index(
    coeff_field: ReciprocalField,
    gi: int,
    gj: int,
    gk: int,
) -> complex:
    """MPI-safe FFT coefficient at global mesh indices ``(gi, gj, gk)``."""
    grid = coeff_field.grid
    arr = np.asarray(coeff_field, dtype=np.complex128)
    if not grid.mp.is_mpi:
        return complex(arr[gi, gj, gk])
    s0, s1, s2 = grid.slice
    in_loc = (
        s0.start <= gi < s0.stop
        and s1.start <= gj < s1.stop
        and s2.start <= gk < s2.stop
    )
    c_loc = (
        arr[gi - s0.start, gj - s1.start, gk - s2.start] if in_loc else 0.0 + 0.0j
    )
    c_loc = grid.mp.comm.allreduce(c_loc, op=grid.mp.MPI.SUM)
    return complex(c_loc)


def delta_rho_eq3_fft_symmetric(
    delta_rho_fft: ReciprocalField,
    idx_plus: Tuple[int, int, int],
    idx_minus: Optional[Tuple[int, int, int]] = None,
) -> float:
    r"""
    White Eq. (3) / :math:`2\\cos` observable on the DFTpy FFT mesh.

    Full mesh (both ``\\mathbf G`` and ``-\\mathbf G`` stored):
    :math:`2\\operatorname{Re}(\\tilde\\rho(\\mathbf G)+\\tilde\\rho(-\\mathbf G))`.

    Half sphere / ``rfft`` (only ``+\\mathbf G`` stored, real :math:`\\delta\\rho`):
    :math:`\\tilde\\rho(-\\mathbf G)=\\tilde\\rho(\\mathbf G)^*` so the same quantity is
    :math:`4\\operatorname{Re}\\tilde\\rho(\\mathbf G)` — we use that form when
    ``idx_minus`` is ``None``.
    """
    gi, gj, gk = idx_plus
    c_p = _fft_coeff_at_index(delta_rho_fft, gi, gj, gk)
    if idx_minus is None:
        return float(4.0 * np.real(c_p))
    mi, mj, mk = idx_minus
    c_m = _fft_coeff_at_index(delta_rho_fft, mi, mj, mk)
    return float(2.0 * np.real(c_p + c_m))


def build_eq3_fft_index_pairs_from_targets(
    grid,
    q_targets: Sequence[float],
    *,
    axis: str = "mesh",
) -> Tuple[List[np.ndarray], List[Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]]]]]:
    """
    ``(G, -G)`` FFT index pairs per target :math:`|q|`` on a **serial** planning grid.
    """
    rg = grid.get_reciprocal()
    q_carts: List[np.ndarray] = []
    pairs: List[Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = []
    for qt in q_targets:
        q_cart, ip = reciprocal_index_for_q_target(grid, qt, axis=axis)
        im = minus_g_index(rg, *ip)
        q_carts.append(q_cart)
        pairs.append((ip, im))
    return q_carts, pairs


def build_eq3_fft_index_pairs(
    grid,
    q_carts: Sequence[np.ndarray],
) -> List[Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]]]]:
    """``(G, -G)`` pairs from Cartesian **q** vectors (serial planning grid)."""
    rg = grid.get_reciprocal()
    pairs: List[Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = []
    for qc in q_carts:
        ip = mesh_g_index_nearest_cart(rg, qc)
        im = minus_g_index(rg, *ip)
        pairs.append((ip, im))
    return pairs


def eq3_fft_indices_for_q_target(
    grid,
    q_target_bohr: float,
    *,
    axis: str = "mesh",
) -> Tuple[np.ndarray, Tuple[int, int, int], Optional[Tuple[int, int, int]]]:
    q_cart, ip = reciprocal_index_for_q_target(grid, q_target_bohr, axis=axis)
    im = minus_g_index(grid.get_reciprocal(), *ip)
    return q_cart, ip, im


def dsf_serial_planning_grid(rho_grid) -> "DirectGrid":
    """Full reciprocal mesh for index bookkeeping (matches ``run_h64_dsf`` shell plan)."""
    from dftpy.grid import DirectGrid
    from dftpy.mpi.mpi import MP, SerialComm

    lat = np.asarray(rho_grid.lattice, dtype=np.float64)
    nr = tuple(int(x) for x in np.asarray(rho_grid.nr).reshape(-1)[:3])
    full = bool(getattr(rho_grid, "full", True))
    return DirectGrid(lattice=lat, nr=nr, full=full, mp=MP(comm=SerialComm()))


def perturbation_coupling_fft(
    grid,
    idx_plus: Tuple[int, int, int],
    idx_minus: Optional[Tuple[int, int, int]] = None,
) -> float:
    """Static coupling :math:`2\\mathrm{Re}[\\mathcal F(2\\cos(\\mathbf q\\cdot\\mathbf r))]_{\\pm\\mathbf G}`."""
    rg = grid.get_reciprocal()
    q_cart = np.asarray(rg.g[:, idx_plus[0], idx_plus[1], idx_plus[2]], dtype=np.float64)
    cos_fft = (2.0 * cos_q_r(grid, q_cart)).fft()
    return delta_rho_eq3_fft_symmetric(cos_fft, idx_plus, idx_minus)


def delta_rho_eq3_fft_series(
    delta_rho_fft: ReciprocalField,
    index_pairs: Sequence[
        Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]]]
    ],
) -> np.ndarray:
    out = np.zeros(len(index_pairs), dtype=np.float64)
    for i, (ip, im) in enumerate(index_pairs):
        out[i] = delta_rho_eq3_fft_symmetric(delta_rho_fft, ip, im)
    return out


def q_carts_from_targets(
    grid,
    q_targets: Sequence[float],
    *,
    axis: str = "mesh",
) -> List[np.ndarray]:
    """
    Cartesian **q** for each target |q| (White Eq. 3 projection per shell).

    Default ``mesh``: nearest FFT :math:`\\mathbf G` on the reciprocal mesh (distinct
    per snapped shell). Use ``axis='z'`` only when every readout must share commensurate
    ``q_z`` (legacy); the scalar drive may still use ``dsf_drive_axis=z``.
    """
    return [
        drive_q_cart_from_target(grid, float(qt), axis=axis) for qt in q_targets
    ]


def delta_rho_cosine(delta_rho: DirectField, q_cart: np.ndarray) -> float:
    r"""
    White (2025) Eq. (3), isotropic real observable:

    :math:`\\delta\\rho_q(t) = \\int \\! 2\\cos(\\mathbf q\\cdot\\mathbf r)\\,
    \\delta\\rho(\\mathbf r, t)\\,\\mathrm d^3 r`.
    """
    q_cart = np.asarray(q_cart, dtype=np.float64).reshape(3)
    cos2 = 2.0 * cos_q_r(delta_rho.grid, q_cart)
    prod = np.asarray(delta_rho, dtype=np.float64) * np.asarray(cos2, dtype=np.float64)
    field = DirectField(
        grid=delta_rho.grid,
        rank=1,
        griddata_3d=prod,
        cplx=bool(getattr(delta_rho, "cplx", False)),
    )
    return float(np.real(field.integral()))


def perturbation_coupling(grid, q_cart: np.ndarray) -> float:
    r"""
    Projected scalar drive strength for :math:`\\delta V = v_0 g(t)\\, 2\\cos(\\mathbf q\\cdot\\mathbf r)`.

    Uses :math:`\\int [2\\cos(\\mathbf q\\cdot\\mathbf r)]^2 \\mathrm d^3 r` so
    :func:`chi_from_response` divides by :math:`v_0 \\tilde g(\\omega)` times this factor
    (kick / envelope modes).
    """
    q_cart = np.asarray(q_cart, dtype=np.float64).reshape(3)
    cos2 = 2.0 * cos_q_r(grid, q_cart)
    field = DirectField(
        grid=grid,
        rank=1,
        griddata_3d=np.asarray(cos2, dtype=np.float64) ** 2,
        cplx=False,
    )
    return float(field.integral())


def delta_rho_cosine_series(
    delta_rho: DirectField,
    q_carts: Sequence[np.ndarray],
) -> np.ndarray:
    """Real-space :math:`\\int 2\\cos\\,\\delta\\rho` (cross-check vs :func:`delta_rho_eq3_fft_series`)."""
    plan = dsf_serial_planning_grid(delta_rho.grid)
    pairs = build_eq3_fft_index_pairs(plan, q_carts)
    return delta_rho_eq3_fft_series(delta_rho.fft(), pairs)


def fluctuation_dissipation_S(
    omega: np.ndarray, im_chi: np.ndarray, temperature: float
) -> np.ndarray:
    """
    Inelastic dynamic structure factor from Im chi(q, omega) (atomic units, k_B=1).

    S_q(omega) = -(1/pi) * Im chi / (1 - exp(-omega/T)).

    For |omega| << T uses a safe series; for omega/T > 40 uses -(1/pi)*Im chi.

    Parameters
    ----------
    omega : ndarray
        Frequency grid (a.u.).
    im_chi : ndarray
        Imaginary part of chi, same shape as omega.
    temperature : float
        Electronic temperature T (a.u., Ha); must be > 0 for FD denominator.

    Returns
    -------
    ndarray
        S(omega), same shape as omega.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive (use atomic units).")
    w = np.asarray(omega, dtype=np.float64)
    im = np.asarray(im_chi, dtype=np.float64)
    x = w / temperature
    denom = _fd_denominator(x)
    out = np.zeros_like(w, dtype=np.float64)
    # ω = 0 is 0/0: Im χ is odd, so the bin itself carries no weight.
    use = np.abs(w) > 0.0
    out[use] = -(1.0 / np.pi) * im[use] / denom[use]
    return out


def _fd_denominator(x: np.ndarray) -> np.ndarray:
    """1 - exp(-x), stable for small |x| and for |x| large."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-6
    # Taylor: 1 - exp(-x) ~ x - x^2/2 + ...
    out[small] = x[small] * (1.0 - 0.5 * x[small])
    large_pos = (~small) & (x > 40.0)
    out[large_pos] = 1.0
    # 1 - exp(-x) = 1 - exp(|x|) for x < 0. Clip the exponent so S stays finite.
    large_neg = (~small) & (x < -40.0)
    out[large_neg] = -np.exp(40.0)
    mid = (~small) & (~large_pos) & (~large_neg)
    out[mid] = 1.0 - np.exp(-x[mid])
    return out


def fft_eiwt(y: np.ndarray) -> np.ndarray:
    """Fourier transform with kernel :math:`e^{+i\\omega t}` (White 2025).

    ``numpy.fft.fft`` uses :math:`e^{-i\\omega t}`. That conjugates
    :math:`\\chi=\\delta\\tilde\\rho/\\delta\\tilde V` and flips the sign of
    :math:`S`. Same length and frequency-bin order as ``numpy.fft.fft``.
    """
    y = np.asarray(y)
    return np.fft.ifft(y) * y.shape[-1]


def _dsf_fft_pad_length(n: int, dt: float, *, fft_de: float | None) -> int:
    """Zero-pad length like ``calc_spectra_mu``: extend only when ``n < 2*pi/(de*dt)``."""
    if fft_de is None or float(fft_de) <= 0.0:
        return n
    nmax = int(2.0 * np.pi / float(fft_de) / float(dt))
    return nmax if n < nmax else n


def gaussian_broaden_axis(
    y: np.ndarray, x: np.ndarray, sigma_x: float
) -> np.ndarray:
    """
    Convolve *y*(*x*) with a normalized Gaussian of width ``sigma_x`` (same units as *x*).

    Used after FFT for Γ anti-aliasing on :math:`\\mathrm{Re}/\\mathrm{Im}\\,\\chi(\\omega)`
    and :math:`S(\\omega)` (White 2025).
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if sigma_x <= 0.0 or y.size < 3:
        return y
    dx = float(np.median(np.diff(x)))
    if not np.isfinite(dx) or dx <= 0.0:
        return y
    half = max(3, int(4.0 * sigma_x / dx))
    grid = np.arange(-half, half + 1, dtype=np.float64) * dx
    g = np.exp(-0.5 * (grid / float(sigma_x)) ** 2)
    g /= g.sum()
    return np.convolve(y, g, mode="same")


_HA_TO_EV = 27.211396132


def _broaden_chi_spectra(
    omega: np.ndarray,
    im_chi: np.ndarray,
    re_chi: np.ndarray,
    temperature: float,
    broaden_ev: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Γ (eV) on the ω grid to Re/Im χ, then rebuild S from broadened Im χ."""
    sigma_au = float(broaden_ev) / _HA_TO_EV
    im_out = np.empty_like(im_chi, dtype=np.float64)
    re_out = np.empty_like(re_chi, dtype=np.float64)
    for j in range(im_chi.shape[0]):
        im_out[j] = gaussian_broaden_axis(im_chi[j], omega, sigma_au)
        re_out[j] = gaussian_broaden_axis(re_chi[j], omega, sigma_au)
    S_out = np.array(
        [fluctuation_dissipation_S(omega, im_out[j], temperature) for j in range(im_out.shape[0])]
    )
    return im_out, re_out, S_out


def subtract_delta_rho_baseline(
    delta_rho_shell_t: np.ndarray,
    dt: float,
    *,
    reference: str = "tail",
    tail_fraction: float = 0.15,
    tail_after_au: float | None = None,
    tw: float | None = None,
) -> np.ndarray:
    """
    Detrend shell :math:`\\delta\\rho_q(t)` with an explicit reference (not two at once).

    ``reference='tail'`` (default, for :math:`\\chi` FFT): subtract the mean over a
    late-time window (``t >= 5 tw``, or last ``tail_fraction`` of samples). This is
    the secular plateau after the pulse; it is usually **not** equal to
    :math:`\\delta\\rho(t{=}0)` (which is :math:`\\rho{-}\\rho_0` before the drive).

    ``reference='initial'``: subtract only ``delta_rho[0]`` (equilibrium reference for
    time-domain plots).
    """
    dr = np.asarray(delta_rho_shell_t, dtype=np.complex128).copy()
    squeezed = dr.ndim == 1
    if squeezed:
        dr = dr[:, np.newaxis]
    if dr.ndim != 2:
        raise ValueError("delta_rho_shell_t must be 1-D or 2-D (n_time, n_shell).")
    n, _ = dr.shape
    if n < 2:
        return np.asarray(delta_rho_shell_t, dtype=np.complex128).copy()

    t = np.arange(n, dtype=np.float64) * float(dt)
    if tail_after_au is not None:
        tail_mask = t >= float(tail_after_au)
    elif tw is not None and float(tw) > 0.0:
        tail_mask = t >= 5.0 * float(tw)
    else:
        i0 = max(1, int((1.0 - float(tail_fraction)) * n))
        tail_mask = np.zeros(n, dtype=bool)
        tail_mask[i0:] = True
    if not np.any(tail_mask):
        tail_mask[-max(1, n // 10) :] = True

    ref = str(reference).strip().lower()
    if ref not in ("tail", "initial"):
        raise ValueError("reference must be 'tail' or 'initial'")

    for j in range(dr.shape[1]):
        col = dr[:, j]
        if ref == "initial":
            col = col - col[0]
        else:
            col = col - np.mean(col[tail_mask])
        dr[:, j] = col
    if squeezed:
        return dr[:, 0]
    return dr


def chi_from_response(
    delta_rho_shell_t: np.ndarray,
    g_t: np.ndarray,
    v0: float,
    dt: float,
    delta_V_shell_fft: np.ndarray,
    *,
    window: Optional[np.ndarray] = None,
    time_damp_gamma: Optional[float] = None,
    pad_to: Optional[int] = None,
    fft_de: float | None = None,
    subtract_t0: bool = True,
    two_sided: bool = True,
    drive_mode: str = "kick",
    drive_t0: float = 0.0,
    impulse_strength: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ratio chi(q, omega) = delta_rho_tilde(q, omega) / delta_V_tilde(q, omega) on a shell.

    By default uses a **two-sided** frequency grid (``numpy.fft.fftfreq`` with
    ``fftshift``), which is required when shell :math:`\\delta\\rho_q(t)` is complex
    (negative and positive :math:`\\omega` are not conjugates). Set ``two_sided=False``
    for the legacy positive-only grid (length ``n//2+1``).

    Baseline :math:`\\delta\\rho(t=0)` is subtracted by default (same as
    ``calc_spectra_mu`` on dipole moment).

    Parameters
    ----------
    delta_rho_shell_t : ndarray
        Complex time series, shape (n_time,).
    g_t : ndarray
        Envelope g(t), same length as time axis.
    v0 : float
        Perturbation amplitude.
    dt : float
        Time step (a.u.).
    delta_V_shell_fft : complex or float
        Reciprocal-space coefficient of cos(q·r) on the chosen shell (from v0 * fft(cos)),
        i.e. the factor multiplying g(t) for that shell's delta V_G(t). Typically use the
        shell-averaged value consistent with :func:`shell_average_delta_rho_fft`.
    window : ndarray or None
        Optional real window applied to **both** series before FFT (same length).
    time_damp_gamma : float or None
        If set, multiply ``delta_rho_shell_t`` by ``exp(-time_damp_gamma * t^2)`` with
        ``t`` in a.u. before FFT (does not damp the drive ``g(t)``).
    pad_to : int or None
        Zero-pad time series to this length before FFT. If ``None`` and ``fft_de`` is
        set, pads only when the series is shorter than ``2*pi/(fft_de*dt)`` (Mg spectra
        notebook convention).
    fft_de : float or None
        If set (e.g. ``1e-3`` for Mg spectra notebooks), zero-pad **short** series only
        to reach ``2*pi/(fft_de*dt)`` samples.
    subtract_t0 : bool
        If True (default), subtract ``delta_rho_shell_t[0]`` before damping / FFT.
    two_sided : bool
        If True (default), return ``omega`` on ``[-\\pi/\\Delta t, \\pi/\\Delta t)``.
    drive_mode : {"kick", "envelope_ft", "impulse_dipole"}
        ``kick``: :math:`\\tilde V = C\\,v_0\\,e^{+i\\omega t_0}`; ``envelope_ft``: :math:`\\mathcal F[v_0 g]`
        with :math:`e^{+i\\omega t}`;
        ``impulse_dipole``: :math:`\\delta V=-(\\mathbf q\\cdot\\mathbf r)\\delta(t)` → constant :math:`\\tilde V=-C\\,k`.
    drive_t0 : float
        Envelope center :math:`t_0` (a.u.) for the ``kick`` phase factor.
    impulse_strength : float or None
        Kick amplitude ``k`` (a.u.) for ``impulse_dipole``; default ``v0``.

    Returns
    -------
    omega : ndarray
        Frequency grid in a.u. (two-sided by default).
    chi : ndarray complex
        :math:`\\chi(\\omega)=\\tilde\\rho(\\omega)/\\tilde V(\\omega)` with the
        :math:`e^{+i\\omega t}` transform (:func:`fft_eiwt`).
    delta_V_tilde : ndarray complex
        delta V_tilde(omega) for this shell (diagnostic).
    """
    dr = np.asarray(delta_rho_shell_t, dtype=np.complex128).copy()
    n = dr.size
    if g_t.size != n:
        raise ValueError("g_t must match delta_rho_shell_t length.")
    if window is not None and window.size != n:
        raise ValueError("window length must match time series.")
    if subtract_t0:
        dr = dr - dr[0]
    wgt = np.ones(n, dtype=np.float64) if window is None else np.asarray(window, dtype=np.float64)
    if time_damp_gamma is not None and float(time_damp_gamma) > 0.0:
        t = np.arange(n, dtype=np.float64) * float(dt)
        dr = dr * (wgt * np.exp(-float(time_damp_gamma) * t * t))
    else:
        dr = dr * wgt
    mode = str(drive_mode).strip().lower()
    if mode not in ("kick", "envelope_ft", "impulse_dipole"):
        raise ValueError("drive_mode must be 'kick', 'envelope_ft', or 'impulse_dipole'")

    if pad_to is not None:
        n_ft = int(pad_to)
    else:
        n_ft = _dsf_fft_pad_length(n, dt, fft_de=fft_de)
    if n_ft < n:
        raise ValueError("pad_to must be >= series length.")

    dr = np.pad(dr, (0, n_ft - n))

    if two_sided:
        dr_w = np.fft.fftshift(fft_eiwt(dr))
        omega = np.fft.fftshift(np.fft.fftfreq(n_ft, d=dt) * (2 * np.pi))
    else:
        omega = np.fft.rfftfreq(n_ft, d=dt) * (2 * np.pi)
        dr_w = fft_eiwt(dr)[: n_ft // 2 + 1]

    c_shell = np.asarray(delta_V_shell_fft, dtype=np.complex128)
    if mode == "impulse_dipole":
        amp = float(impulse_strength if impulse_strength is not None else v0)
        dV_w = -c_shell * amp * np.ones_like(omega, dtype=np.complex128)
    elif mode == "kick":
        phase = np.exp(1j * omega * float(drive_t0))
        dV_w = c_shell * float(v0) * phase
    else:
        gv = np.asarray(g_t, dtype=np.float64) * float(v0) * wgt
        gv = np.pad(gv, (0, n_ft - n))
        if two_sided:
            gv_w = np.fft.fftshift(fft_eiwt(gv))
        else:
            gv_w = fft_eiwt(gv)[: n_ft // 2 + 1]
        dV_w = c_shell * gv_w

    with np.errstate(divide="ignore", invalid="ignore"):
        chi_w = dr_w / dV_w
    tiny = np.abs(dV_w) < 1e-30
    chi_w = np.where(tiny, 0.0 + 0.0j, chi_w)
    return omega, chi_w, dV_w


def driven_shell_index_from_meta(meta: dict) -> int:
    """
    Shell index for the driven **q** (Eq. 3 projection at ``dsf_drive_index``).

    Legacy archives with ``dsf_observable=shell_fft`` fall back to the strongest
    shell-averaged ``fft(2 cos)`` coupling.
    """
    drive_i = int(meta.get("dsf_drive_index", meta.get("dsf_drive_q_index", 0)))
    if str(meta.get("dsf_observable", "white_eq3")).strip().lower() != "shell_fft":
        return drive_i

    from dftpy.grid import DirectGrid
    from dftpy.mpi.mpi import MP, SerialComm

    nr = int(meta["nr"])
    L = float(meta["lattice_side_bohr"])
    mpi = MP(comm=SerialComm())
    grid = DirectGrid(lattice=np.eye(3) * L, nr=[nr] * 3, full=True, mp=mpi)
    q_targets = meta.get("dsf_q_targets_bohr") or meta.get("dsf_q_requested_bohr")
    half_w = meta.get("dsf_q_half_width", 0.06)
    drive_axis = str(meta.get("dsf_drive_axis", "z"))
    masks, _ = build_shell_masks(grid.get_reciprocal(), list(q_targets), half_w, use_mask=True)
    q_cart = drive_q_cart_from_target(grid, float(q_targets[drive_i]), axis=drive_axis)
    cf = (2.0 * cos_q_r(grid, q_cart)).fft()
    cos_coefs = shell_average_delta_rho_fft(cf, masks)
    strengths = np.abs(cos_coefs)
    if not np.any(strengths > 0):
        return drive_i
    return int(np.argmax(strengths))


def compute_dsf_spectra_from_delta_rho(
    delta_rho_shell_t: np.ndarray,
    meta: dict,
    *,
    pad_to: int | None = None,
    time_damp_gamma: float | None = None,
    drive_mode: str | None = None,
    subtract_baseline: bool = False,
    broaden_ev: float | None = None,
    v0_chi_reference: float | None = None,
    fft_t_start_au: float | None = None,
    fft_t_end_au: float | None = None,
    subtract_t0: bool | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Post-process :math:`\\mathrm{Re}/\\mathrm{Im}\\,\\chi(\\omega)` and :math:`S(\\omega)` from archived
    ``delta_rho_shell_t`` (optional ``time_damp_gamma`` on :math:`\\delta\\rho` before FFT;
    not applied during :class:`DSFRunner` propagation).

    ``v0_chi_reference`` (if set) replaces ``meta['dsf_v0']`` in :math:`\\tilde V` when forming
    :math:`\\chi=\\tilde\\rho/\\tilde V` (for cross-run overlays at a common probe strength).

    ``fft_t_start_au`` / ``fft_t_end_au`` crop :math:`\\delta\\rho(t)` before the FFT (absolute
    time in a.u.) so long secular tails do not dominate :math:`S(\\omega)`.

    Default ``drive_mode`` follows ``drive_mode_from_meta`` (``envelope_ft`` for
    ``dsf_perturbation='cos'``, ``impulse_dipole`` for ``kick``).

    Optional ``broaden_ev`` (eV) convolves Re/Im :math:`\\chi` on the ω grid after the FFT
    (legacy; default ``0``). Prefer :data:`DSF_FFT_TIME_DAMP_DEFAULT` on :math:`\\delta\\rho(t)`.

    Uses ``run_meta.json`` fields (grid, drive, v0, tw, …) to rebuild shell masks and
    the static :math:`\\tilde V(G)` factor.
    """
    from dftpy.grid import DirectGrid
    from dftpy.mpi.mpi import MP, SerialComm

    dr = np.asarray(delta_rho_shell_t, dtype=np.complex128)
    if dr.ndim != 2:
        raise ValueError("delta_rho_shell_t must be 2-D (n_time, n_shell).")
    dt_early = float(meta["dt"])
    if subtract_baseline:
        dr = subtract_delta_rho_baseline(
            dr,
            dt_early,
            tw=float(meta["dsf_tw"]) if meta.get("dsf_tw") is not None else None,
        )
    if fft_t_start_au is not None or fft_t_end_au is not None:
        i0 = (
            max(0, int(round(float(fft_t_start_au) / dt_early)))
            if fft_t_start_au is not None
            else 0
        )
        i1 = (
            min(dr.shape[0], int(round(float(fft_t_end_au) / dt_early)))
            if fft_t_end_au is not None
            else dr.shape[0]
        )
        if i1 <= i0 + 8:
            raise ValueError(
                f"fft time crop [{fft_t_start_au}, {fft_t_end_au}] a.u. leaves too few steps."
            )
        dr = dr[i0:i1, :]
    nr = int(meta["nr"])
    L = float(meta["lattice_side_bohr"])
    mpi = MP(comm=SerialComm())
    grid = DirectGrid(lattice=np.eye(3) * L, nr=[nr] * 3, full=True, mp=mpi)
    rg = grid.get_reciprocal()

    q_targets = meta.get("dsf_q_targets_bohr") or meta.get("dsf_q_requested_bohr")
    if not q_targets:
        raise ValueError("meta missing dsf_q_targets_bohr")
    half_w = meta.get("dsf_q_half_width", 0.06)
    drive_i = int(meta.get("dsf_drive_index", 1))
    drive_axis = str(meta.get("dsf_drive_axis", "z"))
    observable_axis = str(meta.get("dsf_observable_axis", "mesh")).strip().lower()
    q_tgt = float(q_targets[drive_i])

    masks, _ = build_shell_masks(rg, list(q_targets), half_w, use_mask=True)
    observable = str(meta.get("dsf_observable", "white_eq3")).strip().lower()
    obs_axis = drive_axis if observable == "shell_fft" else observable_axis
    q_carts = q_carts_from_targets(grid, q_targets, axis=obs_axis)
    q_drive = drive_q_cart_from_target(grid, q_tgt, axis=drive_axis)
    if observable == "shell_fft":
        q_cart = drive_q_cart_from_target(grid, q_tgt, axis=drive_axis)
        cf = (2.0 * cos_q_r(grid, q_cart)).fft()
        cos_coefs = shell_average_delta_rho_fft(cf, masks)
        drive_coupling = cos_coefs[drive_i]
    else:
        raw_pairs = meta.get("dsf_drive_fft_plus"), meta.get("dsf_drive_fft_minus")
        if raw_pairs[0] is not None:
            ip = tuple(int(x) for x in raw_pairs[0])
            im = (
                tuple(int(x) for x in raw_pairs[1])
                if raw_pairs[1] is not None
                else None
            )
        else:
            _, ip, im = eq3_fft_indices_for_q_target(grid, q_tgt, axis=drive_axis)
        drive_coupling = perturbation_coupling_fft(grid, ip, im)
        cos_coefs = None

    dt = float(meta["dt"])
    v0 = (
        float(v0_chi_reference)
        if v0_chi_reference is not None and float(v0_chi_reference) > 0.0
        else float(meta["dsf_v0"])
    )
    tw = float(meta["dsf_tw"])
    t0 = float(meta.get("dsf_t0", 0.0))
    temp = float(meta.get("dsf_temperature_Ha", meta.get("temperature", 0.002)))
    if time_damp_gamma is None:
        if meta.get("dsf_fft_time_gamma") is not None:
            time_damp_gamma = float(meta["dsf_fft_time_gamma"])
        else:
            time_damp_gamma = DSF_FFT_TIME_DAMP_DEFAULT
    if time_damp_gamma is not None and float(time_damp_gamma) <= 0.0:
        time_damp_gamma = None
    if subtract_t0 is None:
        subtract_t0 = not subtract_baseline
    if drive_mode is None:
        drive_mode = drive_mode_from_meta(meta)
    kick_k = meta.get("dsf_kick_k")
    impulse_strength: float | None = None
    if str(drive_mode).strip().lower() == "impulse_dipole" and kick_k is not None:
        impulse_strength = float(kick_k)

    n_t = dr.shape[0]
    # Match :class:`DSFRunner` ``_g_series``: ``g(n*dt)`` aligned with ``delta_rho[n]``.
    times = np.arange(n_t, dtype=np.float64) * dt
    g_t = gaussian_impulse(times, tw, t0, normalize=True)

    n_sh = dr.shape[1]
    if n_sh != len(masks):
        raise ValueError(f"delta_rho has {n_sh} shells but meta implies {len(masks)}.")

    im_chi_rows: list[np.ndarray] = []
    re_chi_rows: list[np.ndarray] = []
    omega_ref: np.ndarray | None = None
    for j in range(n_sh):
        c_shell = (
            cos_coefs[j] if observable == "shell_fft" else drive_coupling
        )
        omega, chi_w, _ = chi_from_response(
            dr[:, j],
            g_t,
            v0,
            dt,
            c_shell,
            time_damp_gamma=time_damp_gamma,
            pad_to=pad_to,
            drive_mode=drive_mode,
            drive_t0=t0,
            subtract_t0=subtract_t0,
            impulse_strength=impulse_strength,
        )
        omega_ref = omega
        im_chi_rows.append(np.imag(chi_w))
        re_chi_rows.append(np.real(chi_w))
    assert omega_ref is not None
    im_chi = np.stack(im_chi_rows, axis=0)
    re_chi = np.stack(re_chi_rows, axis=0)
    S_arr = np.array(
        [fluctuation_dissipation_S(omega_ref, im_chi[j], temp) for j in range(n_sh)]
    )
    if broaden_ev is None:
        if meta.get("dsf_broaden_ev") is not None:
            broaden_ev = float(meta["dsf_broaden_ev"])
        else:
            broaden_ev = DSF_SPECTRUM_BROADEN_EV_DEFAULT
    if float(broaden_ev) > 0.0:
        im_chi, re_chi, S_arr = _broaden_chi_spectra(
            omega_ref, im_chi, re_chi, temp, float(broaden_ev)
        )
    return omega_ref, im_chi, re_chi, S_arr


def save_dsf_npz(
    path: str,
    *,
    omega: np.ndarray,
    q_targets: np.ndarray,
    q_eff: np.ndarray,
    im_chi: np.ndarray,
    S: np.ndarray,
    meta: dict,
    delta_rho_shell_t: np.ndarray | None = None,
    timestep: float | None = None,
) -> None:
    """
    Save DSF arrays and JSON metadata next to ``path`` (``.npz`` + ``.meta.json``).
    """
    kw = dict(
        omega=omega,
        q_targets=q_targets,
        q_eff=q_eff,
        im_chi=im_chi,
        S=S,
    )
    if delta_rho_shell_t is not None:
        kw["delta_rho_shell_t"] = delta_rho_shell_t
    if timestep is not None:
        kw["timestep"] = np.asarray([float(timestep)])
    np.savez_compressed(path, **kw)
    meta_path = path.replace(".npz", ".meta.json")
    if meta_path == path:
        meta_path = path + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(meta), f, indent=2)


def _dsf_text_cols(labels: Sequence[str]) -> str:
    return " ".join(f"{lab:^17s}" for lab in labels)


def write_dsf_delta_rho_title(fileobj, n_shells: int) -> None:
    """Header row for shell-averaged :math:`\\delta\\rho_q(t)` (real/imag per shell)."""
    labels = ["t"] + [f"dr{i}_re" for i in range(n_shells)] + [f"dr{i}_im" for i in range(n_shells)]
    fileobj.write(_dsf_text_cols(labels) + "\n")


def write_dsf_delta_rho_row(fileobj, t: float, shell_vals: np.ndarray) -> None:
    """One time step; ``shell_vals`` length ``n_shells``, complex."""
    shell_vals = np.asarray(shell_vals, dtype=np.complex128).ravel()
    n = shell_vals.size
    parts = [f"{float(t):17.10e}"]
    parts.extend(f"{float(np.real(shell_vals[i])):17.10e}" for i in range(n))
    parts.extend(f"{float(np.imag(shell_vals[i])):17.10e}" for i in range(n))
    fileobj.write(" ".join(parts) + "\n")
    fileobj.flush()


def write_dsf_spectrum_title(fileobj, n_shells: int, prefix: str) -> None:
    labels = ["omega"] + [f"{prefix}{i}" for i in range(n_shells)]
    fileobj.write(_dsf_text_cols(labels) + "\n")


def write_dsf_spectrum_rows(fileobj, omega: np.ndarray, values: np.ndarray) -> None:
    """``values`` shape ``(n_shells, n_omega)``."""
    omega = np.asarray(omega, dtype=np.float64).ravel()
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must be 2-D (n_shells, n_omega).")
    n_sh, n_om = values.shape
    if omega.size != n_om:
        raise ValueError("omega length must match spectrum width.")
    for j in range(n_om):
        parts = [f"{omega[j]:17.10e}"]
        parts.extend(f"{values[i, j]:17.10e}" for i in range(n_sh))
        fileobj.write(" ".join(parts) + "\n")


def load_dsf_delta_rho_out(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load streamed ``dsf_delta_rho_out`` (td_out-style whitespace columns).

    Returns (t, delta_rho_shell_t) with complex array shape ``(n_times, n_shells)``.
    """
    rows: list[list[float]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows in {path}")
    d = np.asarray(rows, dtype=np.float64)
    t = d[:, 0]
    backward = np.where(np.diff(t) < -1e-6)[0]
    if len(backward):
        d = d[int(backward[-1]) + 1 :]
        t = d[:, 0]
    ncol = d.shape[1]
    if (ncol - 1) % 2 != 0:
        raise ValueError(f"Expected 1 + 2*n_shells columns in {path}, got {ncol}")
    n_sh = (ncol - 1) // 2
    re = d[:, 1 : 1 + n_sh]
    im = d[:, 1 + n_sh :]
    dr = re + 1j * im
    return t, dr


def load_dsf_spectrum_out(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``dsf_im_chi_out`` or ``dsf_S_out``; returns (omega, values) ``(n_shells, n_omega)``."""
    rows: list[list[float]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows in {path}")
    d = np.asarray(rows, dtype=np.float64)
    omega = d[:, 0]
    vals = d[:, 1:].T
    return omega, vals


def _json_sanitize(obj):
    """Convert numpy scalars/arrays for :func:`json.dump`."""
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_dsf_text(
    *,
    delta_rho_path: str,
    im_chi_path: str,
    S_path: str,
    meta_path: str,
    omega: np.ndarray,
    q_targets: np.ndarray,
    q_eff: np.ndarray,
    im_chi: np.ndarray,
    S: np.ndarray,
    meta: dict,
    delta_rho_shell_t: np.ndarray | None = None,
    timestep: float | None = None,
) -> None:
    """
    Write DSF products as whitespace text (td_out-style) plus JSON metadata.

    If ``delta_rho_path`` already exists and has data rows, skip rewriting the
    time series (assumes it was streamed during propagation).
    """
    meta = dict(meta)
    meta["q_eff"] = np.asarray(q_eff, dtype=float).tolist()
    meta["format"] = "dsf_text_v1"
    if timestep is not None:
        meta["timestep"] = float(timestep)

    n_sh = int(np.asarray(im_chi).shape[0])
    dr_exists = False
    try:
        with open(delta_rho_path, encoding="utf-8") as fr:
            for line in fr:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                try:
                    float(parts[0])
                    dr_exists = True
                    break
                except ValueError:
                    continue
    except OSError:
        dr_exists = False

    if delta_rho_shell_t is not None and not dr_exists:
        dt = float(timestep) if timestep is not None else float(meta.get("timestep", 1.0))
        n_t = delta_rho_shell_t.shape[0]
        with open(delta_rho_path, "w", encoding="utf-8") as fw:
            write_dsf_delta_rho_title(fw, n_sh)
            for it in range(n_t):
                write_dsf_delta_rho_row(fw, it * dt, delta_rho_shell_t[it, :])

    with open(im_chi_path, "w", encoding="utf-8") as fw:
        write_dsf_spectrum_title(fw, n_sh, "im_chi_")
        write_dsf_spectrum_rows(fw, omega, np.asarray(im_chi, dtype=float))

    with open(S_path, "w", encoding="utf-8") as fw:
        write_dsf_spectrum_title(fw, n_sh, "S_")
        write_dsf_spectrum_rows(fw, omega, np.asarray(S, dtype=float))

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(meta), f, indent=2)


def load_dsf_run_dir(run_dir: str | Path) -> dict | None:
    """
    Load DSF archive from a run directory (plain text preferred, else legacy ``.npz``).

    ``dsf_im_chi_out`` / ``dsf_S_out`` are optional legacy finalize products; for analysis
    prefer post-processing ``dsf_delta_rho_out`` with :func:`compute_dsf_spectra_from_delta_rho`.
    """
    run_dir = Path(run_dir)
    dr_p = run_dir / "dsf_delta_rho_out"
    im_p = run_dir / "dsf_im_chi_out"
    S_p = run_dir / "dsf_S_out"
    meta_p = run_dir / "dsf.meta.json"
    if dr_p.is_file() and im_p.is_file() and S_p.is_file():
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        run_meta = run_dir / "run_meta.json"
        if run_meta.is_file():
            meta = {**json.loads(run_meta.read_text()), **meta}
        t, dr = load_dsf_delta_rho_out(dr_p)
        omega, im_chi = load_dsf_spectrum_out(im_p)
        _, S = load_dsf_spectrum_out(S_p)
        q_targets = np.asarray(meta.get("q_targets", []), dtype=float)
        q_eff = np.asarray(meta.get("q_eff", []), dtype=float)
        return {
            "format": "text",
            "dir": run_dir,
            "meta": meta,
            "timestep": float(meta.get("timestep", (t[1] - t[0]) if t.size > 1 else 1.0)),
            "omega": omega,
            "q_targets": q_targets,
            "q_eff": q_eff,
            "im_chi": im_chi,
            "S": S,
            "delta_rho_shell_t": dr,
            "t_delta_rho": t,
        }
    npz = sorted(run_dir.glob("dsf_*.npz"))
    if not npz:
        return None
    path = npz[0]
    data = np.load(path)
    meta_path = Path(str(path).replace(".npz", ".meta.json"))
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    run_meta = run_dir / "run_meta.json"
    if run_meta.is_file():
        meta = {**json.loads(run_meta.read_text()), **meta}
    return {
        "format": "npz",
        "path": path,
        "dir": run_dir,
        "meta": meta,
        "data": data,
        "timestep": float(data["timestep"][0]) if "timestep" in data.files else float(meta.get("timestep", 1.0)),
    }


class DsfArrayProxy:
    """Npz-like accessor for :func:`load_dsf_run_dir` text bundles."""

    def __init__(self, bundle: dict) -> None:
        self._bundle = bundle

    @property
    def files(self) -> list[str]:
        keys = ["omega", "im_chi", "S", "q_targets", "q_eff", "timestep"]
        if self._bundle.get("delta_rho_shell_t") is not None:
            keys.append("delta_rho_shell_t")
        return keys

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "timestep":
            return np.asarray([float(self._bundle["timestep"])])
        return np.asarray(self._bundle[key])
