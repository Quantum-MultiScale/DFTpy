"""
The explicit 4d block: oscillators pinned to the atomic sites.

``build_modes`` returns one mode per atom and channel with its pole energy
and dipole, built from the shell data :mod:`dftpy.td.d_data` reads out of the
pseudopotential. ``OFLanczos.attach_d_block`` couples them to the valence.

``D_SOURCE``, ``D_POLES`` and ``D_POLE_SET`` below are read from the
environment, which an input file overrides through
``LanczosRunner._d_environment``.
"""
import numpy as np

from dftpy.field import DirectField
from dftpy.td.d_data import (HA, D_POLES, D_POLE_SET, D_SOURCE, _L_OF,
                             element_data, load_poles, shell_arrays)
from dftpy.td.utils import cube_grid

GAMMA_EV = 0.10                     # presentation default, not element data

D_ANCHOR = {"atom": "atom", "atomic": "atom", "bulk": "bulk", "dft": "dft"}


#-------Transitions-------#
def _transitions(d_source=None, upf=None, poles=None, pole_set=None,
                 n_elec=None, f_min=1e-5):
    """
    (rows, info) for one anchor, with no grid work.

    Each row is (label, Omega_j, f_j, D_j, shape_j) in Hartree.  "bulk" and
    "dft" share this path and differ only in the pole file; they keep separate
    names so info["anchor"] records which was meant.
    """
    key = str(D_SOURCE if d_source is None else d_source).lower()
    if key not in D_ANCHOR:
        raise ValueError(f"unknown d_source {d_source!r}: "
                         f"use one of {sorted(D_ANCHOR)}")
    anchor = D_ANCHOR[key]
    el = element_data(upf)
    r, u_core, labels, virt_ur, de_all = shell_arrays(upf)
    n_elec = el["n_elec"] if n_elec is None else float(n_elec)
    l_c = el["l_shell"]

    rows, extra = [], {}
    if anchor == "atom":
        for k, lbl in enumerate(labels):
            de = float(de_all[k])
            rad_int = float(np.trapz(u_core * r * virt_ur[k], r))
            ang = max(l_c, _L_OF.get(lbl[-1], 1)) / (2 * l_c + 1)
            f = (2.0 / 3.0) * de * rad_int * rad_int * ang * n_elec
            if f < f_min:
                continue
            rows.append((lbl, de, f, np.sqrt(f / (2.0 * de)),
                         u_core * virt_ur[k] / np.maximum(r, 1e-12) ** 2))
    else:
        w_j, f_j, extra = load_poles(
            poles if poles is not None else D_POLES,
            pole_set if pole_set is not None else D_POLE_SET)
        dom = el.get("dominant_virtual")
        kd = labels.index(dom) if dom in labels else 0
        shape = u_core * virt_ur[kd] / np.maximum(r, 1e-12) ** 2
        for j, (de, f) in enumerate(zip(w_j, f_j)):
            if f < f_min:
                continue
            rows.append((f"bulk{j + 1}", float(de), float(f),
                         float(np.sqrt(f / (2.0 * de))), shape))

    shapes = [row[4] for row in rows]
    shared = all(s is shapes[0] for s in shapes) if shapes else False
    info = dict(extra, anchor=anchor, element=el["symbol"], shell=el["shell"],
                n_trans=len(rows), per_atom=3 * len(rows),
                labels=[x[0] for x in rows],
                omega_ev=[x[1] * HA for x in rows],
                f=[x[2] for x in rows],
                alpha=float(sum(x[2] / x[1] ** 2 for x in rows)),
                shared_shape=bool(shared), r=r)
    return rows, info


def R(d_source=None, **kw):
    """
    Radial shapes u_core(s) u_v(s) / s^2, and the radial mesh.

    Returns (shapes, r), shapes of shape (n_shape, n_r).  n_shape is n_pole
    for "atom", where every transition has its own virtual, and 1 for "bulk"
    and "dft", which put all their poles on the core x dominant-virtual
    product.  That asymmetry is why K_dd factorises for bulk and dft and not
    for atom.
    """
    rows, info = _transitions(d_source, **kw)
    shapes = []
    for row in rows:
        if not any(s is row[4] for s in shapes):
            shapes.append(row[4])
    return np.asarray(shapes), info["r"]


def D(d_source=None, u_eff_ev=0.0, **kw):
    """
    (Omega_j, f_j, D_j) of one anchor, in Hartree.

    D_j = sqrt(f_j / 2 Omega_j), so alpha_d = sum_j 2 D_j^2 / Omega_j
    = sum_j f_j / Omega_j^2.  A Dudarev U raises every pole by U/2 at fixed
    transition dipole, i.e. f_j -> f_j Omega_j'/Omega_j.
    """
    rows, _ = _transitions(d_source, **kw)
    omega = np.array([x[1] for x in rows], float)
    f = np.array([x[2] for x in rows], float)
    dip = np.array([x[3] for x in rows], float)
    if u_eff_ev:
        omega = omega + 0.5 * float(u_eff_ev) / HA
        f = 2.0 * omega * dip ** 2
    return omega, f, dip


#-------Modes-------#
def d_mode(shape, r, dist, dsafe, comp, dip, grid):
    """
    One mode: rho = (3/4pi)(D_j/Rad_j) u_core u_v / s^3 (r - R_A)_i.

    Radial profile times the l = 1 angular factor, renormalised on the
    caller's mesh so its dipole along comp is exactly dip.  The single
    definition of a mode: both storage routes call it, so they cannot drift.
    """
    m = np.interp(np.clip(dist, r[0], r[-1]), r, shape) * (comp / dsafe)
    d = float(DirectField(grid=grid, data=comp * m).integral())
    if abs(d) < 1e-30:
        raise RuntimeError("mode has vanishing dipole")
    return m * (dip / d)


def _atom_block(rows, r, dvec, grid):
    """
    The 3 n_t modes of one atom, ordered j * 3 + i.
    """
    dist = np.sqrt(sum(d * d for d in dvec))
    dsafe = np.maximum(dist, 1e-12)
    out = np.empty((3 * len(rows), dist.size))
    for j, row in enumerate(rows):
        for i, comp in enumerate(dvec):
            out[j * 3 + i] = d_mode(row[4], r, dist, dsafe, comp, row[3],
                                    grid).ravel()
    return out


def build_modes(grid, positions, d_source=None, local=True, cut_bohr=10.0,
                u_eff_ev=0.0, **kw):
    """
    Every d mode, with its pole energies and dipoles.

    local=True keeps each atom's modes on a cube around it, which the large
    clusters need: the dense array is 718 GB at Ag140.  local=False puts them
    all on the grid.  The modes are identical either way.

    Returns cubes + index (local) or modes (dense), plus omegas, dipoles,
    mu_d and info.
    """
    rows, info = _transitions(d_source, **kw)
    r = info["r"]
    n_at, per_at = len(positions), 3 * len(rows)

    if local:
        h = np.asarray(grid.L, float) / np.asarray(grid.nr, int)
        half = np.maximum(np.ceil(cut_bohr / h).astype(int), 1)
        off = [np.arange(-half[k], half[k] + 1) for k in range(3)]
        shape = tuple(len(o) for o in off)
        mesh = cube_grid(grid, shape)
        cubes, index = [], []
        for A in positions:
            centre = np.round(np.asarray(A, float) / h).astype(int)
            index.append([(centre[k] + off[k]) % grid.nr[k] for k in range(3)])
            dvec = np.meshgrid(*[(centre[k] + off[k]) * h[k] - A[k]
                                 for k in range(3)], indexing="ij")
            cubes.append(_atom_block(rows, r, dvec, mesh))
        store = dict(cubes=cubes, index=index)
        info.update(cube_shape=shape, cut_bohr=float(cut_bohr))
    else:
        modes = np.empty((per_at * n_at, int(np.prod(grid.nr))))
        for a, A in enumerate(positions):
            modes[a * per_at:(a + 1) * per_at] = _atom_block(
                rows, r, grid.dist_vec(A), grid)
        store = dict(modes=modes)

    omega = np.tile(np.repeat([x[1] for x in rows], 3), n_at)
    dipoles = np.tile(np.repeat([x[3] for x in rows], 3), n_at)
    if u_eff_ev:
        # D is fixed, so f -> f w'/w and alpha' = sum f/(w w').  The reported
        # energies and alpha must follow, or the printout describes a block
        # that is not the one being solved.
        applied = float(info.get("u_eff_ev_applied", 0.0) or 0.0)
        if applied:
            raise ValueError(
                f"the pole set already carries U_eff = {applied} eV "
                f"(u_eff_ev_applied), so u_eff_ev = {u_eff_ev} eV would "
                f"double-count it. Pass u_eff_ev=0, or use a pole set with "
                f"u_eff_ev_applied = 0.")
        shift = 0.5 * float(u_eff_ev) / HA
        omega = omega + shift
        w0 = np.array([x[1] for x in rows], float)
        f0 = np.array([x[2] for x in rows], float)
        info["omega_ev_bare"] = list(info["omega_ev"])
        info["alpha_bare"] = info["alpha"]
        info["omega_ev"] = list((w0 + shift) * HA)
        info["alpha"] = float((f0 / (w0 * (w0 + shift))).sum())
    n_d = omega.size
    mu_d = np.zeros((3, n_d))
    mu_d[np.arange(n_d) % 3, np.arange(n_d)] = dipoles
    info.pop("r", None)
    info.update(n_atoms=n_at, n_d=n_d, u_eff_ev=float(u_eff_ev),
                local=bool(local),
                alpha_d=float(np.sum(2.0 * dipoles ** 2 / omega)
                              / (3.0 * n_at)))
    return dict(store, omegas=omega, dipoles=dipoles, mu_d=mu_d, info=info)
