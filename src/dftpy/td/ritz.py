"""
Ritz pairs of a finished recursion: strengths, selection, degeneracy.

Which pair is the mode asked for (``select_ritz``), which pairs are
degenerate with it (``ritz_cluster``), and how to combine those into a
density polarised along one axis (``align_dipole``, ``mix_ritz_pair``).
A degenerate mode has no single physical eigenvector, which is why the
combination is chosen by direction rather than by index.
"""
import numpy as np

from dftpy.constants import ENERGY_CONV

HA = ENERGY_CONV["Hartree"]["eV"]


def ritz_strengths(vecs, norm2=None, cs=None):
    """
    Oscillator strength of every Ritz pair, or None if neither is given.

    f_n = 2 <v,v>_D U[0,n]^2, which is what `sticks` sums; with `cs` from
    lanczos_sd it is the s-projected f_s,n = 2 (cs . U[:,n])^2 instead --
    with a d block attached that is the one carrying the plasmon, the full
    strength being dominated by the d band.
    """
    vecs = np.asarray(vecs, dtype=float)
    if cs is not None:
        return 2.0 * (np.asarray(cs, dtype=float)[:vecs.shape[0]]
                      @ vecs) ** 2
    if norm2 is None:
        return None
    return 2.0 * float(norm2) * vecs[0] ** 2


def _windows(windows_ha, n):
    """
    One window half-width per target: None, a scalar, or a sequence.
    """
    if windows_ha is None or np.isscalar(windows_ha):
        return [windows_ha] * n
    w = list(windows_ha)
    if len(w) != n:
        raise ValueError("windows_ha needs one entry per target, got {} "
                         "for {}".format(len(w), n))
    return w


def select_ritz(vals, vecs, target_w2, window_ha=None,
                norm2=None, cs=None, deg_tol_ha=None, f_rel=1.0e-3):
    """
    (index, rule, f) of the Ritz pair that answers target_w2.

    Nearest eigenvalue is right only for an isolated mode: the recursion emits
    near-zero ghosts beside converged values, and a partly resolved multiplet
    puts the broadened maximum BETWEEN members.  So inside window_ha take the
    STRONGEST pair, falling back to nearest when empty or None.  deg_tol_ha
    adds the degenerate cluster; only a combination is the driven mode.
    """
    vals = np.asarray(vals, dtype=float)
    f = ritz_strengths(vecs, norm2=norm2, cs=cs)
    n, rule = None, 'nearest'
    if window_ha and f is not None:
        w = np.sqrt(np.maximum(vals, 0.0))
        w_t = np.sqrt(max(float(target_w2), 0.0))
        inside = np.flatnonzero(np.abs(w - w_t) <= float(window_ha))
        if inside.size:
            n, rule = int(inside[np.argmax(f[inside])]), 'strongest'
    if n is None:
        n = int(np.argmin(np.abs(vals - target_w2)))
    fn = None if f is None else float(f[n])
    if deg_tol_ha is None:
        return n, rule, fn
    return n, rule, fn, ritz_cluster(vals, n, deg_tol_ha, f=f,
                                         f_rel=f_rel)


def ritz_cluster(vals, n, deg_tol_ha, f=None, f_rel=1.0e-3):
    """
    Indices of the Ritz pairs degenerate with n, n first.

    Within deg_tol_ha of sqrt(vals[n]) AND carrying at least f_rel of its
    strength.  The strength cut is not cosmetic: the ghosts a recursion emits
    (f/f_n ~ 1e-5 on Ag20T) sit inside any tolerance a multiplet needs, and
    noise points wherever it likes -- one would win the alignment.  What
    survives is a genuine member or a duplicate, which align_dipole absorbs.
    """
    vals = np.asarray(vals, dtype=float)
    n = int(n)
    if not deg_tol_ha or float(deg_tol_ha) <= 0.0:
        return np.array([n], dtype=int)
    w = np.sqrt(np.maximum(vals, 0.0))
    near = np.abs(w - w[n]) <= float(deg_tol_ha)
    if f is not None:
        f = np.asarray(f, dtype=float)
        near &= f >= float(f_rel) * f[n]
    others = [int(j) for j in np.flatnonzero(near) if int(j) != n]
    if f is not None:
        others.sort(key=lambda j: -f[j])
    # n leads, so the records always compare the mix against the pair the
    # window chose, whatever the cluster turns out to hold
    return np.array([n] + others, dtype=int)


def align_dipole(dip, axis, rcond=1.0e-8, gain=1.0e-9, already=1.0e-4):
    """
    Weights of the cluster combination polarised along axis.

    A kick along n drives only the member polarised along n, so maximise
    cos^2 = (n . D t)^2 / |D t|^2 over |t| = 1, stationary at t = (D^T D)^+ D^T n,
    pseudo-inverted because duplicate Ritz values are one direction.  Column 0
    is kept where the solve cannot beat it by `gain` or is within `already` of
    the axis, where rounding would blend a bright member with a dark one.
    """
    dip = np.asarray(dip, dtype=float)
    e = np.asarray(axis, dtype=float)
    e = e / np.linalg.norm(e)
    m = dip.shape[1]

    def cos_of(t):
        d = dip @ t
        norm = float(np.linalg.norm(d))
        return 0.0 if norm == 0.0 else abs(float(e @ d)) / norm

    single = np.zeros(m)
    single[0] = 1.0
    t, took = single, False
    if m > 1:
        sol = np.linalg.lstsq(dip.T @ dip, dip.T @ e, rcond=rcond)[0]
        norm = float(np.linalg.norm(sol))
        if (norm > 0.0 and cos_of(single) < 1.0 - already
                and cos_of(sol / norm) > cos_of(single) + gain):
            t, took = sol / norm, True
            if float(e @ (dip @ t)) < 0.0:
                # a transition density carries no sign of its own; point
                # the mix along the kick so a scan can be compared by eye
                t = -t
    return t, dict(weights=[float(x) for x in t], aligned=bool(took),
                   members=int(m), cos=cos_of(t),
                   cos_single=cos_of(single),
                   dipoles_au=[[float(x) for x in col] for col in dip.T])


def mix_ritz_pair(vals, vecs, members, weights, norm2=None, cs=None):
    """
    (omega^2, f) of a combination of degenerate Ritz pairs.

    T is diagonal in the Ritz basis, so the combination's Rayleigh quotient is
    the weighted mean of the cluster's eigenvalues -- inside a 1 meV multiplet
    that moves the energy by less than the splitting, which is the point: the
    mix is a different vector, not a different mode.  Its f is the cluster's
    added up; the split of it was the artefact.
    """
    members = np.asarray(members, dtype=int)
    w = np.asarray(weights, dtype=float)
    vals = np.asarray(vals, dtype=float)
    col = np.asarray(vecs, dtype=float)[:, members] @ w
    f = ritz_strengths(col[:, None], norm2=norm2, cs=cs)
    return float((w ** 2) @ vals[members]), (None if f is None
                                             else float(f[0]))

# ---------------- the d block ----------------------------------------
