"""
Global reductions, so a run gives the same numbers on any rank count.

``dot_global`` and ``norm_global`` are the inner products the recursion
needs; the ``g*`` helpers reduce scalars. A serial run takes the same path.
"""
import numpy as np


def dot_global(x, y, mp):
    # complex vector dot across the ranks; mp is required, unlike the field
    # reductions above, since the eigensolvers always carry one
    return mp.vsum(np.vdot(x, y))


def norm_global(x, mp):
    return float(np.sqrt(dot_global(x, x, mp).real))


def mp_of(obj):
    mp = getattr(getattr(obj, "grid", None), "mp", None)
    if mp is None or not getattr(mp, "is_mpi", False):
        return None
    return mp if getattr(mp, "size", 1) > 1 else None


def gsum(mp, a):
    return float(a) if mp is None else float(mp.vsum(float(a)))


def gmax(mp, a):
    return float(np.amax(a)) if mp is None else float(mp.amax(a))


def gmin(mp, a):
    return float(np.amin(a)) if mp is None else float(mp.amin(a))


def gcount(mp, mask):
    return gsum(mp, np.count_nonzero(mask))


def gfrac(mp, mask, ntot):
    return gcount(mp, mask) / ntot


def gany(mp, mask):
    return gcount(mp, mask) > 0


def gmedian(mp, values):
    # exact, by allgather: the vacuum shell is a thin set and an approximate
    # median would move v_s over the whole vacuum
    values = np.asarray(values, dtype=float).ravel()
    if mp is None:
        return float(np.median(values))
    parts = mp.comm.allgather(values)
    return float(np.median(np.concatenate([p for p in parts if p.size])))


class Reducers:
    # Reductions for a class holding a possibly distributed grid.  It supplies
    # _red_mp (its MP, or None when serial) and _red_ntot (the global point
    # count); these are the only route to a scalar off a field, since a bare
    # .sum() is wrong by about the number of ranks.

    def _gsum(self, a):
        return gsum(self._red_mp, a)

    def _gmax(self, a):
        return gmax(self._red_mp, a)

    def _gmin(self, a):
        return gmin(self._red_mp, a)

    def _gfrac(self, mask):
        return gfrac(self._red_mp, mask, self._red_ntot)

    def _gany(self, mask):
        return gany(self._red_mp, mask)

    def _gmedian(self, values):
        return gmedian(self._red_mp, values)
