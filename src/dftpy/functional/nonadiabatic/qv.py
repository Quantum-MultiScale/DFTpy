"""
Frequency-dependent nonadiabatic Pauli potential, with omega = q . v.

Ported from ``src/dftpy/nonadiabatic_functional.py`` on the orphaned branch
``origin/nonadiabatic_kernel`` (K. Jiang, Dec 2020 - Feb 2021, three commits,
never merged and written against the pre-2.x API).

Why the original could not be used as it stood
----------------------------------------------
It takes ``omega`` as a SCALAR keyword - it is a linear-response object, valid
for a monochromatic perturbation at one frequency. A real-time propagation has
a whole spectrum, so using it there would need either an outer iteration
(propagate, transform the trajectory, apply K(omega), re-propagate to
self-consistency), a memory kernel carrying the full history of rho(t'), or an
auxiliary-variable representation. All three are awkward and expensive.

What makes it tractable here
----------------------------
For a projectile moving at CONSTANT velocity v, the perturbation it produces is
rigidly translating, so its Fourier content is not free: each wavevector carries
exactly one frequency,

    omega(q) = q . v

This is the same constraint behind the classical dielectric stopping formula.
So omega stops being an external parameter and becomes a function of q that is
already available pointwise in reciprocal space - no iteration, no history, one
extra term per step at a cost comparable to JP1.

The substitution, term by term:

    omega / q     ->  (q.v)/|q|      = v cos(theta)
    omega * q     ->  (q.v)|q|
    omega^2 / q^2 ->  (q.v)^2/|q|^2  = v^2 cos^2(theta)

Generalisation rule, and the check on it
----------------------------------------
Every omega is replaced by omega(q) INSIDE the reciprocal-space multiplication.
Three of the four terms are already built that way in the original. The fourth
is a real-space product with a constant omega^2, so here it becomes

    ifft[ omega(q)^2 * fft(rho / k_F^5) ]

which is the only generalisation that reduces to the original expression when
omega is constant (a constant commutes with the transform). That reduction is
the correctness check, and :func:`_selftest_constant_omega` asserts it.

Reality
-------
rho(-G) = rho(G)* and omega(-G) = -omega(G), so every term above is Hermitian
and the potential is real. ``force_real`` is therefore safe.

Status
------
The formulae are ported verbatim from the branch and the omega -> q.v
substitution is exact for a uniformly moving perturbation. What is NOT
established is whether the underlying expansion is quantitatively valid at the
frequencies a fast projectile probes: at v = 5 a.u. the dominant response is
near q ~ 2v, i.e. omega ~ 50 a.u. The branch was never benchmarked, and neither
was this port beyond the constant-omega reduction. Treat results as exploratory
until they are checked against a Kohn-Sham reference.
"""

from typing import Set

import numpy as np

from dftpy.field import DirectField
from dftpy.functional.functional_output import FunctionalOutput

__all__ = ['NonadiabaticQVPotential', 'NonadiabaticQV']

_PI = np.pi


def _omega_of_q(grid, velocity):
    """omega(q) = q . v on the reciprocal grid, shape (nx, ny, nz)."""
    g = grid.get_reciprocal().g              # (3, nx, ny, nz)
    v = np.asarray(velocity, dtype=float)
    if v.shape != (3,):
        raise ValueError(f"velocity must be a 3-vector, got shape {v.shape}")
    return g[0] * v[0] + g[1] * v[1] + g[2] * v[2]


def NonadiabaticQVPotential(rho: DirectField, velocity, cutoff: float = 1.0e-2,
                            **kwargs) -> DirectField:
    """
    Nonadiabatic Pauli potential with omega = q . v.

    Parameters
    ----------
    rho: DirectField
    velocity: array_like, shape (3,)
        Velocity of the moving perturbation, a.u. For a stopping-power run this
        is the projectile velocity.
    cutoff: float
        Floor on k_F. The potential goes as 1/k_F^n, so without this it
        diverges wherever the density does.
    """
    if rho.rank > 1:
        rho = np.sum(rho, axis=0)

    k_F = np.cbrt(3.0 * _PI ** 2 * rho)
    k_F[k_F < cutoff] = cutoff
    k_F2 = k_F * k_F
    k_F3 = k_F2 * k_F
    k_F32 = np.sqrt(k_F3)
    k_F5 = k_F2 * k_F3

    recip = rho.grid.get_reciprocal()
    q = recip.q.copy()
    omega = _omega_of_q(rho.grid, velocity)

    force_real = np.isrealobj(rho)

    rho_kF_g = (rho / k_F).fft()
    rho_kF2_g = (rho / k_F2).fft()
    rho_kF32_g = (rho / k_F32).fft()
    rho_kF5_g = (rho / k_F5).fft()

    q[0, 0, 0] = 1.0                          # avoid 1/0; zeroed again below
    t1 = 1.0j / 2.0 * _PI ** 3 * omega / q * rho_kF_g
    t2 = 1.0j / 12.0 * _PI ** 3 * omega * q * rho_kF2_g
    t3 = 0.25 * _PI ** 2 * omega ** 2 * (16.0 - _PI ** 2) / q / q * rho_kF32_g
    q[0, 0, 0] = 0.0
    for t in (t1, t2, t3):
        t[0, 0, 0] = 0.0

    # The originally-local omega^2 term, now a reciprocal-space multiplier.
    t4 = _PI ** 2 / 48.0 * (16.0 - 3.0 * _PI ** 2) * omega ** 2 * rho_kF5_g

    v = (t1.ifft(force_real=force_real) / k_F
         + t2.ifft(force_real=force_real) / k_F2
         + t3.ifft(force_real=force_real) / k_F32
         + t4.ifft(force_real=force_real))
    return v


def NonadiabaticQV(rho: DirectField, j: DirectField, calcType: Set[str],
                   velocity=None, **kwargs) -> FunctionalOutput:
    """
    Dynamic-functional wrapper.

    Note this does NOT use the current j: the motion enters through `velocity`,
    not through the induced current, which is what distinguishes it from JP1 and
    WCDHC. `velocity` must be supplied - there is no sensible default, and
    guessing one from the drift <j>/<rho> would silently change the physics.
    """
    if velocity is None:
        raise ValueError(
            "NonadiabaticQV needs the velocity of the moving perturbation, "
            "since omega = q . v. Pass velocity=[vx, vy, vz] in a.u., e.g. "
            "Functional(type='DYNAMIC', name='QV', velocity=[0, 0, 5.0]).")
    functional = FunctionalOutput(name="QV")
    if "V" in calcType:
        functional.potential = NonadiabaticQVPotential(rho, velocity, **kwargs)
    return functional


def _selftest_constant_omega(nr=16, box=10.0, tol=1e-10):
    """
    The generalisation must reduce to the branch's original for constant omega.

    Builds the original expression with a scalar omega and compares against this
    implementation restricted to the same constant, which is the one check that
    the omega -> omega(q) substitution was done consistently.
    """
    from dftpy.grid import DirectGrid

    grid = DirectGrid(lattice=np.eye(3) * box, nr=[nr] * 3, full=True)
    z = np.asarray(grid.r[2])
    rho = DirectField(grid=grid)
    rho[:] = 0.05 * (1.0 + 0.3 * np.cos(2 * np.pi * z / box))

    omega0, cutoff = 0.7, 1.0e-2
    k_F = np.cbrt(3.0 * _PI ** 2 * rho)
    k_F[k_F < cutoff] = cutoff
    k_F2, k_F3 = k_F * k_F, k_F * k_F * k_F
    k_F32, k_F5 = np.sqrt(k_F3), k_F2 * k_F3
    recip = rho.grid.get_reciprocal()
    q = recip.q.copy()
    q[0, 0, 0] = 1.0
    a1 = 1.0j / 2.0 * _PI ** 3 * omega0 / q * (rho / k_F).fft()
    a2 = 1.0j / 12.0 * _PI ** 3 * omega0 * q * (rho / k_F2).fft()
    a3 = 0.25 * _PI ** 2 * omega0 ** 2 * (16.0 - _PI ** 2) / q / q \
        * (rho / k_F32).fft()
    q[0, 0, 0] = 0.0
    for t in (a1, a2, a3):
        t[0, 0, 0] = 0.0
    ref = (a1.ifft(force_real=True) / k_F + a2.ifft(force_real=True) / k_F2
           + a3.ifft(force_real=True) / k_F32)
    ref = ref + _PI ** 2 / 48.0 * (16.0 - 3.0 * _PI ** 2) * omega0 ** 2 \
        * rho / k_F5                                   # the local term

    # same thing through this module, with omega forced constant
    import dftpy.functional.nonadiabatic.qv as _qv
    saved = _qv._omega_of_q
    try:
        _qv._omega_of_q = lambda grid, velocity: np.full(tuple(recip.q.shape),
                                                         omega0)
        got = NonadiabaticQVPotential(rho, [0.0, 0.0, 1.0], cutoff=cutoff)
    finally:
        _qv._omega_of_q = saved

    err = float(np.abs(np.asarray(got) - np.asarray(ref)).max())
    scale = float(np.abs(np.asarray(ref)).max())
    assert err <= tol * max(scale, 1.0), (
        f"constant-omega reduction failed: max|diff| = {err:.3e} "
        f"(scale {scale:.3e})")
    return err, scale
