"""Remove the orbital von Weizsäcker potential from a density functional.

The real-time propagator advances ``ψ = √ρ`` with ``-½∇²ψ + vψ``. That
Laplacian is the von Weizsäcker kinetic energy, so ``v`` must not contain it
a second time.

``PotentialWithoutVW`` evaluates the functional it wraps and subtracts
``vonWeizsackerPotential(ρ, sigma=None)``. The subtraction is unsmeared, which
matches a propagator with ``kinetic_sigma = 0``. Only the potential is
changed. The energy stored on the functional output is left as the functional
computed it.

For TFvW, ``y`` is the prefactor of this same potential. With no Gaussian
smear, ``y = 0`` produces the same potential. It also drops the von
Weizsäcker energy, and it removes the potential at whatever smear the
functional was built with.

For Wang–Teter, LMGP, HC, and the other nonlocal functionals, ``y`` also
enters the nonlocal kernel. Setting ``y = 0`` changes that kernel. This
wrapper leaves the kernel alone and subtracts the orbital von Weizsäcker
potential from the finished scalar potential.
"""

from dftpy.functional.kedf.vw import vonWeizsackerPotential


class PotentialWithoutVW:
    """Subtract the unsmeared von Weizsäcker potential from a functional.

    The wrapped functional is evaluated as built. ``vonWeizsackerPotential``
    with ``sigma=None`` is then removed from the potential only. For an
    unsmeared TFvW this potential matches ``y = 0``. Nonlocal kernels are
    left unchanged. The module docstring spells out that distinction.
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, rho, calcType=("V",), **kwargs):
        out = self._inner(rho, calcType=calcType, **kwargs)
        if "V" in calcType and getattr(out, "potential", None) is not None:
            out.potential = out.potential - vonWeizsackerPotential(rho, sigma=None)
        return out
