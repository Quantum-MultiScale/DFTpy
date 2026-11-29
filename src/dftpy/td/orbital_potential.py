"""Scalar potential consistent with an orbital Hamiltonian.

The real-time propagator applies ``-1/2 ∇²`` itself. That operator is the von
Weizsäcker kinetic energy, evaluated the same way as the ground-state
functional (no Gaussian smear). The density-functional ``v_vW`` must not also
sit in the scalar potential.
"""

from dftpy.functional.kedf.vw import vonWeizsackerPotential


class PotentialWithoutVW:
    """Subtract the unsmeared von Weizsäcker potential from a functional."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, rho, calcType=("V",), **kwargs):
        out = self._inner(rho, calcType=calcType, **kwargs)
        if "V" in calcType and getattr(out, "potential", None) is not None:
            out.potential = out.potential - vonWeizsackerPotential(rho, sigma=None)
        return out
