"""
Kohn-Sham ion forces for an orbital-free Ehrenfest run.

NOTE: this overlaps with functionality now built into
:class:`dftpy.td.ehrenfest.EhrenfestCalculator`, which takes ``qepy_calculator=``
directly and exposes :func:`dftpy.td.ehrenfest.ks_forces`. Prefer those inside a
propagation. This wrapper is a convenient handle when you want the KS forces on
their own, outside one.
"""

import numpy as np

__all__ = ['KS_Forces']


class KS_Forces:
    """
    Ion forces in eV/A from a Kohn-Sham calculator, at given positions.

    Parameters
    ----------
    qepy_calculator: ase Calculator
        Usually ``qepy.calculator.QEpyCalculator``.
    atoms: ase.Atoms
        Reference structure. Never modified.

    Notes
    -----
    Two things this class is careful about, both of which fail silently.

    **It never rebinds the caller's ``atoms.calc``.** Doing that mid-run would
    swap the EhrenfestCalculator out of a live ASE dynamics object for the
    Kohn-Sham one, and the trajectory would quietly become Born-Oppenheimer MD
    with no error anywhere. All work happens on a copy.

    **No unit conversion is applied, deliberately.** Every ASE calculator
    returns forces in eV/A by contract, and QEpyCalculator has already converted
    from the Ry/au that Quantum ESPRESSO prints internally. Measured on H8: QE
    printed [0.15864, -0.06834, -0.02380] Ry/au while ``get_forces()`` returned
    [4.07876, -1.75697, -0.61187] - a ratio of exactly 25.711, which is
    ``FORCE_CONV["Ry/Bohr"]["eV/A"]``. Applying that factor here would make the
    forces 25.7x too large. Contrast DFTpy's own ``evaluator.get_forces()``,
    which DOES return Ha/bohr and does need converting.
    """

    def __init__(self, qepy_calculator, atoms):
        self.qepy_calculator = qepy_calculator
        self.atoms = atoms

    def _at(self, positions):
        atoms = self.atoms.copy()
        if positions is not None:
            atoms.positions = np.asarray(positions, dtype=float)
        atoms.calc = self.qepy_calculator
        return atoms

    def get_forces(self, positions=None):
        """Forces in eV/A. ``positions`` in Angstrom; defaults to the stored ones."""
        return np.asarray(self._at(positions).get_forces())

    def get_potential_energy(self, positions=None):
        """Energy in eV, from the same SCF that :meth:`get_forces` triggers."""
        return float(self._at(positions).get_potential_energy())
