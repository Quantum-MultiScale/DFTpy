"""
Entry points for the ``[JOB] task`` values that :mod:`dftpy.td` implements.

Each runner here is a thin wrapper that turns a config into the class doing
the work. ``task = Lanczos`` reaches ``LanczosRunner``, which hands over to
:mod:`dftpy.td.lanczos_runner`.
"""
import os
import os.path

import numpy as np

from dftpy.formats import io
from dftpy.mpi import sprint
from dftpy.td.casida import Casida
from dftpy.td.hamiltonian import Hamiltonian


def CasidaRunner(config, rho0, E_v_Evaluator):
    numeig = config["CASIDA"]["numeig"]
    outfile = config["TD"]["outfile"]
    diagonalize = config["CASIDA"]["diagonalize"]
    tda = config["CASIDA"]["tda"]

    if diagonalize:
        potential = E_v_Evaluator(rho0, calcType={'V'}).potential
        hamiltonian = Hamiltonian(potential)
        sprint('Start diagonalizing Hamiltonian.')
        eigs, psi_list = hamiltonian.diagonalize(numeig)
        sprint('Diagonalizing Hamiltonian done.')
    else:
        raise Exception("diagonalize must be true.")

    E_v_Evaluator.UpdateFunctional(keysToRemove=['HARTREE', 'PSEUDO'])
    casida = Casida(rho0, E_v_Evaluator)

    sprint('Start building matrix.')
    casida.build_matrix(numeig, eigs, psi_list, build_ab=tda)
    sprint('Building matrix done.')

    if tda:
        omega, f = casida.tda()
    else:
        omega, f, x_minus_y_list = casida()

    with open(outfile, 'w') as fw:
        for i in range(len(omega)):
            fw.write('{0:15.8e} {1:15.8e}\n'.format(omega[i], f[i]))

    # if save_eigenvectors:
    #    if not os.isdir(ev_path):
    #        os.mkdir(ev_path)
    #    i = 0
    #    for x_minus_y in x_minus_y_list:
    #        with open('{0:s}/x_minus_y{1:d}',format(ev_path, i), 'w') as fw:


def DiagonalizeRunner(config, field, ions, E_v_Evaluator):
    numeig = config["CASIDA"]["numeig"]
    eigfile = config["TD"]["outfile"]
    direct_to_psi = './xsf'

    potential = E_v_Evaluator(field, calcType={'V'}).potential
    hamiltonian = Hamiltonian(potential)
    sprint('Start diagonalizing Hamiltonian.')
    eigs, psi_list = hamiltonian.diagonalize(numeig)
    sprint('Diagonalizing Hamiltonian done.')

    np.savetxt(eigfile, eigs, fmt='%15.8e')

    if not os.path.isdir(direct_to_psi):
        os.mkdir(direct_to_psi)
    for i in range(len(eigs)):
        io.write('{0:s}/psi{1:d}.xsf'.format(direct_to_psi, i), ions, psi_list[i])

def LanczosRunner(config, rho0, ions=None, E_v_Evaluator=None):
    """
    Lanczos linear response for orbital-free TDDFT.

    Entry point for ``task = Lanczos``. Thin wrapper around
    :class:`dftpy.td.lanczos_runner.LanczosRunner`, which builds the same
    Hamiltonian a real-time run would propagate in and returns the whole
    dipole spectrum as sticks, with no excited state ever formed.

    Driven by the ``[LANCZOS]`` config section. ``rho0`` must be a CONVERGED
    ground-state density - this task does not optimize it, and an unconverged
    one is not a stationary state of its own Hamiltonian.

    Parameters
    ----------
    config: dict
        Needs [LANCZOS] and [TD] outfile; [KEDF2] for ``route = nonlocal``.
    rho0: DirectField
        Converged ground-state density.
    ions: Ions
        Only used by ``d_block``, which puts oscillators on the atoms.
    E_v_Evaluator: AbstractFunctional
        Total functional. Its KEDF must be the PAULI part: with
        psi = sqrt(rho) the laplacian in the Hamiltonian supplies von
        Weizsacker, so a KEDF carrying its own vW counts it twice.

    Returns
    -------
    LanczosRunner
        The runner, so ``.results`` and ``.lz`` stay accessible afterwards.
    """
    from dftpy.td.lanczos_runner import LanczosRunner as _LanczosRunner

    runner = _LanczosRunner.from_config(config, rho0, ions, E_v_Evaluator)
    sprint('Start Lanczos linear response.')
    runner()
    sprint('Lanczos linear response done.')
    return runner


def EhrenfestRunner(config, ions, rho0, E_v_Evaluator):
    """
    Ehrenfest molecular dynamics: ions move while the electrons are propagated.

    Entry point for ``task = Ehrenfest``. Unlike Born-Oppenheimer MD the density
    is *not* re-minimised at each ionic step, so the electrons may lag behind the
    ions and carry a current - which is what allows electronic excitation.

    Driven by the ``[EHRENFEST]`` config section. The two time steps must satisfy
    ``dt_ion = nsub * dt_elec``; ``nsub`` is derived and an inconsistent pair
    raises, because getting this wrong does not fail loudly - it silently stops
    being Ehrenfest dynamics.

    Parameters
    ----------
    config: dict
        Needs [EHRENFEST].
    ions: Ions
        The ionic configuration.
    rho0: DirectField
        Converged ground-state density at the initial ion positions.
    E_v_Evaluator: AbstractFunctional
        Total functional. NOTE: its KEDF is modified in place (vW removed, since
        the laplacian in the Hamiltonian supplies it). Do not reuse the same
        object for a Born-Oppenheimer run.

    Returns
    -------
    EhrenfestCalculator
        The calculator, so ``.time``, ``.rho`` and ``.n_electron_steps`` remain
        accessible after the run.
    """
    from ase.io.trajectory import Trajectory
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    from dftpy.td.ehrenfest import EhrenfestCalculator

    c = config["EHRENFEST"]
    atoms = ions.to_ase() if hasattr(ions, 'to_ase') else ions

    calc = EhrenfestCalculator.from_config(config, rho0, E_v_Evaluator)
    atoms.calc = calc

    if c["temperature"] > 0:
        MaxwellBoltzmannDistribution(atoms, temperature_K=c["temperature"])

    dyn = VelocityVerlet(atoms, timestep=calc.dt_ion_ase) # We could use other ASE MD
    if c["trajfile"]:
        dyn.attach(Trajectory(c["trajfile"], 'w', atoms).write, interval=1)

    fh = open(c["logfile"], 'w') if c["logfile"] else None
    if fh:
        fh.write("# time(au)  Epot(eV)  Ekin(eV)  Etot(eV)  N_elec\n")

    def _log(a=atoms):
        epot = a.get_potential_energy()
        ekin = a.get_kinetic_energy()
        line = (f"{a.info['dftpy_time_au']:14.6f} {epot:16.8f} {ekin:14.8f} "
                f"{epot + ekin:16.8f} {a.info['dftpy_nelec']:14.8f}")
        sprint(line)
        if fh:
            fh.write(line + "\n"); fh.flush()

    dyn.attach(_log, interval=1)
    sprint('Start Ehrenfest dynamics.')
    sprint("# time(au)  Epot(eV)  Ekin(eV)  Etot(eV)  N_elec")
    dyn.run(c["nsteps"])
    sprint('Ehrenfest dynamics done.')
    if fh:
        fh.close()
    return calc


# def SternheimerRunner(config, rho0, E_v_Evaluator):
#     outfile = config["TD"]["outfile"]
#
#     sternheimer = Sternheimer(rho0, E_v_Evaluator)
#     eigs, psi_list = sternheimer.hamiltonian.diagonalize(2)
#     sternheimer.grid.full = True
#     omega = np.linspace(0.0, 0.5, 26)
#     f = sternheimer(psi_list[1], omega, 0)
#     # f = omega
#     # sternheimer(psi_list[1], 1e-4, 0.01)
#
#     with open(outfile, 'w') as fw:
#         for i in range(len(omega)):
#             fw.write('{0:15.8e} {1:15.8e}\n'.format(omega[i], f[i]))
