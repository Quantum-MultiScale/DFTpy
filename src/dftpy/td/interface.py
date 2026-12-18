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


def stopping_propagation_functional(config, gs_evaluator):
    """Named ``[KEDF]`` for the real-time step.

    An OESCF ground state leaves only von Weizsäcker on ``gs_evaluator``.
    """
    from dftpy.constants import ENERGY_CONV
    from dftpy.functional import Functional, TotalFunctional

    parts = {
        key: func
        for key, func in gs_evaluator.funcDict.items()
        if getattr(func, "type", None) != "KEDF"
    }
    kedf_config = config["KEDF"].copy()
    for key in ("temperature", "temperature0"):
        if kedf_config.get(key):
            kedf_config[key] = float(kedf_config[key]) * ENERGY_CONV["eV"]["Hartree"]
    parts["KineticEnergyFunctional"] = Functional(
        type="KEDF", name=kedf_config["kedf"], **kedf_config)
    return TotalFunctional(**parts)


def config_for_ground_state(config):
    """Same config, with ``Optdensity`` included so the density is optimized."""
    task = config["JOB"]["task"]
    if "Optdensity" in task:
        return config
    new = dict(config)
    job = dict(config["JOB"])
    job["task"] = f"{task} Optdensity"
    new["JOB"] = job
    return new


def DSFRunner(config, rho0, E_v_Evaluator):
    """Ground-state density in, raw delta rho_q(t) binaries out."""
    from dftpy.td.dsf_runner import DSFRunner as _DSFRunner

    runner = _DSFRunner.from_config(config, rho0, E_v_Evaluator)
    sprint("Start dynamic structure factor.")
    runner()
    sprint("Dynamic structure factor done.")
    return runner


def StoppingPowerRunner(config, rho0, E_v_Evaluator, ions=None):
    """Fly the ``[PROJECTILE]`` through a ground-state density."""
    from dftpy.td.stopping_runner import StoppingRunner

    runner = StoppingRunner.from_config(
        config, rho0, E_v_Evaluator, ions=ions)
    sprint('Start stopping power propagation.')
    runner()
    sprint('Stopping power propagation done.')
    return runner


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
