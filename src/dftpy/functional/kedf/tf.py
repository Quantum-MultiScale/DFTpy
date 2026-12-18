# Collection of local and semilocal functional

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import expit, roots_legendre

from dftpy.functional.functional_output import FunctionalOutput
from dftpy.math_utils import PowerInt
from dftpy.time_data import timer
from dftpy.field import DirectField

__all__ = ['TF', 'ThomasFermiStress', 'TTF']


def ThomasFermiPotential(rho):
    """
    The Thomas-Fermi Potential
    """
    factor = (3.0 / 10.0) * (5.0 / 3.0) * (3.0 * np.pi ** 2) ** (2.0 / 3.0)
    pot = factor * np.cbrt(rho * rho)
    # pot = rho * rho
    # pot = np.cbrt(pot, out = pot)
    # pot = np.multiply(factor, pot, out = pot)
    # pot = rho ** (2.0 / 3.0) * factor
    # return (3.0/10.0)*(5.0/3.0)*(3.0*np.pi**2)**(2.0/3.0)*np.abs(rho)**(2.0/3.0)
    return pot


def ThomasFermiEnergyDensity(rho):
    """
    The Thomas-Fermi EnergyDensity
    """
    # edens = (3.0/10.0)*(3.0*np.pi**2)**(2.0/3.0)*np.abs(rho)**(5.0/3.0)
    # edens = np.cbrt(rho * rho * rho * rho * rho)
    edens = PowerInt(rho, 5, 3)
    edens *= (3.0 / 10.0) * (3.0 * np.pi ** 2) ** (2.0 / 3.0)
    return edens


def ThomasFermiEnergy(rho):
    """
    The Thomas-Fermi Energy
    """
    return ThomasFermiEnergyDensity(rho).integral()


def ThomasFermiF(rho):
    ctf = 0.3 * (3.0 * np.pi * np.pi) ** (2.0 / 3.0)
    return 10.0 / 9.0 * ctf / np.cbrt(rho)


def ThomasFermiStress(rho, x=1.0, energy=None, **kwargs):
    """
    The Thomas-Fermi Stress
    """
    if energy is None:
        energy = TF(rho, x=x, calcType={"E"}).energy
    Etmp = -2.0 / 3.0 * energy / rho.grid.volume
    stress = np.zeros((3, 3))
    for i in range(3):
        stress[i, i] = Etmp
    return stress


@timer()
def TF(rho, x=1.0, calcType={"E", "V"}, split=False, **kwargs):
    OutFunctional = FunctionalOutput(name="TF")
    if "E" in calcType or "D" in calcType:
        energydensity = ThomasFermiEnergyDensity(rho)
        ene = energydensity.integral()
        OutFunctional.energy = ene * x
        if 'D' in calcType:
            OutFunctional.energydensity = energydensity
    if "V" in calcType:
        pot = ThomasFermiPotential(rho)
        OutFunctional.potential = pot * x
    if "V2" in calcType:
        v2rho2 = ThomasFermiF(rho)
        OutFunctional.v2rho2 = v2rho2 * x
    return OutFunctional


@timer()
def TTF(rho, x=1.0, calcType={"E", "V"}, temperature=1E-3, temperature0=None, **kwargs):
    """Thermal correction to TF. Temperatures are k_B T in Hartree."""
    out = FunctionalOutput(name="TTF")
    if temperature0 is not None:
        # Keep the explicitly requested legacy approximation for reproducibility.
        if "D" in calcType:
            raise AttributeError("temperature0 does not support energy density")
        if "E" in calcType:
            out.energy = TemperatureTFEnergy_old(rho, temperature0) * x
        if "V" in calcType:
            out.potential = _legacy_temperature_tf_potential(rho, temperature0) * x
        return out

    if "E" in calcType or "D" in calcType:
        density = TemperatureTFEnergyDensity(rho, temperature) * x
        out.energy = density.integral()
        if "D" in calcType:
            out.energydensity = density
    if "V" in calcType:
        out.potential = TemperatureTFPotential(rho, temperature) * x
    return out


@lru_cache(maxsize=1)
def _thermal_tf_table():
    """Invert the ideal-gas density once for all temperatures.

    Write z = n (2 pi / T)**(3/2) / 2 and y = log(z). Tabulate the
    dimensionless free-energy correction h = (f_T - f_0)/(n T).
    The slope follows from df_T/dn = mu, so h + dh/dy = (mu - E_F)/T.
    """
    eta = np.r_[np.linspace(-18., 20., 1901), np.geomspace(20., 160., 601)[1:]]
    # p = k/sqrt(2T). Below the quadrature interval the occupation is
    # one to machine precision. Above it the occupation is negligible.
    nodes, weights = roots_legendre(320)
    lo = np.sqrt(np.maximum(eta - 40., 0.))
    half = (np.sqrt(eta + 40.) - lo) / 2
    p = lo[:, None] + half[:, None] * (1 + nodes)
    p2 = p**2
    integrand = weights * p2 * expit(eta[:, None] - p2)
    i2 = lo**3 / 3 + half * integrand.sum(axis=1)
    i4 = lo**5 / 5 + half * (integrand * p2).sum(axis=1)

    y = np.log(4 * i2 / np.sqrt(np.pi))
    ef = (3 * i2)**(2/3)  # E_F / T
    pressure = 2 * i4 / (3 * i2)  # P / (n T)
    h = eta - pressure - 0.6 * ef
    slope = pressure - 0.4 * ef
    # Join the asymptotic forms with matching values and first derivatives.
    h[0], slope[0] = _dilute(y[0])
    h[-1], slope[-1] = _degenerate(y[-1])
    return CubicHermiteSpline(y, h, slope, extrapolate=False)


def _dilute(y):
    """Classical limit plus the first Fermi virial correction."""
    ef = (3 * np.sqrt(np.pi) / 4)**(2/3) * np.exp(2*y/3)
    virial = np.exp(y) / 2**2.5
    return y - 1 + virial - 0.6 * ef, 1 + virial - 0.4 * ef


def _degenerate(y):
    """Sommerfeld limit, avoiding subtraction of two large cold terms."""
    theta = (4 / (3 * np.sqrt(np.pi)))**(2/3) * np.exp(-2*y/3)
    linear = -np.pi**2 / 4 * theta
    cubic = np.pi**4 / 80 * theta**3
    return linear + cubic, -2/3 * linear - 2 * cubic


def _thermal_tf(rho, temperature, potential):
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Temperature must be finite and nonnegative")
    if temperature == 0:
        return np.zeros_like(rho)

    # Regularize log(0) only for the potential. The vacuum energy is zero.
    n = np.asarray(rho, dtype=float)
    y = (np.log(np.maximum(n, np.finfo(float).tiny))
         + 1.5 * (np.log(2*np.pi) - np.log(temperature)) - np.log(2.))
    table = _thermal_tf_table()
    result = table(y)
    if potential:
        result += table(y, 1)
    for mask, limit in ((y < table.x[0], _dilute), (y > table.x[-1], _degenerate)):
        if mask.any():
            h, slope = limit(y[mask])
            result[mask] = h + slope if potential else h
    result *= temperature
    if not potential:
        result *= np.maximum(n, 0.)
    return DirectField(grid=rho.grid, griddata_3d=result)


def TemperatureTFPotential(rho: DirectField, temperature: float) -> DirectField:
    """Return mu(n,T) - E_F(n), the thermal correction to the TF potential."""
    return _thermal_tf(rho, temperature, potential=True)


def TemperatureTFEnergyDensity(rho: DirectField, temperature: float) -> DirectField:
    """Return f_T(n) - f_0(n), with f_T(0) = 0."""
    return _thermal_tf(rho, temperature, potential=False)


def TemperatureTFEnergy(rho: DirectField, temperature: float) -> float:
    """Return the thermal correction to the TF Helmholtz free energy."""
    return TemperatureTFEnergyDensity(rho, temperature).integral()


def _legacy_temperature_tf_potential(rho: DirectField, temperature: float) -> DirectField:
    '''
    Temperature dependent Thomas-Fermi potential
    Parameters
    ----------
    rho
    temperature: in Hartree

    Returns
    -------

    '''
    v_tf = ThomasFermiPotential(rho)
    theta = temperature / v_tf
    theta_cut = 1.36
    a = [
        0.016,
        -0.957,
        -0.293,
        0.209
    ]
    c = 0.752252778063675
    mask = theta >= theta_cut
    potential = np.zeros_like(theta)
    temp = np.ones_like(theta)
    for i in range(4):
        temp *= theta
        potential += a[i] * temp
    potential *= v_tf

    temp = 1.0 / PowerInt(theta, 3, 2)
    potential[mask] = temperature * (np.log(c * temp[mask]) + np.log(1 + c * temp[mask] / 2.0 ** 1.5))
    potential[mask] -= v_tf[mask]

    return potential


def TemperatureTFEnergy_old(rho: DirectField, temperature: float) -> float:
    '''
    Temperature dependent Thomas-Fermi energy
    Parameters
    ----------
    rho
    temperature: in Hartree

    Returns
    -------

    '''
    v_tf = ThomasFermiPotential(rho)
    theta = temperature / v_tf
    v_tf_t = _legacy_temperature_tf_potential(rho, temperature)+v_tf
    ene_den = v_tf_t * rho
    ene_den += -2 * np.sqrt(2) / 3 / np.pi ** 2 * temperature ** 2.5 / PowerInt(theta, 5, 2) * np.sqrt(
        0.16 + PowerInt(theta, 2)) / (1.0 - 0.14 * (np.exp(-theta) - np.exp(-3.68 * theta)))
    energy = ene_den.integral()

    energy -= ThomasFermiEnergy(rho)

    return energy
