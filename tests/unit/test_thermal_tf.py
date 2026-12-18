"""Finite-temperature Thomas-Fermi regression tests (atomic units)."""
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from dftpy.field import DirectField
from dftpy.functional import Functional
from dftpy.functional.kedf.tf import TTF, ThomasFermiPotential
from dftpy.grid import DirectGrid


class TestThermalTF(unittest.TestCase):
    def setUp(self):
        self.grid = DirectGrid(np.eye(3) * 4, nr=[4, 4, 4])
        self.rho = DirectField(grid=self.grid)

    def test_ideal_gas(self):
        # Independent momentum integrals for n and the grand potential.
        for t in (0.03, 0.46):
            ke = Functional(type="KEDF", name="TFvW", temperature=t)
            for eta in (-6., -0.58, 0., 3., 12., 50.):
                def moment(fn):
                    return quad(lambda k: k*k * fn(eta - k*k/(2*t)),
                                0., np.inf, epsabs=1e-14, epsrel=1e-12)[0] / np.pi**2

                n = moment(expit)
                pressure = t * moment(lambda a: np.logaddexp(0., a))
                self.rho[:] = n
                out = ke(self.rho)
                np.testing.assert_allclose(out.potential / t, eta, atol=2e-8, rtol=0.)
                self.assertAlmostEqual(out.energy / (self.grid.volume * n * t),
                                       eta - pressure / (n*t), delta=2e-9)

    def test_derivative_across_former_switch(self):
        t = 0.46
        n = (2*t/1.36)**1.5 / (3*np.pi**2)
        self.rho[:] = n
        self.rho[0] *= 0.5
        self.rho[1] *= 2.
        step = self.rho * 1.e-5
        out = TTF(self.rho, temperature=t, calcType={"E", "D", "V"})
        self.assertAlmostEqual(out.energydensity.integral(), out.energy)
        diff = (TTF(self.rho + step, temperature=t, calcType={"E"}).energy
                - TTF(self.rho - step, temperature=t, calcType={"E"}).energy)
        np.testing.assert_allclose(diff, 2 * (step * out.potential).integral(), rtol=1e-8)

    def test_limits(self):
        self.rho[:] = 0.03
        ef = ThomasFermiPotential(self.rho)
        t = 1.e-6
        cold = TTF(self.rho, temperature=t)
        np.testing.assert_allclose(cold.potential/t**2, -np.pi**2/(12*ef))
        zero = TTF(self.rho, temperature=0.)
        self.assertEqual(zero.energy, 0.)
        np.testing.assert_array_equal(zero.potential, 0.)
        self.rho[:] = 1.e-16
        gas = TTF(self.rho, temperature=1.)
        np.testing.assert_allclose(gas.potential + ThomasFermiPotential(self.rho),
                                   np.log(1.e-16 * (2*np.pi)**1.5 / 2))
        self.rho[:] = 0.
        vacuum = TTF(self.rho, temperature=1.)
        self.assertEqual(vacuum.energy, 0.)
        self.assertTrue(np.all(np.isfinite(vacuum.potential)))

    def test_minimization_across_former_switch(self):
        # Choose an external field for which a prescribed density solves
        # the Euler equation. Obtain mu independently at each distinct n.
        from scipy.optimize import brentq
        from dftpy.functional.external_potential import ExternalPotential
        from dftpy.functional.kedf.vw import vonWeizsackerPotential
        from dftpy.functional.total_functional import TotalFunctional
        from dftpy.optimization import Optimization

        t = 0.46
        length = (14 * 4*np.pi * 2**3 / 3)**(1/3)
        grid = DirectGrid(np.eye(3) * length, nr=[16]*3)
        guess = DirectField(grid=grid)
        guess[:] = 14 / grid.volume
        target = guess * (1 + 0.55*np.cos(np.arange(16) * 2*np.pi/16))

        def density(mu):
            return quad(lambda k: k*k * expit((mu - k*k/2)/t),
                        0., np.inf, epsabs=1.e-12)[0] / np.pi**2

        mu = [brentq(lambda m: density(m) - n, -5., 5.) for n in target[0, 0, :]]
        ext = ExternalPotential(v=-vonWeizsackerPotential(target) - np.array(mu))
        ke = Functional(type="KEDF", name="TFvW", temperature=t)
        opt = Optimization(EnergyEvaluator=TotalFunctional(KE=ke, EXT=ext),
                           optimization_options={"econv": 1.e-12, "maxiter": 80})
        result = opt.optimize_rho(guess_rho=guess)
        self.assertLess(np.linalg.norm(result-target) / np.linalg.norm(target), 1.e-5)
