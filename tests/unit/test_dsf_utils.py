"""Unit tests for DSF utilities (Gaussian envelope, FD factor, cos_q_r)."""

import numpy as np
import pytest

from dftpy.grid import DirectGrid
from dftpy.field import DirectField
from dftpy.mpi.mpi import MP, SerialComm
from dftpy.td.dsf_utils import (
    build_shell_masks,
    chi_from_response,
    cos_q_r,
    delta_rho_cosine,
    drive_q_cart_z_commensurate,
    fft_coeffs_at_indices,
    fluctuation_dissipation_S,
    gaussian_impulse,
    gaussian_broaden_axis,
    list_shell_g_points,
    q_carts_from_targets,
    subtract_delta_rho_baseline,
    perturbation_coupling,
)


def test_gaussian_impulse_normalized_integral():
    tw = 0.5
    dt = 0.01
    t = np.arange(-20.0, 20.0, dt)
    g = gaussian_impulse(t, tw, t0=0.0, normalize=True)
    # NumPy 2 renamed trapz to trapezoid; 3.9/3.10 CI still has the old name.
    integrate = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    integral = integrate(g, t)
    assert integral == pytest.approx(1.0, rel=1e-3)


def test_fluctuation_dissipation_small_omega():
    omega = np.array([1e-8, 0.5, 1.0])
    T = 0.1
    im_chi = np.array([-1.0, -0.5, -0.3])
    S = fluctuation_dissipation_S(omega, im_chi, T)
    assert np.all(np.isfinite(S))
    wide = fluctuation_dissipation_S(np.array([-80.0, 80.0]), np.array([0.1, -0.1]), T)
    assert np.all(np.isfinite(wide))


def test_cos_q_r_periodicity():
    lat = np.diag([8.0, 8.0, 8.0])
    grid = DirectGrid(lat, nr=[16, 16, 16], full=False)
    q = 2 * np.pi / 8.0 * np.array([1.0, 0.0, 0.0])
    f = cos_q_r(grid, q)
    assert np.max(np.abs(f)) <= 1.0 + 1e-12


def test_drive_q_z_commensurate_h64_scale():
    L = 4.75 / 1.8897261254588854  # H64 primitive side ~ bohr
    q_tgt = 1.0 / 1.8897261254588854  # ~1 inv Ang
    qz, cart = drive_q_cart_z_commensurate(L, q_tgt)
    assert cart[0] == 0.0 and cart[1] == 0.0
    assert qz == pytest.approx(cart[2])

def test_q_carts_distinct_for_h64_shells_mesh():
    from dftpy.mpi.mpi import MP, SerialComm

    L = 8.976199091972408
    grid = DirectGrid(
        lattice=np.diag([L, L, L]), nr=[30, 30, 30], full=True, mp=MP(comm=SerialComm())
    )
    qs = [0.6999828371452638, 0.9899252217192296]
    carts = q_carts_from_targets(grid, qs, axis="mesh")
    assert np.linalg.norm(carts[0] - carts[1]) > 1e-4


def test_gaussian_broaden_axis_spreads_delta_peak():
    x = np.linspace(0.0, 1.0, 2001)
    y = np.zeros_like(x)
    y[1000] = 1.0
    yb = gaussian_broaden_axis(y, x, 0.02)
    assert float(yb[1000]) < 1.0
    assert float(yb.sum()) == pytest.approx(1.0, rel=0.05)


def test_subtract_delta_rho_baseline_removes_tail_plateau():
    dt = 0.01
    n = 500
    t = np.arange(n) * dt
    tw = 0.2
    pulse = np.exp(-0.5 * (t / tw) ** 2)
    drift = 3.5 * (1.0 - np.exp(-t / 50.0))
    y = pulse + drift
    y_tail = subtract_delta_rho_baseline(y, dt, tw=tw, reference="tail")
    assert float(np.real(np.mean(y_tail[t > 5 * tw]))) == pytest.approx(0.0, abs=0.08)
    y0 = subtract_delta_rho_baseline(y, dt, reference="initial")
    assert float(np.real(y0[0])) == pytest.approx(0.0, abs=1e-12)


def test_chi_from_response_flat_when_proportional_to_drive():
    """If δρ(t) ∝ g(t), χ(ω) is flat (same envelope as δV)."""
    dt = 0.01
    tw = 0.2
    v0 = 1.0e-3
    n = 2000
    times = (np.arange(n) + 0.5) * dt
    g = gaussian_impulse(times, tw, t0=0.0, normalize=True)
    chi_target = 0.8 - 0.15j
    c_shell = 1.0 + 0.0j
    dr = chi_target * c_shell * v0 * g
    omega, chi_w, _ = chi_from_response(
        dr,
        g,
        v0,
        dt,
        c_shell,
        time_damp_gamma=3e-5,
        subtract_t0=False,
        drive_mode="envelope_ft",
    )
    keep = np.abs(omega) > 0.02
    assert np.allclose(chi_w[keep], chi_target, rtol=0.05, atol=0.05)


def test_eq3_fft_symmetric_uses_conjugate_partner():
    from dftpy.mpi.mpi import MP, SerialComm
    from dftpy.td.dsf_utils import (
        _fft_coeff_at_index,
        build_eq3_fft_index_pairs_from_targets,
        delta_rho_eq3_fft_symmetric,
    )

    lat = np.diag([8.0, 8.0, 8.0])
    grid = DirectGrid(
        lat, nr=[16, 16, 16], full=True, mp=MP(comm=SerialComm())
    )
    qz, q_cart = drive_q_cart_z_commensurate(8.0, 2 * np.pi / 8.0)
    rng = np.random.default_rng(0)
    data = rng.standard_normal(grid.nr)
    dr = DirectField(grid=grid, rank=1, griddata_3d=data, cplx=False)
    _, pairs = build_eq3_fft_index_pairs_from_targets(
        grid, [float(qz)], axis="z"
    )
    ip, im = pairs[0]
    c_g = _fft_coeff_at_index(dr.fft(), *ip)
    proj = delta_rho_eq3_fft_symmetric(dr.fft(), ip, im)
    if im is None:
        assert proj == pytest.approx(4.0 * float(np.real(c_g)), rel=1e-10)
    else:
        c_m = _fft_coeff_at_index(dr.fft(), *im)
        assert proj == pytest.approx(2.0 * float(np.real(c_g + c_m)), rel=1e-10)


def test_list_shell_g_points_and_raw_fft_coeff():
    """Full |G| star, and gathered coeffs match direct indexing."""
    lat = np.diag([8.0, 8.0, 8.0])
    grid = DirectGrid(lat, nr=[12, 12, 12], full=True, mp=MP(comm=SerialComm()))
    rg = grid.get_reciprocal()
    q = float(np.linalg.norm(rg.g[:, 1, 0, 0]))
    pts = list_shell_g_points(rg, [q], half_width=1e-6, use_mask=False)
    assert len(pts) == 6  # ±e_x, ±e_y, ±e_z
    rho = DirectField(grid=grid, griddata_3d=np.ones(grid.nr), cplx=False)
    idx = np.asarray([[p["gi"], p["gj"], p["gk"]] for p in pts], dtype=int)
    got = fft_coeffs_at_indices(rho.fft(), idx)
    direct = np.asarray(rho.fft(), dtype=np.complex128)
    for n, (gi, gj, gk) in enumerate(idx):
        assert got[n] == pytest.approx(direct[gi, gj, gk])


def test_build_shell_masks_nonempty():
    lat = np.diag([6.0, 6.0, 6.0])
    grid = DirectGrid(lat, nr=[12, 12, 12], full=False)
    rg = grid.get_reciprocal()
    qs = rg.q[rg.mask]
    targets = [float(qs[qs > 1e-9].min())]
    masks, q_eff = build_shell_masks(rg, targets, half_width=0.2, use_mask=True)
    assert len(masks) == 1
    assert np.any(masks[0])
