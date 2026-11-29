"""
Confirm whether χ post-processing needs a factor i beyond δρ̃/δṼ.

Tests:
1. Frequency-domain round trip: if δρ̃ = χ̃ δṼ (same NumPy FFT convention), division
   must recover χ̃ with no extra phase (no damping, no t0 subtraction).
2. Time-domain convolution with a causal kernel h(t): χ̃ = h̃ and ρ = V ⊗ h.
3. Retarded parity χ(-ω) ≈ χ*(ω) for transforms of real time signals (on |ω| > 0).
"""

from __future__ import annotations

import numpy as np

from dftpy.td.dsf_utils import chi_from_response, fft_eiwt, gaussian_impulse


def _ifft_freq_to_time(x_w: np.ndarray) -> np.ndarray:
    """Inverse of ``fftshift(fft_eiwt)``."""
    return np.fft.fft(np.fft.ifftshift(x_w)) / x_w.size


def test_frequency_domain_round_trip_no_extra_phase():
    """Embedded χ̃ = (ω₀−ω−iη)⁻¹ must be recovered by δρ̃/δṼ with phase=1."""
    dt = 0.02
    n = 4096
    t_mid = (np.arange(n, dtype=np.float64) + 0.5) * dt
    v0 = 2.0e-3
    c_shell = 0.95 - 0.1j
    g = gaussian_impulse(t_mid, tw=0.25, t0=0.0, normalize=True)

    omega = np.fft.fftshift(np.fft.fftfreq(n, d=dt) * 2 * np.pi)
    w0 = 0.35
    eta = 0.08
    chi_true = 1.0 / (w0 - omega - 1j * eta)

    gv_w = np.fft.fftshift(fft_eiwt(g * v0))
    dV_w = c_shell * gv_w
    dr_w = chi_true * dV_w
    dr = _ifft_freq_to_time(dr_w)

    omega_o, chi_est, _ = chi_from_response(
        dr,
        g,
        v0,
        dt,
        c_shell,
        subtract_t0=False,
        time_damp_gamma=None,
        drive_mode="envelope_ft",
    )

    mask = (np.abs(omega_o) > 0.05) & (np.abs(omega_o) < 1.2)
    err = np.max(np.abs(chi_est[mask] - chi_true[mask]))
    err_i = np.max(np.abs((1j * chi_est)[mask] - chi_true[mask]))

    assert err < 0.02 * np.max(np.abs(chi_true[mask])), (
        f"δρ̃/δṼ should match embedded χ (max err {err})"
    )
    assert err_i > err, "extra factor i should worsen analytic round trip"


def test_time_domain_causal_convolution():
    """ρ = V ⊗ h with real causal h ⇒ χ̃ = h̃ (same FFT convention)."""
    dt = 0.01
    n = 3000
    t = (np.arange(n, dtype=np.float64) + 0.5) * dt
    v0 = 1.0e-3
    c_shell = 1.0 + 0.0j
    g = gaussian_impulse(t, tw=0.18, t0=0.0, normalize=True)
    V = np.real(c_shell) * v0 * g

    tau = 0.4
    w0 = 0.28
    h = np.zeros(n, dtype=np.float64)
    h[1:] = np.exp(-t[1:] / tau) * np.sin(w0 * t[1:]) * dt

    rho = np.convolve(V, h, mode="full")[:n]
    omega_h = np.fft.fftshift(np.fft.fftfreq(n, d=dt) * 2 * np.pi)
    chi_true = np.fft.fftshift(fft_eiwt(h))

    omega_o, chi_est, _ = chi_from_response(
        rho,
        g,
        v0,
        dt,
        np.real(c_shell),
        subtract_t0=False,
        time_damp_gamma=None,
        drive_mode="envelope_ft",
    )
    mask = (np.abs(omega_o) > 0.05) & (np.abs(omega_o) < 0.9)
    scale = np.median(np.abs(chi_true[mask]) / (np.abs(chi_est[mask]) + 1e-30))
    # Allow global scale from conv/discretization; phase must align.
    aligned = chi_est * scale
    phase_err = np.max(np.abs(aligned[mask] - chi_true[mask]) / (np.abs(chi_true[mask]) + 1e-12))
    assert phase_err < 0.15, f"causal h: χ quotient mismatch {phase_err}"


def test_impulse_dipole_flat_denominator_round_trip():
    """impulse_dipole: δṼ = −C k (constant in ω)."""
    dt = 0.02
    n = 4096
    kick_k = 1.0e-3
    v0 = 1.5e-3  # unused when impulse_strength set
    c_shell = 1.0 + 0.05j
    omega = np.fft.fftshift(np.fft.fftfreq(n, d=dt) * 2 * np.pi)
    w0 = 0.42
    eta = 0.07
    chi_true = 1.0 / (w0 - omega - 1j * eta)
    dV_w = -c_shell * kick_k * np.ones_like(omega, dtype=np.complex128)
    dr_w = chi_true * dV_w
    dr = _ifft_freq_to_time(dr_w)
    g = gaussian_impulse((np.arange(n) + 0.5) * dt, tw=0.15, t0=0.0, normalize=True)

    omega_o, chi_est, _ = chi_from_response(
        dr,
        g,
        v0,
        dt,
        c_shell,
        subtract_t0=False,
        time_damp_gamma=None,
        drive_mode="impulse_dipole",
        impulse_strength=kick_k,
    )
    mask = (np.abs(omega_o) > 0.05) & (np.abs(omega_o) < 1.2)
    err = np.max(np.abs(chi_est[mask] - chi_true[mask]))
    assert err < 0.02 * np.max(np.abs(chi_true[mask])), f"impulse_dipole err {err}"


def test_kick_denominator_round_trip():
    """Kick limit: δṼ = C v₀ e^{+iωt₀} without FFT of g."""
    dt = 0.02
    n = 4096
    t0 = 0.0
    v0 = 1.5e-3
    c_shell = 1.0 + 0.05j
    omega = np.fft.fftshift(np.fft.fftfreq(n, d=dt) * 2 * np.pi)
    w0 = 0.42
    eta = 0.07
    chi_true = 1.0 / (w0 - omega - 1j * eta)
    dV_w = c_shell * v0 * np.exp(1j * omega * t0)
    dr_w = chi_true * dV_w
    dr = _ifft_freq_to_time(dr_w)
    g = gaussian_impulse((np.arange(n) + 0.5) * dt, tw=0.15, t0=t0, normalize=True)

    omega_o, chi_est, _ = chi_from_response(
        dr,
        g,
        v0,
        dt,
        c_shell,
        subtract_t0=False,
        time_damp_gamma=None,
        drive_mode="kick",
        drive_t0=t0,
    )
    mask = (np.abs(omega_o) > 0.05) & (np.abs(omega_o) < 1.2)
    err = np.max(np.abs(chi_est[mask] - chi_true[mask]))
    assert err < 0.02 * np.max(np.abs(chi_true[mask])), f"kick denominator err {err}"


def test_retarded_harmonic_conjugate_parity():
    """Real ρ(t), V(t) ⇒ χ̃(−ω) ≈ χ̃*(ω); factor i does not fix a wrong quotient."""
    dt = 0.01
    n = 2500
    t = (np.arange(n, dtype=np.float64) + 0.5) * dt
    v0 = 1.0e-3
    c_shell = 1.0
    g = gaussian_impulse(t, tw=0.15, t0=0.0, normalize=True)
    V = c_shell * v0 * g  # real drive
    tau = 0.35
    h = np.zeros(n, dtype=np.float64)
    h[1:] = np.exp(-t[1:] / tau) * dt
    rho = np.convolve(V, h, mode="full")[:n]

    omega, chi_w, _ = chi_from_response(
        rho,
        g,
        v0,
        dt,
        c_shell,
        subtract_t0=True,
        time_damp_gamma=3e-5,
        drive_mode="envelope_ft",
    )
    hc_raw = _harmonic_conjugate_score(omega, chi_w)
    hc_i = _harmonic_conjugate_score(omega, 1j * chi_w)
    assert hc_raw < 0.4, f"HC mismatch for quotient χ̃=ρ̃/Ṽ: {hc_raw}"
    assert hc_i > hc_raw, "factor i should not improve harmonic conjugate symmetry"


def _harmonic_conjugate_score(omega: np.ndarray, chi: np.ndarray) -> float:
    """Mean relative |χ(−ω) − χ*(ω)| for real-time signals (paired fftshift bins)."""
    wmin = 0.08
    err = []
    for i, w in enumerate(omega):
        if abs(w) < wmin:
            continue
        j = int(np.argmin(np.abs(omega + w)))
        if abs(omega[j] + w) > 2 * np.pi / (omega.size * (omega[1] - omega[0] + 1e-30)):
            continue
        err.append(abs(chi[j] - np.conj(chi[i])) / (abs(chi[i]) + 1e-12))
    return float(np.mean(err)) if err else np.nan


if __name__ == "__main__":
    test_frequency_domain_round_trip_no_extra_phase()
    print("OK: frequency round trip")
    test_kick_denominator_round_trip()
    print("OK: kick round trip")
    test_time_domain_causal_convolution()
    print("OK: causal convolution")
    test_retarded_harmonic_conjugate_parity()
    print("OK: harmonic conjugate parity")
