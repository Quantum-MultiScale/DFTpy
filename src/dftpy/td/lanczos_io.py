import time

import numpy as np

from dftpy.field import DirectField
from dftpy.formats import io
from dftpy.mpi import sprint
from dftpy.td.of_lanczos import HA


def metadata(r, peak_ev, peak_s_ev, conv, extra):
    """
    Everything needed to reproduce the run, saved beside the spectrum.
    """
    info = r.d_info or {}
    meta = dict(
        route=r.route, nsteps=r.nsteps, ecut_ha=r.ecut,
        ecut_ev=r.ecut * HA, direc=list(r.direc),
        psi0=r.psi0_mode, psi0_overlap=r.overlap, mu_ha=r.mu,
        kernel_scale=r.kernel_scale, scale_tf=r.scale_tf,
        scale_hxc=r.scale_hxc, gamma_ev=r.gamma_ev,
        window_ev=list(r.window_ev), nomega=r.nomega,
        npw=int(r.lz.npw),
        grid=list(np.shape(r.rho)), n_electrons=r.n_electrons,
        peak_ev=peak_ev, convergence=conv,
        vac_rho=(r.vac_rho if r.route == 'inversion' else 0.0),
        vcap_ev=(r.vcap_ev if r.route == 'inversion' else 0.0),
        tail=r.tail, tail_info=r.tail_info,
        d_block=r.d_block, q0=(r.q0 if r.d_block else None),
        n_d=(int(r.lz.n_d) if r.d_block else 0),
        cut_bohr=(r.cut_bohr if r.d_block else None),
        u_eff_ev=(r.u_eff_ev if r.d_block else 0.0),
        d_shift_ev=(0.5 * r.u_eff_ev if r.d_block else 0.0),
        alpha_d=(float(info['alpha']) if r.d_block else None),
        alpha_d_bare=(float(info['alpha_bare'])
                      if r.d_block and 'alpha_bare' in info else None),
        d_source=(r.d_source if r.d_block else None),
        d_anchor=(info.get('anchor') if r.d_block else None),
        pole_set=info.get('pole_set'), pole_source=info.get('pole_source'),
        pole_provenance=info.get('provenance'),
        pole_file=(str(r.d_poles) if r.d_block and r.d_poles
                   else None),
        upf=(r._resolve_upf() if r.d_block else None),
        nonadiabatic=r.nonadiabatic,
        nad_omega_ev=r.nad_omega_ev,
        nad_iterations=(r.nad_iterations if r.nonadiabatic else 0),
        nad_converged=r.nad_converged,
        adiabatic_peak_ev=r.adiabatic_peak_ev,
        # against the OPTICAL peak, like adiabatic_peak_ev: with a d
        # block peak_ev is the dark 4d band at 6.8-10 eV, and
        # peak_ev - adiabatic gave nonsense (+3.77 eV for Ag8 against a
        # true +0.22). See _optical_peak.
        nad_shift_ev=(None if r.adiabatic_peak_ev is None
                      else (peak_s_ev if peak_s_ev is not None
                            else peak_ev) - r.adiabatic_peak_ev),
        nad_tol_ev=(r.nad_tol_ev if r.nonadiabatic else None),
        nad_mix=(r.nad_mix if r.nonadiabatic else None),
        nad_info=(r.lz.nad_info if r.nonadiabatic else None),
        self_test_nad=(None if r.self_test_nad is None else
                       {k: float(v) for k, v in r.self_test_nad.items()}),
        functionals=str(getattr(r.functionals, 'name', '')).strip(),
        self_test={k: float(v) for k, v in (r.self_test or {}).items()},
    )
    if peak_s_ev is not None:
        meta['peak_s_ev'] = peak_s_ev
    meta['tden'] = r.tden_info
    meta['tden_method'] = r.tden_method if r.tden else None
    meta['tden_steps'] = (min(r.tden_steps, r.nsteps) if r.tden
                          else None)
    meta['tden_deg_tol_ev'] = (r.tden_deg_tol_ev
                               if r.tden and r.tden_deg_tol_ev > 0
                               else None)
    meta['provenance'] = r.provenance
    return meta


def header_lines(r, meta):
    """
    The provenance block both .dat files carry.

    Everything a postprocessing script should not have to guess or read
    back out of the npz: where the density came from, what Hamiltonian was
    built on it, how long the recursion ran, and what the numbers below
    are in.
    """
    from dftpy import __version__

    pro = meta.get('provenance') or {}
    lat = np.asarray(r.rho0.grid.lattice, dtype=float)
    L = ["DFTpy {}   task = Lanczos   {}"
         .format(__version__, time.strftime("%Y-%m-%d %H:%M:%S")), ""]

    L.append("system")
    L.append("  grid              {}".format(" ".join(map(str, meta['grid']))))
    for k in range(3):
        L.append("  {:<16}  {}".format("cell (bohr)" if k == 0 else "",
                                       "  ".join("{:12.6f}".format(x)
                                                 for x in lat[k])))
    L.append("  electrons         {:.6f}".format(meta['n_electrons']))
    nat = getattr(r.ions, 'nat', None)
    if nat:
        try:
            kinds = " ".join(sorted(set(map(str, r.ions.symbols))))
        except Exception:
            kinds = ""
        L.append("  atoms             {} {}".format(nat, kinds).rstrip())
    for key, label in (("densityini", "densityini"),
                       ("densityfile", "density"),
                       ("cellfile", "cellfile")):
        if pro.get(key):
            L.append("  {:<16}  {}".format(label, pro[key]))
    pp = getattr(r._funcs.get('PSEUDO'), 'PP_list', None) or {}
    for el in sorted(pp):
        L.append("  pseudopotential   {}  {}".format(el, pp[el]))

    L.append("hamiltonian")
    L.append("  route             {}".format(meta['route']))
    L.append("  functionals       {}".format(meta['functionals']))
    L.append("  ecut              {:.3f} eV = {:.4f} Ha, {} plane waves of "
             "{} grid points".format(meta['ecut_ev'], meta['ecut_ha'],
                                     meta['npw'], int(np.prod(meta['grid']))))
    L.append("  mu                {:.8e} Ha = {:.4f} eV"
             .format(meta['mu_ha'], meta['mu_ha'] * HA))
    L.append("  psi0              {}, <phi0|sqrt(rho/N)> = {:.6f}"
             .format(meta['psi0'], meta['psi0_overlap']))
    st = meta.get('self_test') or {}
    L.append("  self-test         sym_D = {:.1e}, sym_M = {:.1e}, "
             "|D psi0| = {:.1e} Ha".format(st.get('sym_D', float('nan')),
                                           st.get('sym_M', float('nan')),
                                           st.get('mu_residual_ha',
                                                  float('nan'))))
    if meta['route'] == 'inversion':
        L.append("  vacuum            vac_rho = {:g}, vcap = {:g} eV, "
                 "tail = {}".format(meta['vac_rho'], meta['vcap_ev'],
                                    meta['tail']))

    L.append("response")
    L.append("  recursion         {} steps per direction, directions {}"
             .format(meta['nsteps'], " ".join(map(str, meta['direc']))))
    if meta.get('scale_tf') != meta.get('scale_hxc'):
        L.append("  kernel            Hartree + xc + Pauli, kernel_scale "
                 "TF = {:g}, HXC = {:g}"
                 .format(meta['scale_tf'], meta['scale_hxc']))
    else:
        L.append("  kernel            Hartree + xc + Pauli, kernel_scale "
                 "= {:g}".format(meta['kernel_scale']))
    if meta.get('nonadiabatic'):
        nad = meta.get('nad_info') or {}
        L.append("  nonadiabatic      {}, self-consistent at {:.4f} eV "
                 "after {} iterations ({})"
                 .format(meta['nonadiabatic'], meta['nad_omega_ev'],
                         meta['nad_iterations'],
                         'converged' if meta['nad_converged']
                         else 'NOT CONVERGED'))
        L.append("                    k_F floor {:g} on {:.2%} of the grid, "
                 "density mask {:g}^{} off on {:.2%}"
                 .format(nad.get('kf_cutoff', 0.0),
                         nad.get('kf_floored_frac', 0.0),
                         nad.get('rho_cutoff', 0.0),
                         nad.get('mask_power', 0),
                         nad.get('masked_frac', 0.0)))
        stn = meta.get('self_test_nad') or {}
        if stn:
            L.append("                    self-test with f_P(omega): "
                     "sym_M = {:.1e}".format(stn.get('sym_M',
                                                     float('nan'))))
    if meta['d_block']:
        L.append("  d block           {} modes, cut {:.1f} bohr, "
                 "alpha_d = {:.3f} bohr^3, q0 = {}"
                 .format(meta['n_d'], meta['cut_bohr'], meta['alpha_d'],
                         meta['q0']))
        L.append("                    U_eff = {:.3f} eV (poles +{:.3f} eV), "
                 "source {}, pole set {}"
                 .format(meta['u_eff_ev'], meta['d_shift_ev'],
                         meta['d_source'], meta['pole_set']))

    L.append("spectrum")
    L.append("  sum f             {:.6f} of N = {:.6f}  ({:.2%} of the "
             "Thomas-Reiche-Kuhn sum rule)"
             .format(meta['f_sum'], meta['n_electrons'],
                     meta['f_sum'] / meta['n_electrons']))
    L.append("  peak              {:.4f} eV   (gamma = {:g} eV, window "
             "{:g} to {:g} eV, {} points)"
             .format(meta['peak_ev'], meta['gamma_ev'],
                     meta['window_ev'][0], meta['window_ev'][1],
                     meta['nomega']))
    if meta.get('adiabatic_peak_ev') is not None:
        L.append("  adiabatic peak    {:.4f} eV   nonadiabatic shift "
                 "{:+.4f} eV".format(meta['adiabatic_peak_ev'],
                                     meta['nad_shift_ev']))
    if meta.get('peak_s_ev') is not None:
        L.append("  s-projected peak  {:.4f} eV   (strengths unreliable "
                 "without reorthogonalisation)".format(meta['peak_s_ev']))
    # with a d block a row is (steps, s-projected peak, sum f_s, full
    # peak); unpacking three of them killed every coupled run here
    rows = [list(row) for row in meta['convergence']]
    coupled = any(len(row) > 3 for row in rows)
    L.append("  convergence       steps, {} (eV), sum f{}"
             .format("s-projected peak" if coupled else "peak",
                     ", full peak (eV)" if coupled else ""))
    for row in rows:
        line = ("                    {:>7} {:>10.4f} {:>10.4f}"
                .format(row[0], row[1], row[2]))
        if len(row) > 3:
            line += " {:>10.4f}".format(row[3])
        L.append(line)

    if meta.get('tden'):
        L.append("transition densities   {} method, {} steps"
                 .format(meta['tden_method'], meta['tden_steps']))
        for d in meta['tden']:
            L.append("  {:<16}  asked {:.4f} eV, mode at {:.4f} eV (off "
                     "{:.4f}), kick [{:.3f} {:.3f} {:.3f}], |cos| {:.3f}"
                     .format(d['label'], d['requested_ev'], d['omega_ev'],
                             d['offset_ev'], *d['axis'],
                             d['cos_with_axis']))
            L.append("  {:<16}  chosen by {}{}"
                     .format("", d['rule_explained'],
                             "" if d.get('f_mode') is None else
                             ", {}f of the mode = {:.4f}"
                             .format("s-projected " if
                                     d.get('f_mode_s_projected') else "",
                                     d['f_mode'])))
            L.append("  {:<16}  dipole [{:.3f} {:.3f} {:.3f}] a.u., charge "
                     "{:+.1e}, f within +-{:.2f} eV = {:.4f}"
                     .format("", *d['dipole_au'], d['charge'],
                             d['f_window_half_ev'], d['f_in_window']))
            if d.get('plot_scale'):
                L.append("  {:<16}  SAVED RAW: multiply by {:.6g} for "
                         "f = 2 omega D^2".format("", d['plot_scale']))
            if 'weight_d' in d:
                L.append("  {:<16}  s part {:.4f} e, d part {:.4f} e "
                         "({:.1%} of |drho|), d dipole {:+.4f} a.u."
                         .format("", d['weight_s'], d['weight_d'],
                                 d['d_fraction'], d['dipole_d_au']))
            for kind, path in (d.get('files') or {}).items():
                if path:
                    L.append("  {:<16}  {:<5} {}".format("", kind, path))
            L.append("  {:<16}  npz   {}['{}']"
                     .format("", r.outfile + '.npz', d['npz_key']))

    L.append("")
    L.append("files")
    L.append("  {0}.dat             the sticks below".format(r.outfile))
    L.append("  {0}_spectrum.dat    the broadened spectrum"
             .format(r.outfile))
    L.append("  {0}.npz             omega and f in ATOMIC UNITS, "
             "alpha_<d>/beta_<d>/norm2_<d> per".format(r.outfile))
    L.append("  {0}                   direction, the transition densities, "
             "and metadata (this block, as json)"
             .format(" " * len(r.outfile)))
    return L


def write_sticks(r, omega_ha, f, meta):
    order = np.argsort(np.asarray(omega_ha))
    with open(r.outfile + '.dat', 'w') as fw:
        for line in r._header_lines(meta):
            fw.write(("# " + line).rstrip() + "\n")
        fw.write("#\n")
        fw.write("# {:>16}{:>18}{:>18}\n"
                 .format('omega(eV)', 'f', 'omega(Ha)'))
        for i in order:
            fw.write("{0:18.10e}{1:18.10e}{2:18.10e}\n"
                     .format(omega_ha[i] * HA, f[i], omega_ha[i]))


def write_spectrum(r, e, s, s_valence, meta):
    with open(r.outfile + '_spectrum.dat', 'w') as fw:
        for line in r._header_lines(meta):
            fw.write(("# " + line).rstrip() + "\n")
        fw.write("#\n")
        fw.write("# Lorentzian-broadened dipole strength, gamma = {:g} eV\n"
                 .format(r.gamma_ev))
        if s_valence is None:
            fw.write("# {:>14}{:>16}\n".format('omega(eV)', 'S(1/eV)'))
            for i in range(len(e)):
                fw.write("{0:16.8e}{1:16.8e}\n".format(e[i], s[i]))
        else:
            fw.write("# {:>14}{:>16}{:>16}\n"
                     .format('omega(eV)', 'S(1/eV)', 'S_s(1/eV)'))
            for i in range(len(e)):
                fw.write("{0:16.8e}{1:16.8e}{2:16.8e}\n"
                         .format(e[i], s[i], s_valence[i]))

# ------------------------------------------------------------------


def write_field(r, path, data):
    """
    Write a grid field next to the spectrum, as xsf. Returns the path.
    """
    if r.ions is None:
        return None
    field = DirectField(grid=r.rho0.grid,
                        griddata_3d=np.asarray(data, dtype=float))
    io.write(path, ions=r.ions, data=field)
    return path


def convergence_table(r, raw):
    """
    Peak and f-sum against recursion length: the only convergence test.

    The spectrum of a truncated recursion is exact in its moments, not in
    its lines, so a peak that still moves with nsteps is not converged.
    """
    sprint("")
    sprint("  convergence with recursion length")
    if all(raw.get('cs_{}'.format(d)) is not None for d in r.direc):
        sprint("  {:>7}{:>12}{:>10}{:>12}"
               .format('steps', 'peak (eV)', 'f-sum', 'raw peak'))
    else:
        sprint("  {:>7}{:>12}{:>10}".format('steps', 'peak (eV)', 'f-sum'))
    done = min(len(raw['alpha_{}'.format(d)]) for d in r.direc)
    lengths = [k for k in (50, 100, 250, 500, 1000, 1500, 2000, 3000, 4000,
                           6000, r.nsteps) if k <= done]
    # With a d block attached the RAW Ritz strengths are dominated by the
    # d band (ritz.ritz_strengths says so), so a raw table can
    # report the d pole where the quoted result, peak_s_ev, is the
    # s-projected plasmon.  Where cs exists the s-projected peak is the
    # one that belongs in this table.
    has_cs = all(raw.get('cs_{}'.format(d)) is not None
                 for d in r.direc)
    conv = []
    for k in sorted(set(lengths)):
        wk, fk, wsk, fsk = [], [], [], []
        for d in r.direc:
            a, b = r.lz.sticks(raw['alpha_{}'.format(d)],
                                  raw['beta_{}'.format(d)],
                                  raw['norm2_{}'.format(d)], nsteps=k)
            wk.append(a)
            fk.append(b / len(r.direc))
            if has_cs:
                asb, bsb = r.lz.sticks_s(raw['alpha_{}'.format(d)],
                                            raw['beta_{}'.format(d)],
                                            raw['cs_{}'.format(d)],
                                            nsteps=k)
                wsk.append(asb)
                fsk.append(bsb / len(r.direc))
        wk, fk = np.concatenate(wk), np.concatenate(fk)
        pk, _, _ = r.peak(wk, fk)
        if has_cs:
            wsk, fsk = np.concatenate(wsk), np.concatenate(fsk)
            pks, _, _ = r.peak(wsk, fsk)
            conv.append((k, pks, float(fsk.sum()), pk))
            sprint("  {:>7}{:>12.3f}{:>10.3f}{:>12.3f}"
                   .format(k, pks, fsk.sum(), pk))
        else:
            conv.append((k, pk, float(fk.sum())))
            sprint("  {:>7}{:>12.3f}{:>10.3f}".format(k, pk, fk.sum()))
    return conv
