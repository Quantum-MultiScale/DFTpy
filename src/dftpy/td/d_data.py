"""
The d-shell data a pseudopotential carries.

``element_data`` and ``shell_arrays`` read the radial core and virtual
orbitals out of a UPF's d block; ``load_poles`` returns the pole set, from
either that UPF or a poles ``npz``.
"""
from pathlib import Path

import base64
import json
import os
import re
import zlib

import numpy as np

from dftpy.constants import ENERGY_CONV

HA = ENERGY_CONV["Hartree"]["eV"]


_L_OF = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_CACHE = {}

_DBLOCK_RE = re.compile(
    r"DFTPY_DBLOCK_BEGIN\s*(\{.*?\})\s*DFTPY_DBLOCK_END", re.S)

def _block_of(path):
    """
    The parsed d block of a UPF, or None.
    """
    try:
        txt = Path(path).read_text(errors="replace")
    except OSError:
        return None
    m = _DBLOCK_RE.search(txt)
    return json.loads(m.group(1)) if m else None


def params_from_upf(path):
    """
    The element_params section of a UPF's d block, or None.
    """
    blk = _block_of(path)
    p = (blk or {}).get("element_params")
    return dict(p, symbol=blk.get("element")) if p else None


def _resolve_upf(upf=None):
    """
    The pseudopotential to take the d-shell data from.
    """
    src = upf or os.environ.get("DFTPY_D_UPF") or os.environ.get("D_POLES")
    if src and str(src).lower().endswith(".upf") and Path(src).exists():
        return str(src)
    raise ValueError(
        "no pseudopotential to take d-shell data from. The shell lives in the "
        "OEPP core, so its parameters travel in the UPF's d block: pass "
        "upf=<Ag_OEPP_*.UPF>, or set DFTPY_D_UPF or D_POLES. Write the block "
        "with dftpy.functional.pseudo.oepp.OEPP.attach_d_block."
        + (f" (got {src!r})" if src else ""))


def element_data(upf=None):
    """
    d-shell parameters, read from the pseudopotential's d block.

    Adds derived fields: n_shell, l_shell and n_elec = 2(2l+1).
    """
    src = _resolve_upf(upf)
    if src in _CACHE:
        return _CACHE[src]
    el = params_from_upf(src)
    if el is None:
        raise ValueError(
            f"{src}: no element_params in its d block. Re-stamp it with "
            f"OEPP.attach_d_block(..., element_params=..., shell_data=...).")
    shell = el["shell"]
    el["n_shell"], el["l_shell"] = int(shell[:-1]), _L_OF[shell[-1]]
    el["n_elec"] = float(2 * (2 * el["l_shell"] + 1))
    if "peak_win_ev" in el:
        el["peak_win_ev"] = tuple(el["peak_win_ev"])
    el["source"] = Path(src).name
    _CACHE[src] = el
    return el


def _decode(entry):
    b64 = entry["b64"]
    if not isinstance(b64, str):          # stored wrapped, to keep UPF lines short
        b64 = "".join(b64)
    a = np.frombuffer(zlib.decompress(base64.b64decode(b64)),
                      dtype=entry.get("dtype", "float64"))
    return a.reshape(entry["shape"]) if entry.get("shape") else a


def shell_arrays(upf=None):
    """
    (r, u_core, virtual_labels, virtual_ur, delta_e_Ha) from the UPF.
    """
    src = _resolve_upf(upf)
    key = "arrays@" + src
    if key in _CACHE:
        return _CACHE[key]
    sd = (_block_of(src) or {}).get("shell_data")
    if sd is None:
        raise ValueError(
            f"{src}: its d block carries no shell_data (the radial core and "
            f"virtual orbitals). Re-stamp it with OEPP.attach_d_block("
            f"..., shell_data=OEPP.encode_shell_data(<npz>)).")
    out = (_decode(sd["r"]), _decode(sd["u_core"]),
           [str(x).strip() for x in sd["virtual_labels"]],
           _decode(sd["virtual_ur"]), _decode(sd["delta_e_ha"]))
    _CACHE[key] = out
    return out


D_SOURCE = os.environ.get("D_SOURCE", "atomic").lower()
D_POLES = os.environ.get("D_POLES")
D_POLE_SET = os.environ.get("D_POLE_SET") or None


def poles_from_upf(path, which=None):
    """
    (omega_ha, f, meta) from the d block embedded in a UPF's PP_INFO.
    """
    txt = Path(path).read_text(errors="replace")
    m = _DBLOCK_RE.search(txt)
    if m is None:
        raise ValueError(f"{path}: no DFTPY_DBLOCK block in PP_INFO")
    blk = json.loads(m.group(1))
    name = which or blk.get("default")
    if name not in blk.get("pole_sets", {}):
        raise ValueError(f"{path}: pole set {name!r} not in "
                         f"{sorted(blk.get('pole_sets', {}))}")
    s = blk["pole_sets"][name]
    conv = blk.get("convention")
    meta = dict(pole_set=name,
                convention=" ".join(conv) if isinstance(conv, list) else conv,
                provenance=s.get("provenance"), pole_source=s.get("source"),
                u_eff_ev_applied=float(s.get("u_eff_ev_applied", 0.0)))
    return (np.asarray(s["omega_ha"], float), np.asarray(s["f"], float), meta)


def upf_has_dblock(path):
    """
    True if this UPF carries POLE SETS in its d block.

    A block holding only element_params/shell_data does not count: callers use
    this to decide whether to point D_POLES at the file.
    """
    return bool((_block_of(path) or {}).get("pole_sets"))


def load_poles(src=None, which=None):
    """
    (omega_ha, f, meta) from either a poles npz or a UPF.

    Resolved at CALL time: the driver points D_POLES at the pseudopotential it
    is using, possibly after this module was imported.
    """
    src = str(src or os.environ.get("D_POLES") or D_POLES)
    which = which or os.environ.get("D_POLE_SET") or D_POLE_SET
    if src.lower().endswith(".upf"):
        return poles_from_upf(src, which)
    z = np.load(src, allow_pickle=True)
    meta = dict(pole_set=Path(src).stem, convention=None, provenance="npz",
                pole_source=str(z["source"]) if "source" in z.files else None,
                u_eff_ev_applied=0.0)
    return (np.asarray(z["omega_ha"], float), np.asarray(z["f"], float), meta)

