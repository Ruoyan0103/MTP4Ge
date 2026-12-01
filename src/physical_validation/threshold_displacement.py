"""Threshold displacement energy (Ed) of diamond-cubic Ge via recoil MD.

Ed(direction) is the lowest recoil kinetic energy given to one lattice atom
(the primary knock-on atom, PKA) along that direction that leaves a stable
Frenkel pair after the lattice has cooled and been relaxed.

Protocol (LAMMPS only, pair_style hybrid/overlay mtp nlh):
  0. Perfect lattice: n×n×n conventional diamond cells at --a0, then
     `fix box/relax iso` + CG minimisation, so the reference sites and the box
     are the potential's own 0 K lattice (a0 printed in the summary).
  1. Thermalisation (per repeat, only if --temperature > 0): NVT (Nose-Hoover)
     at T for --t-equil ps with velocity seed --seed + repeat. At T = 0 the
     perfect lattice is used directly and --repeats is forced to 1.
  2. One LAMMPS run per (direction, energy, repeat): the PKA (the sublattice-A
     atom closest to the box centre) gets |v| = sqrt(2E/m) along the
     direction; NVE with `fix dt/reset` (adaptive timestep, max --dt-max ps,
     max displacement --xmax Å per step) for --t-md ps, optionally with a
     Langevin thermostat at T on a border shell of thickness --border Å
     (default 0 = plain NVE); then CG minimisation (ftol --ftol eV/Å).
  3. Wigner-Seitz occupancy analysis (numpy/scipy, periodic nearest-site
     assignment against the perfect lattice, after removing the rigid
     centre-of-mass drift): vacancies = empty sites, interstitials = sum of
     (occupancy - 1). A run "makes a defect" if n_vac >= 1.
  4. Energy scan from --e-min to --e-max in --e-step eV, stopping at the first
     energy that leaves a defect (per direction & repeat); then optional
     bisection between the last defect-free energy and that energy down to
     --refine eV. Bisection assumes defect production is monotonic in E near
     threshold (not strictly true; the coarse scan result is kept in the CSV).

Direction convention: the PKA sits on sublattice A (fractional (0,0,0) of the
conventional cell); its four nearest neighbours lie along <111> = [111],
[1-1-1], [-11-1], [-1-11]. Hence [111] is a head-on (bond) direction while
[-1-1-1] points into the open channel towards the tetrahedral site —
they are inequivalent in diamond, so both are scanned by default.

Each (direction, energy, repeat) is an independent LAMMPS run in its own
directory; runs are parallelised with a thread pool (--workers) and each run
may itself be parallel via the --lammps command (e.g. "srun --exact -n 4
lmp_mpi"). Finished runs (result.json present) are skipped on restart.

Reference: TODO (DFT/GAP to be computed). Literature values for Ge vary
between methods and directions; none are tabulated here until checked.

Outputs (in --outdir):
  threshold_displacement.txt   per-direction Ed table (mean ± std over repeats)
  threshold_displacement.png   Ed by direction
  threshold_displacement.json  machine-readable summary
  runs.csv                     every LAMMPS run: E, n_vac, n_int, ΔE_relaxed, ...
  prep/, runs/<dir>_rNN/E_xxx.xx/   LAMMPS inputs, logs, final relaxed dumps

Usage:
    python src/physical_validation/threshold_displacement.py --pot results/potentials/pot_1019/bal.mtp
    python src/physical_validation/threshold_displacement.py --pot results/potentials/pot_1019/bal.mtp \\
        --supercell 6 --temperature 10 --repeats 3 --n-random 20 --workers 96 --batch 4 \\
        --lammps "srun --exact -n 4 -c 1 /projappl/project_2012355/CODE/lammps-MTP/src/lmp_mpi"
    # quick pipeline check (explicit energies, no refinement):
    python src/physical_validation/threshold_displacement.py --pot results/potentials/pot_1019/bal.mtp \\
        --supercell 3 --directions 100 --energies 5,20,60 --batch 3 --t-md 0.5 --no-refine
Heavy test — submit to HPC (one node, many concurrent runs):
    sbatch scripts/submit_threshold_displacement.sh results/potentials/pot_1019/bal.mtp
"""

from __future__ import annotations  # PEP 604 annotations on Python 3.9 (ovito-env)

import argparse
import csv
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
from energy_volume import DEFAULT_LAMMPS
import lammps_pair

GE_MASS = 72.630                 # amu
EV_PER_AMU_TO_A2_PS2 = 9648.533  # 1 eV/amu = 9648.533 Å²/ps²

NLH_COEFF = "nlh 32.0 32.0 0.05121 0.50355 0.44524 49.82156 12.56998 4.13684 1.28 2.0"

DEFAULT_DIRECTIONS = "100,110,111,-1-1-1,210,211,221,310"

# Ed reference values [eV] by direction label; empty until a verified
# DFT/GAP/experimental number is available.  reference: TODO (DFT/GAP to be computed)
DFT_REF: dict[str, float] = {}
GAP_REF: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

def parse_direction(token: str) -> tuple[str, np.ndarray]:
    """'111' -> ([1,1,1]), '-1-1-1' -> ([-1,-1,-1]), '1,-1,0' style not used.

    Returns (label, unit vector). Label replaces '-' by 'm' (filesystem-safe).
    """
    comps = re.findall(r"-?\d", token.strip())
    if len(comps) != 3:
        raise ValueError(f"Cannot parse direction {token!r}: need 3 single-digit "
                         f"Miller components, e.g. 110 or -1-1-1")
    v = np.array([int(c) for c in comps], dtype=float)
    if not np.any(v):
        raise ValueError(f"Zero direction {token!r}")
    return "".join(comps).replace("-", "m"), v / np.linalg.norm(v)


def read_directions_file(path: str) -> list[tuple[str, np.ndarray]]:
    """Directions from a text file: columns x y z [theta phi side name]; '#' = comment.
    Label = the low-index name in column 7 if given (e.g. '[1−11]' -> '1m11'),
    else 'g<row>' (row index in the file, zero-padded)."""
    out = []
    rows = [ln.split() for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    for i, cols in enumerate(rows):
        v = np.array([float(c) for c in cols[:3]])
        name = cols[6] if len(cols) > 6 else "-"
        if name != "-":
            lab = name.strip("[]").replace("−", "m").replace("-", "m")
        else:
            lab = f"g{i:03d}"
        out.append((lab, v / np.linalg.norm(v)))
    labs = [l for l, _ in out]
    if len(set(labs)) != len(labs):
        raise ValueError(f"duplicate direction labels in {path}")
    return out


def random_directions(n: int, seed: int) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        v = rng.normal(size=3)
        out.append((f"rand{i:02d}", v / np.linalg.norm(v)))
    return out


# ---------------------------------------------------------------------------
# LAMMPS helpers
# ---------------------------------------------------------------------------

def _ff_block(pot_abs: str) -> str:
    if lammps_pair.is_quip(pot_abs):
        return lammps_pair.quip_block(pot_abs)
    return (f"pair_style  hybrid/overlay mtp nlh\n"
            f"pair_coeff  * * mtp {pot_abs} 0\n"
            f"pair_coeff  1 1 {NLH_COEFF}\n")


def _mass(pot_abs: str) -> float:
    """Ge mass in the LAMMPS inputs and in the PKA speed: 72.64 for a GAP .xml pot, else GE_MASS."""
    return lammps_pair.QUIP_MASS if lammps_pair.is_quip(pot_abs) else GE_MASS


def _mass_ff_block(pot_abs: str) -> str:
    return f"mass        1 {_mass(pot_abs)}\n{_ff_block(pot_abs)}"


def _run_lammps(lammps_cmd: str, workdir: Path, infile: str = "in.lmp") -> None:
    cmd = shlex.split(lammps_cmd) + ["-in", infile, "-log", "log.lammps", "-screen", "none"]
    res = subprocess.run(cmd, cwd=str(workdir), stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"LAMMPS exited {res.returncode} in {workdir}: "
                           f"{res.stderr.strip()[-500:]} (see log.lammps)")


def _read_dump(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single-frame `write_dump ... id x y z modify sort id` file.

    Returns (ids, positions[N,3], box[3,2]).
    """
    lines = path.read_text().splitlines()
    n = int(lines[3])
    box = np.array([[float(x) for x in lines[5 + i].split()[:2]] for i in range(3)])
    data = np.loadtxt(lines[9:9 + n], ndmin=2)
    return data[:, 0].astype(int), data[:, 1:4], box


def _log_value(log: Path, key: str) -> float:
    m = re.findall(rf"^{key}\s+([-\d.eE+]+)", log.read_text(), flags=re.M)
    if not m:
        raise RuntimeError(f"{key} not found in {log}")
    return float(m[-1])


def _cg_stats(log: Path) -> dict:
    """Final CG diagnostics of the recoil run: max force component, force two-norm (eV/Å),
    LAMMPS stopping criterion and iteration count (last minimisation in the log)."""
    txt = log.read_text()
    stop = re.findall(r"Stopping criterion = (.+)", txt)
    it = re.findall(r"Iterations, force evaluations = (\d+) (\d+)", txt)
    return {"cg_fmax": _log_value(log, "CG_FMAX"), "cg_fnorm": _log_value(log, "CG_FNORM"),
            "cg_stop": stop[-1].strip() if stop else "unknown",
            "cg_iter": int(it[-1][0]) if it else -1}


def _nmax(vals) -> float:
    """max() ignoring None/NaN; NaN if nothing is left."""
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return max(v) if v else math.nan


def _border_ke_stats(fn: Path, thr: float) -> dict:
    """Max per-atom kinetic energy in the monitored border shell over the MD (border_ke.txt)."""
    if not fn.exists():
        return {}
    a = np.loadtxt(fn, comments="#", ndmin=2)
    if a.size == 0:
        return {}
    i = int(np.argmax(a[:, 2]))
    return {"border_ke_max": float(a[i, 2]), "border_ke_t": float(a[i, 1]),
            "border_ke_id": int(a[i, 3]), "border_hit": bool(a[i, 2] > thr)}


def prepare_perfect(outdir: Path, pot_abs: str, n: int, a0_guess: float,
                    lammps_cmd: str) -> dict:
    """Stage 0: relaxed perfect n×n×n diamond lattice (0 K, zero pressure)."""
    wd = outdir / "prep" / "perfect"
    done = wd / "perfect.json"
    if done.exists():
        return json.loads(done.read_text())
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "in.lmp").write_text(encoding="utf-8", data=f"""# Threshold displacement — perfect lattice, box/relax at 0 K
units       metal
boundary    p p p
atom_style  atomic
lattice     diamond {a0_guess}
region      box block 0 {n} 0 {n} 0 {n} units lattice
create_box  1 box
{"labelmap    atom 1 Ge" + chr(10) if lammps_pair.is_quip(pot_abs) else ""}create_atoms 1 box
{_mass_ff_block(pot_abs)}
neighbor    2.0 bin
neigh_modify delay 0 every 1 check yes
thermo_style custom step pe press lx
fix         br all box/relax iso 0.0 vmax 0.001
min_style   cg
minimize    1.0e-12 1.0e-8 10000 100000
unfix       br
minimize    1.0e-12 1.0e-8 10000 100000
print       "PE_PERFECT $(pe:%.10f)"
print       "LX_PERFECT $(lx:%.10f)"
write_data  perfect.data
write_dump  all custom perfect.dump id x y z modify sort id
""")
    _run_lammps(lammps_cmd, wd)
    info = {
        "pe": _log_value(wd / "log.lammps", "PE_PERFECT"),
        "a0": _log_value(wd / "log.lammps", "LX_PERFECT") / n,
        "n_atoms": 8 * n ** 3,
    }
    done.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def prepare_equil(outdir: Path, pot_abs: str, T: float, t_equil: float,
                  seed: int, rep: int, lammps_cmd: str) -> Path:
    """Stage 1: thermalised start structure for one repeat (T > 0)."""
    perfect = (outdir / "prep" / "perfect" / "perfect.data").resolve()
    if T <= 0:
        return perfect
    wd = outdir / "prep" / f"equil_r{rep:02d}"
    out = wd / "equil.data"
    if out.exists():
        return out.resolve()
    wd.mkdir(parents=True, exist_ok=True)
    dt = 0.002
    (wd / "in.lmp").write_text(encoding="utf-8", data=f"""# Threshold displacement — NVT thermalisation, repeat {rep}
units       metal
boundary    p p p
atom_style  atomic
read_data   {perfect}
{_mass_ff_block(pot_abs)}
neighbor    2.0 bin
neigh_modify delay 0 every 1 check yes
timestep    {dt}
thermo      100
thermo_style custom step temp pe ke press
velocity    all create {2.0 * T} {seed} mom yes rot yes dist gaussian
fix         nvt all nvt temp {T} {T} 0.1
run         {max(1, int(round(t_equil / dt)))}
write_data  equil.tmp.data
""")
    _run_lammps(lammps_cmd, wd)
    (wd / "equil.tmp.data").replace(out)   # atomic: never read a half-written file
    return out.resolve()


def write_recoil_input(wd: Path, pot_abs: str, start_data: Path, pka_id: int,
                       vel: np.ndarray, T: float, border: float, seed: int,
                       t_md: float, dt_max: float, xmax: float, ftol: float,
                       emax: float = 0.0, n_atoms: int = 0, dt_min: float = 0.0,
                       ke_mon: float = 0.0, ke_mon_every: int = 10,
                       ke_halt: float = 0.0) -> None:
    """emax > 0 adds the `emax` keyword to fix dt/reset (ilearn: emax 10).
    ke_mon > 0: border kinetic-energy monitor (cell-size check, as in tde_protocol/input1.lmp):
    every ke_mon_every MD steps the largest per-atom kinetic energy among the atoms that start
    in a shell of thickness ke_mon at the box faces is written to border_ke.txt (with the
    atom id). ke_halt > 0: in addition, stop the MD as soon as that border KE exceeds
    ke_halt eV (checked on the same steps); the run then prints BORDER_HALT and quits
    without CG/final dump.
    n_atoms > 0: give the PKA v*N/(N-1), then `velocity all zero linear`, so the PKA
    ends with exactly v (kinetic energy E) and the lattice carries -p/(N-1) per atom
    (zero total momentum, no rigid drift)."""
    if n_atoms > 1:
        vel = vel * n_atoms / (n_atoms - 1)
        mom_line = "velocity    all zero linear\n"
    else:
        mom_line = ""
    emax_kw = f" emax {emax}" if emax > 0 else ""
    tmin = f"{dt_min:g}" if dt_min > 0 else "NULL"
    border_block = ""
    if border > 0:
        b = border
        border_block = f"""region      inner block $(xlo+{b}) $(xhi-{b}) $(ylo+{b}) $(yhi-{b}) $(zlo+{b}) $(zhi-{b}) units box
group       inner region inner
group       border subtract all inner
fix         lang border langevin {T} {T} 0.1 {seed} zero yes
"""
    mon_block = mon_unfix = ""
    if ke_mon > 0:
        m = ke_mon
        mon_block = f"""region      mon_in block $(xlo+{m}) $(xhi-{m}) $(ylo+{m}) $(yhi-{m}) $(zlo+{m}) $(zhi-{m}) units box
group       mon_in region mon_in
group       mon subtract all mon_in
compute     kemon_ke all ke/atom
compute     kemon_id all property/atom id
compute     kemon mon reduce max c_kemon_ke c_kemon_id replace 2 1
fix         kemon all print {ke_mon_every} "$(step) $(time:%.6f) $(c_kemon[1]:%.6f) $(c_kemon[2]:%.0f)" file border_ke.txt screen no title "# step time_ps ke_max_border_eV atom_id (shell {m} A)"
"""
        mon_unfix = "unfix       kemon\n"
        if ke_halt > 0:
            mon_block += (f"variable    kemon_max equal c_kemon[1]\n"
                          f"fix         kehalt all halt {ke_mon_every} v_kemon_max > {ke_halt} error continue\n")
            mon_unfix += ("unfix       kehalt\n"
                          f'if "$(time) < {t_md}" then "print \'BORDER_HALT $(time:%.6f)\'" "quit 0"\n')
    wd.joinpath("in.lmp").write_text(encoding="utf-8", data=f"""# Threshold displacement — single recoil run
units       metal
boundary    p p p
atom_style  atomic
read_data   {start_data}
{_mass_ff_block(pot_abs)}
neighbor    1.0 bin
neigh_modify delay 0 every 1 check yes
timestep    {dt_max}

group       PKA id {pka_id}
velocity    PKA set {vel[0]:.8f} {vel[1]:.8f} {vel[2]:.8f} units box
{mom_line}{border_block}{mon_block}fix         integ all nve
fix         dtr all dt/reset 1 {tmin} {dt_max} {xmax}{emax_kw} units box
variable    t equal time
fix         halt all halt 20 v_t > {t_md} error continue
thermo      200
thermo_style custom step dt time temp pe ke
run         100000000
unfix       halt
unfix       dtr
unfix       integ
{"unfix       lang" if border > 0 else ""}
print       "MD_STEPS $(step)"
print       "MD_TIME $(time:%.6f)"
{mon_unfix}min_style   cg
minimize    0.0 {ftol} 5000 50000
print       "PE_FINAL $(pe:%.10f)"
print       "CG_FMAX $(fmax:%.6e)"
print       "CG_FNORM $(fnorm:%.6e)"
write_dump  all custom final.dump id x y z modify sort id
""")


# ---------------------------------------------------------------------------
# Wigner-Seitz analysis
# ---------------------------------------------------------------------------

def wigner_seitz(sites: np.ndarray, pos: np.ndarray, box: np.ndarray) -> dict:
    """Wigner-Seitz occupancy in an orthogonal periodic box.

    sites: perfect-lattice site positions (N,3); atom i started on sites[i]
    pos:   relaxed final positions (N,3), same atom order as sites
    The rigid drift of the whole crystal (PKA momentum, border thermostat) is
    removed first, using the median minimum-image displacement of all atoms.
    """
    from scipy.spatial import cKDTree
    lo, L = box[:, 0], box[:, 1] - box[:, 0]
    d = pos - sites
    d -= L * np.round(d / L)
    shift = np.median(d, axis=0)
    p = np.mod(pos - shift - lo, L)
    s = np.mod(sites - lo, L)
    p = np.where(p >= L, p - L, p)      # np.mod can return L for tiny negatives
    s = np.where(s >= L, s - L, s)
    _, idx = cKDTree(s, boxsize=L).query(p)
    occ = np.bincount(idx, minlength=len(s))
    return {
        "n_vac": int(np.sum(occ == 0)),
        "n_int": int(np.sum(np.clip(occ - 1, 0, None))),
        # atoms not on their own starting site (replacements + interstitials)
        "n_displaced": int(np.sum(idx != np.arange(len(s)))),
        "drift": round(float(np.linalg.norm(shift)), 4),
        "shift": shift,
    }


def _ws_ovito_inproc(ref_dump: str, final_dump: str, shift) -> dict:
    """OVITO WignerSeitzAnalysisModifier: sites = relaxed perfect lattice (ref_dump),
    displaced config = relaxed final structure (final_dump), after translating the
    final structure by -shift (rigid drift, same estimate as wigner_seitz()).
    Runs only in a separate process (see wigner_seitz_ovito)."""
    from ovito.io import import_file
    from ovito.modifiers import AffineTransformationModifier, WignerSeitzAnalysisModifier
    shift = np.asarray(shift, float)
    pipe = import_file(str(final_dump))
    if np.any(shift != 0):
        tm = [[1, 0, 0, -shift[0]], [0, 1, 0, -shift[1]], [0, 0, 1, -shift[2]]]
        pipe.modifiers.append(AffineTransformationModifier(
            transformation=tm, operate_on={"particles"}))
    ws = WignerSeitzAnalysisModifier()
    ws.reference = import_file(str(ref_dump)).source
    pipe.modifiers.append(ws)
    data = pipe.compute()
    return {"n_vac": int(data.attributes["WignerSeitz.vacancy_count"]),
            "n_int": int(data.attributes["WignerSeitz.interstitial_count"])}


def wigner_seitz_ovito(ref_dump: Path, final_dump: Path, shift: np.ndarray) -> dict:
    """OVITO WS in a fresh Python process: OVITO segfaults when used from the worker
    threads of this driver while other threads run LAMMPS (seen on Triton batch nodes)."""
    cmd = [sys.executable, os.path.abspath(__file__), "--_ws-ovito", str(ref_dump), str(final_dump),
           *(f"{x:.10f}" for x in np.asarray(shift, float))]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"OVITO WS failed ({p.returncode}) for {final_dump}:\n{p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    outdir: Path
    pot_abs: str
    lammps: str
    sites: np.ndarray
    site_ids: np.ndarray
    pe_perfect: float
    pka_id: int
    T: float
    border: float
    t_md: float
    dt_max: float
    xmax: float
    ftol: float
    seed: int
    starts: dict = field(default_factory=dict)   # rep -> start data path
    emax: float = 0.0          # fix dt/reset emax keyword (0 = off)
    dt_min: float = 0.0        # fix dt/reset Tmin [ps] (0 = NULL)
    zero_momentum: bool = False
    ws: str = "numpy"          # "numpy" or "ovito" Wigner-Seitz for the defect decision
    ref_dump: Path | None = None   # relaxed perfect lattice (OVITO WS reference)
    ke_mon: float = 0.0        # border KE monitor shell thickness [Å] (0 = off)
    ke_mon_every: int = 10     # monitor interval [MD steps]
    ke_mon_thr: float = 5.0    # flag a run whose border KE exceeds this [eV]
    ke_halt: bool = False      # stop the MD when the border KE exceeds ke_mon_thr


def run_one(ctx: Ctx, label: str, vec: np.ndarray, rep: int, E: float) -> dict:
    wd = ctx.outdir / "runs" / f"{label}_r{rep:02d}" / f"E_{E:07.2f}"
    res_file = wd / "result.json"
    if res_file.exists():
        return json.loads(res_file.read_text())
    wd.mkdir(parents=True, exist_ok=True)
    speed = math.sqrt(2.0 * E / _mass(ctx.pot_abs) * EV_PER_AMU_TO_A2_PS2)   # Å/ps
    write_recoil_input(wd, ctx.pot_abs, ctx.starts[rep], ctx.pka_id, speed * vec,
                       ctx.T, ctx.border, ctx.seed + 1000 * rep + 7,
                       ctx.t_md, ctx.dt_max, ctx.xmax, ctx.ftol,
                       emax=ctx.emax, n_atoms=len(ctx.sites) if ctx.zero_momentum else 0,
                       dt_min=ctx.dt_min, ke_mon=ctx.ke_mon, ke_mon_every=ctx.ke_mon_every,
                       ke_halt=ctx.ke_mon_thr if (ctx.ke_halt and ctx.ke_mon > 0) else 0.0)
    t0 = time.time()
    _run_lammps(ctx.lammps, wd)
    log = wd / "log.lammps"
    if re.search(r"^BORDER_HALT", log.read_text(), flags=re.M):
        # MD stopped because a border atom exceeded the KE threshold: no CG, no defect count.
        # Marked failed so a scan does not treat it as "no defect" (Ed undefined).
        res = {"direction": label, "repeat": rep, "E": E, "ws": ctx.ws,
               "n_vac": -1, "n_int": -1, "n_displaced": -1, "defect": False,
               "failed": True, "border_halt": True,
               "md_steps": int(_log_value(log, "MD_STEPS")),
               "md_time_ps": _log_value(log, "MD_TIME"),
               "wall_s": round(time.time() - t0, 1),
               **_border_ke_stats(wd / "border_ke.txt", ctx.ke_mon_thr)}
        print(f"  BORDER HALT {wd}: border KE {res.get('border_ke_max', float('nan')):.2f} eV "
              f"(atom {res.get('border_ke_id')}) at {res['md_time_ps']:.3f} ps", flush=True)
        res_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    ids, pos, box = _read_dump(wd / "final.dump")
    if not np.array_equal(ids, ctx.site_ids):
        raise RuntimeError(f"atom ids changed in {wd} (lost atoms?)")
    ws = wigner_seitz(ctx.sites, pos, box)
    shift = ws.pop("shift")
    if ctx.ws == "ovito":
        wo = wigner_seitz_ovito(ctx.ref_dump, wd / "final.dump", shift)
        ws["n_vac_numpy"], ws["n_int_numpy"] = ws["n_vac"], ws["n_int"]
        ws["n_vac"], ws["n_int"] = wo["n_vac"], wo["n_int"]
        if wo["n_vac"] != ws["n_vac_numpy"]:
            print(f"  WARNING {wd}: OVITO n_vac={wo['n_vac']} != numpy {ws['n_vac_numpy']}",
                  flush=True)
    log = wd / "log.lammps"
    res = {
        "direction": label, "repeat": rep, "E": E, "ws": ctx.ws,
        **ws,
        "defect": ws["n_vac"] > 0,
        "dE_relaxed": _log_value(log, "PE_FINAL") - ctx.pe_perfect,
        "md_steps": int(_log_value(log, "MD_STEPS")),
        "md_time_ps": _log_value(log, "MD_TIME"),
        "wall_s": round(time.time() - t0, 1),
        **_cg_stats(log),
        **_border_ke_stats(wd / "border_ke.txt", ctx.ke_mon_thr),
    }
    if res.get("border_hit"):
        print(f"  WARNING {wd}: border KE {res['border_ke_max']:.2f} eV > {ctx.ke_mon_thr} eV "
              f"(atom {res['border_ke_id']} at {res['border_ke_t']:.3f} ps) - cell may be too small",
              flush=True)
    if res["cg_stop"] in ("max iterations", "max force evaluations"):
        print(f"  WARNING {wd}: CG not converged ({res['cg_stop']}, fmax {res['cg_fmax']:.2e} eV/A)",
              flush=True)
    res_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Scan driver (per (direction, repeat) state machine on a shared pool)
# ---------------------------------------------------------------------------

def crit_fp(res: dict) -> bool:
    """Frenkel pair: >= 1 vacant Wigner-Seitz site after relaxation."""
    return bool(res.get("defect", False))


def make_crit_any(bond_de: float):
    """Any defect: Frenkel pair, or no vacancy but E_relaxed - E_perfect > bond_de (bond defect)."""
    def crit(res: dict) -> bool:
        if res.get("failed"):
            return False
        return bool(res.get("defect", False)) or res.get("dE_relaxed", 0.0) > bond_de
    return crit


class Series:
    """Energy scan + bisection for one (direction, repeat) and one defect criterion."""

    def __init__(self, label, vec, rep, energies, batch, refine, crit=crit_fp, kind="FP"):
        self.crit, self.kind = crit, kind
        self.label, self.vec, self.rep = label, vec, rep
        self.queue = list(energies)          # coarse energies, ascending
        self.batch, self.refine = batch, refine
        self.results: dict[float, dict] = {}
        self.inflight: set[float] = set()
        self.hit: float | None = None        # lowest coarse E with a defect
        self.phase = "coarse"
        self.lo = self.hi = None
        self.bisect_job: float | None = None  # energy of the running bisection step
        self.failed: float | None = None      # energy of a failed run -> series aborted

    def next_jobs(self) -> list[float]:
        jobs = []
        if self.phase == "coarse":
            while (self.queue and len(self.inflight) + len(jobs) < self.batch
                   and (self.hit is None or self.queue[0] < self.hit)):
                jobs.append(self.queue.pop(0))
        elif self.phase == "refine" and self.bisect_job is None:
            if self.hi - self.lo > self.refine + 1e-9:
                mid = round(0.5 * (self.lo + self.hi), 4)
                if mid in self.results:          # already known (e.g. from coarse grid)
                    self.update(mid, self.results[mid], bisect=True)
                    return self.next_jobs()
                self.bisect_job = mid
                jobs.append(mid)
            else:
                self.phase = "done"
        return jobs

    def update(self, E: float, res: dict, bisect: bool = False) -> None:
        self.inflight.discard(E)
        self.results[E] = res
        if E == self.bisect_job:
            self.bisect_job, bisect = None, True
        if res.get("failed"):
            # a crashed run is NOT "no defect": abort this series, Ed undefined
            if self.failed is None or E < self.failed:
                self.failed = E
            self.queue.clear()
            self.hi = None
            self.phase = "done"
            print(f"  ABORT {self.label} r{self.rep} ({self.kind}): run at E={E} eV failed",
                  flush=True)
            return
        if self.phase == "coarse":
            if self.crit(res) and (self.hit is None or E < self.hit):
                self.hit = E
            pending_below = any(e < (self.hit if self.hit is not None else math.inf)
                                for e in self.inflight)
            if self.hit is not None and not pending_below:
                clean = [e for e, r in self.results.items() if e < self.hit and not self.crit(r)]
                self.coarse_ed = self.hit
                if clean and self.refine > 0:
                    self.lo, self.hi, self.phase = max(clean), self.hit, "refine"
                else:
                    self.lo = max(clean) if clean else None
                    self.hi, self.phase = self.hit, "done"
            elif self.hit is None and not self.queue and not self.inflight:
                self.coarse_ed, self.phase = math.nan, "done"
        elif self.phase == "refine" and bisect:
            # late coarse results above the hit (batch > 1) are only recorded
            if self.crit(res):
                self.hi = E
            else:
                self.lo = E

    @property
    def ed(self) -> float:
        return self.hi if self.hi is not None else math.nan


def run_scan(ctx: Ctx, series: list[Series], workers: int) -> None:
    """Run all series on one pool. Runs are shared between series with the same
    (direction, repeat) (e.g. the FP and any-defect searches): each (label, rep, E)
    is simulated once; other series requesting it get the cached/pending result."""
    lock = threading.Lock()
    cache: dict[tuple, dict] = {}            # (label, rep, E) -> result
    waiters: dict[tuple, list] = {}          # (label, rep, E) -> [series waiting]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {}

        def feed():
            progress = True
            while progress:                  # cached results can unlock further jobs
                progress = False
                for s in series:
                    for E in s.next_jobs():
                        key = (s.label, s.rep, E)
                        s.inflight.add(E)
                        if key in cache:
                            s.update(E, cache[key])
                            progress = True
                        elif key in waiters:
                            waiters[key].append(s)
                        else:
                            waiters[key] = [s]
                            futs[pool.submit(run_one, ctx, s.label, s.vec, s.rep, E)] = key

        feed()
        while futs:
            done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for f in done:
                key = futs.pop(f)
                label, rep, E = key
                try:
                    res = f.result()
                except Exception as exc:   # treat a crashed run as "no result"
                    print(f"  [{label} r{rep}] E={E:.2f} eV FAILED: {exc}", flush=True)
                    res = {"direction": label, "repeat": rep, "E": E, "defect": False,
                           "n_vac": -1, "n_int": -1, "n_displaced": -1, "failed": True}
                cache[key] = res
                with lock:
                    for s in waiters.pop(key):
                        s.update(E, res)
                print(f"  [{label:>9s} r{rep:02d}] E={E:7.2f} eV  vac={res['n_vac']:3d} "
                      f"int={res['n_int']:3d} displaced={res['n_displaced']:3d}"
                      + (f"  dE={res['dE_relaxed']:.3f} eV  {res['md_steps']} steps "
                         f"{res['md_time_ps']:.2f} ps {res['wall_s']} s"
                         if "dE_relaxed" in res else ""), flush=True)
            feed()


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_outputs(outdir: Path, series_all: list[Series], meta: dict) -> None:
    # all runs (shared between FP and any-defect series -> de-duplicate)
    uniq = {(r["direction"], r["repeat"], r["E"]): r
            for s in series_all for r in s.results.values()}
    rows = [dict(r) for _, r in sorted(uniq.items())]
    crit_any = make_crit_any(meta.get("bond_de", 0.0)) if meta.get("bond_de", 0.0) > 0 else None
    for r in rows:
        r["any_defect"] = crit_any(r) if crit_any else ""
    keys = ["direction", "repeat", "E", "defect", "any_defect", "n_vac", "n_int", "n_displaced",
            "n_vac_numpy", "dE_relaxed", "md_steps", "md_time_ps", "drift", "ws", "wall_s",
            "border_ke_max", "border_ke_t", "border_ke_id", "border_hit", "border_halt",
            "cg_fmax", "cg_stop"]
    with open(outdir / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    series = [s for s in series_all if s.kind == "FP"]
    series_any = [s for s in series_all if s.kind == "any"]
    labels = list(dict.fromkeys(s.label for s in series))
    per_dir = {}
    for lab in labels:
        sa = [s for s in series_any if s.label == lab]
        ss = [s for s in series if s.label == lab]
        eds = np.array([s.ed for s in ss])
        res_ = [(s.hi - s.lo) if (s.lo is not None and s.hi is not None) else math.nan
                for s in ss]
        thr = [s.results.get(s.hi, {}) if s.hi is not None else {} for s in ss]
        per_dir[lab] = {
            "vector": [round(float(x), 6) for x in ss[0].vec],
            "Ed_repeats": [None if math.isnan(e) else float(e) for e in eds],
            "Ed_mean": float(np.nanmean(eds)) if np.any(~np.isnan(eds)) else math.nan,
            "Ed_std": float(np.nanstd(eds)) if np.sum(~np.isnan(eds)) > 1 else math.nan,
            "resolution": float(np.nanmax(res_)) if np.any(~np.isnan(res_)) else math.nan,
            "n_FP_at_Ed": [t.get("n_vac") for t in thr],
            "dE_relaxed_at_Ed": [t.get("dE_relaxed") for t in thr],
            "failed_at_E": [s.failed for s in ss],
            "Ed_any_repeats": [None if math.isnan(s.ed) else float(s.ed) for s in sa],
            # largest border KE over all runs with E <= Ed (the runs that decide Ed)
            "border_ke_max_upto_Ed": [_nmax(r.get("border_ke_max") for e, r in s.results.items()
                                            if s.hi is None or e <= s.hi) for s in ss],
        }
        ea = np.array([s.ed for s in sa], dtype=float)
        per_dir[lab]["Ed_any_mean"] = (float(np.nanmean(ea)) if len(ea) and np.any(~np.isnan(ea))
                                       else math.nan)
    all_eds = np.array([e if e is not None else math.nan
                        for d in per_dir.values() for e in d["Ed_repeats"]], dtype=float)
    lattice = [lab for lab in labels if not lab.startswith("rand")]
    rand = [lab for lab in labels if lab.startswith("rand")]

    def _avg(labs):
        v = np.array([per_dir[l]["Ed_mean"] for l in labs], dtype=float)
        return (float(np.nanmean(v)), int(np.sum(~np.isnan(v)))) if len(v) and np.any(~np.isnan(v)) \
            else (math.nan, 0)

    m_lat, n_lat = _avg(lattice)
    m_rand, n_rand = _avg(rand)

    def fmt(x, w=8, p=2):
        return f"{x:{w}.{p}f}" if x is not None and not (isinstance(x, float) and math.isnan(x)) \
            else f"{'n/a':>{w}s}"

    lines = [
        "Threshold displacement energy (Ed) — Ge diamond, recoil MD + Wigner-Seitz",
        f"Potential   : {meta['pot']}",
        f"Supercell   : {meta['supercell']}^3 conventional cells = {meta['n_atoms']} atoms, "
        f"a0 (0 K relaxed) = {meta['a0']:.5f} Å",
        f"PKA         : atom id {meta['pka_id']} (sublattice A, nearest to box centre)",
        f"T           : {meta['T']} K   repeats: {meta['repeats']}   border thermostat: "
        f"{meta['border']} Å",
        f"MD          : NVE + dt/reset (dt_min {meta.get('dt_min', 0) or 'NULL'} ps, dt_max {meta['dt_max']} ps, xmax {meta['xmax']} Å"
        + (f", emax {meta['emax']} eV" if meta.get("emax", 0) > 0 else "") + "), "
        f"{meta['t_md']} ps, then CG (ftol {meta['ftol']} eV/Å)"
        + ("; total momentum zeroed after the kick" if meta.get("zero_momentum") else ""),
        f"Defect test : Wigner-Seitz ({meta.get('ws', 'numpy')}) vs the relaxed perfect lattice"
        + (f"; any-defect = FP or dE_relaxed > {meta['bond_de']} eV" if meta.get("bond_de", 0) > 0
           else ""),
        f"Scan        : {meta['energies_desc']}; bisection to {meta['refine']} eV"
        if meta["refine"] > 0 else f"Scan        : {meta['energies_desc']}; no refinement",
        "Ed = lowest recoil energy leaving >= 1 vacancy after relaxation. "
        "'n/a' = no defect up to E_max.",
        "Reference   : TODO (DFT/GAP to be computed)",
        "",
        f"{'dir':>10s} {'Ed_mean':>8s} {'Ed_std':>8s} {'res':>6s} {'Ed_any':>8s}  "
        f"{'Ed per repeat':<28s} {'nFP@Ed':<10s} {'brdKE':>7s} {'DFT_ref':>8s} {'GAP_ref':>8s}",
    ]
    for lab, d in per_dir.items():
        reps = " ".join(fmt(e, 6, 2).strip() for e in d["Ed_repeats"])
        nfp = ",".join(str(x) for x in d["n_FP_at_Ed"])
        lines.append(f"{lab:>10s} {fmt(d['Ed_mean'])} {fmt(d['Ed_std'])} {fmt(d['resolution'], 6, 2)}"
                     f" {fmt(d['Ed_any_mean'])}"
                     f"  {reps:<28s} {nfp:<10s} "
                     f"{fmt(_nmax(d['border_ke_max_upto_Ed']), 6, 2)}{'!' if _nmax(d['border_ke_max_upto_Ed']) > meta.get('border_ke', 5.0) else ' '}"
                     f" {fmt(DFT_REF.get(lab, math.nan))} "
                     f"{fmt(GAP_REF.get(lab, math.nan))}")
    lines += [
        "",
        f"Mean over lattice directions ({n_lat}): {fmt(m_lat).strip()} eV",
        f"Mean over random directions  ({n_rand}): {fmt(m_rand).strip()} eV",
        f"Min Ed over all runs              : {fmt(float(np.nanmin(all_eds)) if np.any(~np.isnan(all_eds)) else math.nan).strip()} eV",
        "",
        "Note: n_vac counts vacancies (= Frenkel pairs) in the relaxed final cell; "
        "dE_relaxed = E_relaxed - E_perfect is in runs.csv.",
        f"brdKE = largest per-atom kinetic energy [eV] in the {meta.get('ke_mon', 0)} A border shell "
        f"over the runs with E <= Ed; '!' = above {meta.get('border_ke', 5.0)} eV "
        "(energy reached the border: cell may be too small for this direction).",
    ]
    text = "\n".join(lines) + "\n"
    (outdir / "threshold_displacement.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    summary = {"meta": meta, "directions": per_dir,
               "mean_lattice_dirs": m_lat, "mean_random_dirs": m_rand,
               "DFT_REF": DFT_REF, "GAP_REF": GAP_REF}
    (outdir / "threshold_displacement.json").write_text(
        json.dumps(summary, indent=2, default=lambda x: None), encoding="utf-8")
    plot(outdir, per_dir, m_lat, m_rand, meta)


def plot(outdir: Path, per_dir: dict, m_lat: float, m_rand: float, meta: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labs = list(per_dir)
    x = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * len(labs) + 2), 4))
    for i, lab in enumerate(labs):
        d = per_dir[lab]
        reps = [e for e in d["Ed_repeats"] if e is not None]
        if reps:
            ax.scatter([i] * len(reps), reps, color="0.6", s=14, zorder=2)
        if not math.isnan(d["Ed_mean"]):
            ax.errorbar(i, d["Ed_mean"], yerr=0 if math.isnan(d["Ed_std"]) else d["Ed_std"],
                        fmt="o", color="C0", capsize=3, zorder=3)
        else:
            ax.annotate(f">{meta['e_max']:g}", (i, meta["e_max"]), ha="center",
                        va="bottom", fontsize=8, color="C3")
        ref = DFT_REF.get(lab)
        if ref is not None and not math.isnan(ref):
            ax.plot(i, ref, "k_", ms=14, mew=2, zorder=4)
    if not math.isnan(m_lat):
        ax.axhline(m_lat, color="C0", ls="--", lw=1, label=f"mean lattice dirs {m_lat:.1f} eV")
    if not math.isnan(m_rand):
        ax.axhline(m_rand, color="C1", ls=":", lw=1, label=f"mean random dirs {m_rand:.1f} eV")
    ax.set_xticks(x)
    ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_xticklabels([f"[{l.replace('m', '-')}]" if not l.startswith("rand") else l
                        for l in labs], rotation=45 if len(labs) > 10 else 0, fontsize=8)
    ax.set_ylabel("$E_d$ (eV)")
    ax.set_title(f"Threshold displacement energy, Ge ({meta['n_atoms']} atoms, "
                 f"{meta['T']} K)", fontsize=10)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "threshold_displacement.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def pick_pka(ids: np.ndarray, pos: np.ndarray, box: np.ndarray, a0: float) -> int:
    """Sublattice-A atom (fractional (0,0,0) of the conventional cell) closest to the centre."""
    lo = box[:, 0]
    q = np.rint(4.0 * (pos - lo) / a0).astype(int) % 4
    on_a = np.all(q % 2 == 0, axis=1)
    centre = lo + 0.5 * (box[:, 1] - box[:, 0])
    d = np.linalg.norm(pos - centre, axis=1)
    d[~on_a] = np.inf
    return int(ids[int(np.argmin(d))])


def run(args) -> None:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pot_abs = str(Path(args.pot).resolve())
    n = args.supercell

    T = max(0.0, args.temperature)
    repeats = args.repeats
    if T == 0 and repeats > 1:
        print("  T = 0 K: all repeats would be identical -> using --repeats 1")
        repeats = 1

    if args.energies:
        energies = sorted(float(e) for e in args.energies.split(","))
        e_desc = "E = " + ", ".join(f"{e:g}" for e in energies) + " eV"
    else:
        energies = [round(e, 4) for e in
                    np.arange(args.e_min, args.e_max + 1e-9, args.e_step)]
        e_desc = f"E = {args.e_min:g} → {args.e_max:g} eV in {args.e_step:g} eV steps"

    dirs = []
    if args.directions_file:
        dirs += read_directions_file(args.directions_file)
    elif args.directions.strip():
        dirs += [parse_direction(t) for t in args.directions.split(",") if t.strip()]
    dirs += random_directions(args.n_random, args.random_seed)
    if not dirs:
        sys.exit("No directions given")

    print("=== Threshold displacement energy ===")
    print(f"  Potential : {args.pot}")
    print(f"  Supercell : {n}x{n}x{n} = {8 * n ** 3} atoms  |  T = {T} K  |  repeats = {repeats}")
    print(f"  Directions: {len(dirs)}: " + (', '.join(l for l, _ in dirs) if len(dirs) <= 30
                                           else ', '.join(l for l, _ in dirs[:30]) + ", ..."))
    print(f"  Energies  : {e_desc}")
    print(f"  LAMMPS    : {args.lammps}  |  workers = {args.workers}  batch = {args.batch}")

    perfect = prepare_perfect(outdir, pot_abs, n, args.a0, args.lammps)
    ids, sites, box = _read_dump(outdir / "prep" / "perfect" / "perfect.dump")
    pka_id = pick_pka(ids, sites, box, perfect["a0"])
    print(f"  a0 (relaxed) = {perfect['a0']:.5f} Å   E_perfect = {perfect['pe']:.4f} eV   "
          f"PKA id = {pka_id} at {sites[ids == pka_id][0].round(3)}")

    ke_mon = args.border_ke_shell if args.border_ke_shell >= 0 else (args.border or 5.76)
    print(f"  Border KE monitor: " + (f"shell {ke_mon} Å, {'HALT' if args.border_ke_halt else 'flag'} "
          f"> {args.border_ke} eV, every {args.border_ke_every} steps" if ke_mon > 0 else "off"))
    ctx = Ctx(outdir=outdir, pot_abs=pot_abs, lammps=args.lammps, sites=sites, site_ids=ids,
              pe_perfect=perfect["pe"], pka_id=pka_id, T=T, border=args.border,
              t_md=args.t_md, dt_max=args.dt_max, xmax=args.xmax, ftol=args.ftol,
              seed=args.seed, emax=args.emax, dt_min=args.dt_min, zero_momentum=args.zero_momentum, ws=args.ws,
              ref_dump=(outdir / "prep" / "perfect" / "perfect.dump").resolve(),
              ke_mon=ke_mon, ke_mon_every=args.border_ke_every, ke_mon_thr=args.border_ke,
              ke_halt=args.border_ke_halt)
    if args.ws == "ovito":
        import importlib.util
        if importlib.util.find_spec("ovito") is None:  # fail early; OVITO itself runs in subprocesses
            raise ImportError("--ws ovito needs the ovito package")
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, repeats))) as pool:
        starts = list(pool.map(
            lambda r: prepare_equil(outdir, pot_abs, T, args.t_equil, args.seed + r, r,
                                    args.lammps), range(repeats)))
    ctx.starts = dict(enumerate(starts))

    refine = 0.0 if args.no_refine else args.refine
    series = [Series(lab, vec, rep, energies, max(1, args.batch), refine)
              for lab, vec in dirs for rep in range(repeats)]
    if args.bond_de > 0:   # second search per direction: any defect (FP or bond defect)
        crit_any = make_crit_any(args.bond_de)
        series += [Series(lab, vec, rep, energies, max(1, args.batch), refine,
                          crit=crit_any, kind="any")
                   for lab, vec in dirs for rep in range(repeats)]
    t0 = time.time()
    run_scan(ctx, series, args.workers)
    print(f"  Scan finished in {time.time() - t0:.0f} s")

    meta = {
        "pot": args.pot, "supercell": n, "n_atoms": perfect["n_atoms"], "a0": perfect["a0"],
        "pe_perfect": perfect["pe"], "pka_id": pka_id, "T": T, "repeats": repeats,
        "border": args.border, "t_md": args.t_md, "dt_max": args.dt_max, "xmax": args.xmax,
        "ftol": args.ftol, "refine": refine, "energies_desc": e_desc,
        "e_max": max(energies), "seed": args.seed,
        "emax": args.emax, "dt_min": args.dt_min, "zero_momentum": args.zero_momentum, "ws": args.ws,
        "ke_mon": ke_mon, "border_ke": args.border_ke, "border_ke_every": args.border_ke_every,
        "border_ke_halt": args.border_ke_halt,
        "bond_de": args.bond_de, "directions_file": args.directions_file,
    }
    write_outputs(outdir, series, meta)


def main():
    p = argparse.ArgumentParser(
        description="Threshold displacement energy of Ge via recoil MD (LAMMPS mtp+nlh).")
    p.add_argument("--pot", required=True, help="Path to potential (.mtp/.almtp)")
    p.add_argument("--supercell", type=int, default=6,
                   help="Conventional diamond cells per edge (default 6 -> 1728 atoms)")
    p.add_argument("--a0", type=float, default=5.76,
                   help="Initial lattice constant guess [Å]; box is relaxed at 0 K (default 5.76)")
    p.add_argument("--temperature", "-T", type=float, default=10.0,
                   help="Lattice temperature [K]; 0 = perfect static lattice (default 10)")
    p.add_argument("--t-equil", type=float, default=2.0,
                   help="NVT thermalisation time per repeat [ps] (default 2.0)")
    p.add_argument("--repeats", type=int, default=1,
                   help="Independent thermal seeds per direction (T > 0 only; default 1)")
    p.add_argument("--seed", type=int, default=12345, help="Base random seed (default 12345)")
    p.add_argument("--directions", default=DEFAULT_DIRECTIONS,
                   help=f"Comma-separated Miller directions (default {DEFAULT_DIRECTIONS}); "
                        f"'' for none")
    p.add_argument("--n-random", type=int, default=0,
                   help="Additional uniformly random directions (default 0)")
    p.add_argument("--random-seed", type=int, default=2026,
                   help="Seed for random directions (default 2026)")
    p.add_argument("--e-min", type=float, default=4.0, help="Scan start [eV] (default 4)")
    p.add_argument("--e-max", type=float, default=60.0, help="Scan end [eV] (default 60)")
    p.add_argument("--e-step", type=float, default=2.0, help="Scan step [eV] (default 2)")
    p.add_argument("--energies", default=None,
                   help="Explicit comma-separated energy list [eV]; overrides --e-min/max/step")
    p.add_argument("--refine", type=float, default=0.5,
                   help="Bisection resolution [eV] after the coarse scan (default 0.5)")
    p.add_argument("--no-refine", action="store_true", help="Skip bisection refinement")
    p.add_argument("--t-md", type=float, default=3.0, help="Recoil MD time [ps] (default 3.0)")
    p.add_argument("--dt-max", type=float, default=0.002,
                   help="Max timestep for fix dt/reset [ps] (default 0.002)")
    p.add_argument("--dt-min", type=float, default=0.0,
                   help="Min timestep for fix dt/reset [ps] (default 0 = NULL; ilearn cascades 1e-6)")
    p.add_argument("--xmax", type=float, default=0.05,
                   help="Max displacement per step for fix dt/reset [Å] (default 0.05)")
    p.add_argument("--border", type=float, default=0.0,
                   help="Thickness [Å] of a Langevin border shell at T (default 0 = pure NVE)")
    p.add_argument("--ftol", type=float, default=1e-4,
                   help="Force tolerance of the final CG minimisation [eV/Å] (default 1e-4)")
    p.add_argument("--emax", type=float, default=0.0,
                   help="fix dt/reset 'emax' keyword [eV]: max energy change per step "
                        "(ilearn uses 10; default 0 = keyword not used)")
    p.add_argument("--zero-momentum", action="store_true",
                   help="After the kick, zero the total momentum (PKA keeps exactly E; the "
                        "lattice gets -p/(N-1) per atom) instead of letting the crystal drift")
    p.add_argument("--ws", choices=["numpy", "ovito"], default="numpy",
                   help="Wigner-Seitz implementation deciding the defect: own numpy/scipy code "
                        "(default) or OVITO WignerSeitzAnalysisModifier (numpy result kept in "
                        "runs.csv as a cross-check)")
    p.add_argument("--bond-de", type=float, default=0.0,
                   help="If > 0, also search a second threshold per direction for ANY defect: "
                        "Frenkel pair or E_relaxed - E_perfect > BOND_DE eV (bond defect). "
                        "Runs are shared with the FP search (default 0 = off)")
    p.add_argument("--border-ke-shell", type=float, default=-1.0,
                   help="Border kinetic-energy monitor (cell-size check): thickness [Å] of the "
                        "monitored shell at the box faces; -1 (default) = same as --border, or "
                        "5.76 Å if --border 0; 0 = off. Writes border_ke.txt per run.")
    p.add_argument("--border-ke", type=float, default=5.0,
                   help="Flag a run if any atom in the monitored shell exceeds this kinetic "
                        "energy [eV] (default 5, as tde_protocol/input1.lmp). Recorded, not halted.")
    p.add_argument("--border-ke-halt", action="store_true",
                   help="Stop the MD as soon as a border atom exceeds --border-ke (run recorded "
                        "as border_halt with time/atom; no CG or defect count; counts as failed)")
    p.add_argument("--border-ke-every", type=int, default=10,
                   help="Border monitor interval in MD steps (default 10)")
    p.add_argument("--directions-file", default=None,
                   help="Text file with direction unit vectors (cols x y z [theta phi side name]); "
                        "overrides --directions")
    p.add_argument("--workers", type=int, default=4,
                   help="Concurrent LAMMPS runs (default 4)")
    p.add_argument("--batch", type=int, default=1,
                   help="Coarse-scan energies run concurrently per (direction, repeat); "
                        "1 = strictly sequential scan, larger = faster but wasted runs above Ed "
                        "(default 1)")
    p.add_argument("--lammps", default=DEFAULT_LAMMPS,
                   help="LAMMPS command, may include launcher, e.g. "
                        "'srun --exact -n 4 -c 1 lmp_mpi' (default: serial lmp_mpi)")
    p.add_argument("--outdir", default=None,
                   help="Output directory (default results/tests/<pot parent dir>/threshold_displacement)")
    p.add_argument("--backend", choices=["lammps", "quip"], default="lammps",
                   help="'lammps' (default): pair_style mtp+nlh. 'quip': LAMMPS pair_style quip, "
                        "--pot = GAP .xml (give --lammps 'srun --mpi=pmix --exact -n K lmp' with "
                        "K x --workers <= allocated tasks)")
    lammps_pair.add_cli_args(p)
    args = p.parse_args()
    lammps_pair.setup_backend(args, default_lammps=DEFAULT_LAMMPS)

    if args.outdir is None:
        args.outdir = str(Path("results/tests") / lammps_pair.run_name(args.pot)
                          / "threshold_displacement")
    run(args)


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--_ws-ovito":   # internal: OVITO WS worker process
        print(json.dumps(_ws_ovito_inproc(sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:7]])))
    else:
        main()
