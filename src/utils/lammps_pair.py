"""LAMMPS pair_style block for the LAMMPS backends of src/physical_validation/.

  lammps     --pot is an mtp+nlh .mtp/.almtp file: the `pair_style hybrid/overlay mtp nlh` block already
             written in config/lammps/*.in, elastic_constant/potential.mod and melting_point.py.
  lammps-sw  --pot is a directory holding nlh-SW.table and Ge_3body.sw
             (results/potentials/ref/sw_nordlund1998_nlh): the SW cascade setup of
             ml4cascades/potentials/sw.py, three-body-only SW (Nordlund 1998, A = 0) + the NLH pair table.
  quip       --pot is a GAP/QUIP .xml file: `pair_style quip` +
             `pair_coeff * * <xml> "Potential xml_label=<label>" 32` (LAMMPS built with the QUIP package).
             The label is --xml-label, or read from the first `<Potential label="...">` of the XML.
             Data files get an "Atom Type Labels" (1 Ge) + "Masses" (72.64) section, every
             `mass 1 ...` line is set to 72.64 and `labelmap atom 1 Ge` follows every create_box.

The potential kind is read from --pot (file = MTP, directory = SW, *.xml = QUIP), so the input-rendering
code only has to pass its rendered text through apply() (and write data files with write_data());
--backend lammps-sw / quip in the scripts just check --pot (setup_backend) and then take the ordinary
LAMMPS code path. Nothing changes for an MTP --pot.
"""

from __future__ import annotations  # PEP 604 annotations on Python 3.9 (ovito-env)

import os
import re
from pathlib import Path

SW_TABLE = "nlh-SW.table"
SW_FILE = "Ge_3body.sw"
# same table resolution as the SW cascades (memory: several GB per MPI rank)
SW_TABLE_N = 100000000

QUIP_MASS = 72.64
QUIP_Z = 32
# default LAMMPS command for --backend quip when --lammps is not given (override with $LAMMPS_QUIP_CMD)
QUIP_LAMMPS_CMD = os.environ.get(
    "LAMMPS_QUIP_CMD",
    f"srun --mpi=pmix --exact -n {os.environ.get('SLURM_NTASKS', '1')} lmp")

_MTP_BLOCK = re.compile(r"^pair_style\s+hybrid/overlay mtp nlh\n(?:pair_coeff[^\n]*\n)+", re.M)
_MASS_LINE = re.compile(r"^(\s*mass\s+(?:1|\*)\s+)[-\d.eE+]+", re.M)
_CREATE_BOX = re.compile(r"^\s*create_box\b[^\n]*", re.M)

# set by configure() (from --xml-label / --label)
_XML_LABEL = None
_PLOT_LABEL = None


def is_sw(pot) -> bool:
    return pot is not None and Path(pot).is_dir()


def is_quip(pot) -> bool:
    return pot is not None and str(pot).lower().endswith(".xml")


def check_sw(pot) -> None:
    """Exit unless `pot` is a directory with both SW files (for --backend lammps-sw)."""
    d = Path(pot)
    missing = [f for f in (SW_TABLE, SW_FILE) if not (d / f).is_file()]
    if not d.is_dir() or missing:
        raise SystemExit(f"--backend lammps-sw needs --pot <dir with {SW_TABLE} and {SW_FILE}>, "
                         f"e.g. results/potentials/ref/sw_nordlund1998_nlh; got {pot}")


def check_quip(pot) -> None:
    """Exit unless `pot` is an existing GAP .xml file (for --backend quip)."""
    if not (is_quip(pot) and Path(pot).is_file()):
        raise SystemExit(f"--backend quip needs --pot <GAP potential .xml>; got {pot}")


def read_xml_label(pot) -> str:
    """First `<Potential label="...">` of a QUIP xml (the top-level Sum/GAP potential)."""
    pat = re.compile(r'<Potential\s+label="([^"]+)"')
    with open(pot, errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                return m.group(1)
    raise SystemExit(f"no <Potential label=...> in {pot}; pass --xml-label")


def xml_label(pot) -> str:
    return _XML_LABEL or read_xml_label(pot)


def sw_block(pot) -> str:
    d = Path(pot).absolute()
    return (f"pair_style  hybrid/overlay table linear {SW_TABLE_N} sw\n"
            f"pair_coeff  * * table {d / SW_TABLE} NLH_GE\n"
            f"pair_coeff  * * sw {d / SW_FILE} Ge\n")


def quip_block(pot) -> str:
    return (f"pair_style  quip\n"
            f"pair_coeff  * * {Path(pot).resolve()} \"Potential xml_label={xml_label(pot)}\" {QUIP_Z}\n")


def pair_lines(pot) -> list[str]:
    """pair_style/pair_coeff lines for a SW or QUIP --pot (for scripts that build pair commands as a list)."""
    return (sw_block(pot) if is_sw(pot) else quip_block(pot)).splitlines()


def apply(text: str, pot) -> str:
    """Return a rendered LAMMPS input with its mtp+nlh block replaced by the SW / QUIP block
    if `pot` is SW / QUIP (unchanged for an MTP pot)."""
    if is_sw(pot):
        block = sw_block(pot)
    elif is_quip(pot):
        block = quip_block(pot)
    else:
        return text
    new, n = _MTP_BLOCK.subn(lambda m: block, text)
    if n != 1:
        raise RuntimeError(f"expected one 'pair_style hybrid/overlay mtp nlh' block, found {n}")
    return set_mass(new, pot)


def set_mass(text: str, pot) -> str:
    """For a QUIP pot (else unchanged): set every `mass 1 <m>` line of a LAMMPS input to 72.64 and
    add `labelmap atom 1 Ge` after every create_box, so data files LAMMPS writes carry the
    'Atom Type Labels' section too."""
    if not is_quip(pot):
        return text
    text = _MASS_LINE.sub(lambda m: f"{m.group(1)}{QUIP_MASS}", text)
    return _CREATE_BOX.sub(lambda m: f"{m.group(0)}\nlabelmap    atom 1 Ge", text)


def add_type_labels(path) -> None:
    """Insert 'Atom Type Labels' (1 Ge) and, if missing, 'Masses' (72.64) sections into a
    single-type LAMMPS data file, just before its Atoms section."""
    path = Path(path)
    text = path.read_text()
    if "Atom Type Labels" in text:
        return
    sec = "Atom Type Labels\n\n1 Ge\n\n"
    if not re.search(r"^\s*Masses\s*$", text, re.M):
        sec += f"Masses\n\n1 {QUIP_MASS}\n\n"
    new, n = re.subn(r"^(?=Atoms\b)", sec, text, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError(f"no Atoms section in {path}")
    path.write_text(new)


def write_data(path, atoms, pot) -> None:
    """ASE lammps-data (atom_style atomic) writer; for a QUIP pot also adds the type-label/mass sections."""
    from ase.io import write as ase_write
    ase_write(str(path), atoms, format="lammps-data", atom_style="atomic")
    if is_quip(pot):
        add_type_labels(path)


def label(pot) -> str:
    if is_sw(pot):
        return "SW 1998 + NLH table"
    if is_quip(pot):
        return f"quip ({xml_label(pot)})"
    return "mtp+nlh"


def model_label(pot, default: str = "MTP") -> str:
    """Name of the potential for plot legends / report headers: --label, else 'GAP' for a QUIP pot,
    else `default` (the scripts' former hard-coded 'MTP')."""
    if _PLOT_LABEL:
        return _PLOT_LABEL
    return "GAP" if is_quip(pot) else default


def run_name(pot) -> str:
    """Default results/tests/<run_name>/ for --pot: the .xml stem for QUIP (Ge-train_v1.xml -> Ge-train_v1),
    else the potential's parent directory name (unchanged MTP behaviour)."""
    return Path(pot).stem if is_quip(pot) else Path(pot).resolve().parent.name


# ---------------------------------------------------------------------------
# CLI helpers shared by the scripts
# ---------------------------------------------------------------------------

def add_cli_args(parser) -> None:
    """--xml-label and --label options (used with --backend quip)."""
    parser.add_argument("--xml-label", default=None,
                        help="QUIP: xml_label for pair_coeff (default: read from the first "
                             "<Potential label=...> in --pot)")
    parser.add_argument("--label", default=None,
                        help="Potential name in plot legends / reports (default: 'GAP' for "
                             "--backend quip, else 'MTP')")


def configure(xml_label: str | None = None, plot_label: str | None = None) -> None:
    global _XML_LABEL, _PLOT_LABEL
    _XML_LABEL = xml_label
    _PLOT_LABEL = plot_label


def setup_backend(args, attr: str = "backend", lammps_value: str = "lammps",
                  default_lammps=None, lammps_attr: str = "lammps") -> None:
    """Common handling of the pseudo-backends after argparse:
      'lammps-sw' -> check --pot is the SW directory, then `lammps_value`;
      'quip'      -> check --pot is a .xml, then `lammps_value`; if --lammps was left at
                     `default_lammps` (the MTP binary) it becomes QUIP_LAMMPS_CMD.
    Also applies --xml-label / --label (if the parser has them)."""
    global _PLOT_LABEL
    configure(getattr(args, "xml_label", None), getattr(args, "label", None))
    value = getattr(args, attr)
    if value == "lammps-sw":
        check_sw(args.pot)
        setattr(args, attr, lammps_value)
    elif value == "quip":
        check_quip(args.pot)
        _PLOT_LABEL = _PLOT_LABEL or "GAP"  # so model_label() is right even where --pot isn't passed
        print(f"  QUIP potential {args.pot}, xml_label={xml_label(args.pot)}")
        setattr(args, attr, lammps_value)
        if hasattr(args, lammps_attr) and getattr(args, lammps_attr) in (None, default_lammps):
            setattr(args, lammps_attr, QUIP_LAMMPS_CMD)
            print(f"  LAMMPS command: {QUIP_LAMMPS_CMD}")
