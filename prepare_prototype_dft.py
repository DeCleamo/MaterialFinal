"""Prepare CP2K inputs for the Ti–Nb–N prototype and rocksalt endpoints."""

import argparse
from pathlib import Path


BASIS_CHARGES = {"Ti": 12, "Nb": 13, "N": 5}


def read_prototype(path):
    lines = path.read_text().splitlines()
    if lines[1].strip() != "1.0" or lines[7].strip() != "Direct":
        raise ValueError(f"Expected the generated POSCAR format in {path}")
    cell = lines[2:5]
    species = lines[5].split()
    counts = list(map(int, lines[6].split()))
    elements = [symbol for symbol, count in zip(species, counts, strict=True) for _ in range(count)]
    positions = [tuple(line.split()) for line in lines[8:]]
    coordinates = list(zip(elements, positions, strict=True))
    return cell, coordinates


def compact_rocksalt():
    """Build Ti4NbN5 from a five-formula-unit rocksalt cell at a = 4.24 Å."""
    # The cell is a determinant-five transform of the TiN primitive lattice.
    cell = ["2.12 -4.24 -2.12", "0.0 0.0 -4.24", "4.24 2.12 -2.12"]
    coordinates = []
    for site in range(5):
        position = (2 * site, 2 * site, 4 * site)
        coordinates.append(("Nb" if site == 0 else "Ti", tuple(f"{v % 10 / 10:g}" for v in position)))
        nitrogen = (position[0], position[1] + 5, position[2])
        coordinates.append(("N", tuple(f"{v % 10 / 10:g}" for v in nitrogen)))
    return cell, coordinates


def make_input(name, cell, coordinates, cutoff, kpoints, relax):
    kinds = "\n".join(
        f"""    &KIND {symbol}
      ELEMENT {symbol}
      BASIS_SET DZVP-MOLOPT-PBE-GTH-q{BASIS_CHARGES[symbol]}
      POTENTIAL GTH-PBE-q{BASIS_CHARGES[symbol]}
    &END KIND"""
        for symbol in sorted({symbol for symbol, _ in coordinates})
    )
    axes = "\n".join(f"      {axis} {vector}" for axis, vector in zip("ABC", cell, strict=True))
    sites = "\n".join(f"      {symbol} {' '.join(position)}" for symbol, position in coordinates)
    run_type = "CELL_OPT" if relax else "ENERGY"
    cell_opt = """
&MOTION
  &CELL_OPT
    OPTIMIZER BFGS
    MAX_ITER 100
    MAX_FORCE 0.00045
    PRESSURE_TOLERANCE 100
  &END CELL_OPT
&END MOTION
""" if relax else ""
    return f"""! PBE screening setup. Check basis, cutoff, k-point, and geometry convergence
! before interpreting energies. Compare with references using identical settings.
&GLOBAL
  PROJECT {name}
  RUN_TYPE {run_type}
  PRINT_LEVEL LOW
&END GLOBAL

&FORCE_EVAL
  METHOD Quickstep
  STRESS_TENSOR ANALYTICAL
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT_UZH
    POTENTIAL_FILE_NAME POTENTIAL_UZH
    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF 50
    &END MGRID
    &KPOINTS
      SCHEME MONKHORST-PACK {' '.join(map(str, kpoints))}
    &END KPOINTS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 100
      ADDED_MOS 60
      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION
      &SMEAR
        METHOD FERMI_DIRAC
        ELECTRONIC_TEMPERATURE [K] 300
      &END SMEAR
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.2
        NBROYDEN 8
      &END MIXING
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
{axes}
      PERIODIC XYZ
    &END CELL
    &COORD
      SCALED
{sites}
    &END COORD
{kinds}
  &END SUBSYS
&END FORCE_EVAL
{cell_opt}"""


def main():
    prototype = Path(__file__).resolve().parent / "results/electrode_prototype"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compact", action="store_true", help="Use the 10-atom Ti4NbN5 cell and matched references")
    parser.add_argument("--cutoff", type=int, default=400, help="Plane-wave grid cutoff in Ry")
    parser.add_argument("--kpoints", type=int, nargs=3, default=(2, 2, 1))
    parser.add_argument("--relax", action="store_true", help="Allow the atoms and cell to relax")
    args = parser.parse_args()
    if args.output is None:
        args.output = prototype / ("dft_compact" if args.compact else "dft")
    if args.cutoff <= 0 or min(args.kpoints) <= 0:
        parser.error("Cutoff and all k-point dimensions must be positive.")

    if args.compact:
        cell, coordinates = compact_rocksalt()
        structures = {"Ti4NbN5": (cell, coordinates)}
    else:
        structures = {path.stem: read_prototype(path)
                      for path in sorted((prototype / "structures").glob("*.vasp"))}
        cell, coordinates = structures["Ti0.9Nb0.1N"]
    for metal in ("Ti", "Nb"):
        structures[metal + "N"] = (
            cell, [(symbol if symbol == "N" else metal, position) for symbol, position in coordinates]
        )

    args.output.mkdir(parents=True, exist_ok=True)
    for formula, (cell, coordinates) in structures.items():
        (args.output / f"{formula}.inp").write_text(
            make_input(formula, cell, coordinates, args.cutoff, args.kpoints, args.relax)
        )
    print(f"Saved {len(structures)} CP2K inputs in {args.output}")


if __name__ == "__main__":
    main()
