"""Rebuild the Ti4NbN5 energy comparisons from the archived Quantum ESPRESSO runs."""

import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path


DEFAULT_RUNS = Path(__file__).resolve().parent / "results/electrode_prototype/qe"
RY_TO_EV = 13.605693122994
BOHR_TO_ANGSTROM = 0.529177210903
COUNTS = {
    "Ti4NbN5": Counter(Ti=4, Nb=1, N=5),
    "TiN": Counter(Ti=1, N=1),
    "NbN": Counter(Nb=1, N=1),
    "hexNbN": Counter(Nb=1, N=1),
    "TiNbN2": Counter(Ti=1, Nb=1, N=2),
}
REFERENCES = {
    "4 TiN + rocksalt NbN": {"TiN": 4, "NbN": 1},
    "4 TiN + hexagonal NbN": {"TiN": 4, "hexNbN": 1},
    "3 TiN + trigonal TiNbN2": {"TiN": 3, "TiNbN2": 1},
}
# Mesh dimensions for the ten-, two- and four-atom cells, respectively.
MESHES = {
    "relax": (3, 6, 5),
    "dense": (5, 10, 8),
    "fine": (6, 12, 10),
    "refine": (5, 10, None),
    "check": (6, 12, None),
}
PSEUDO_MD5 = {
    "N": "95339753478d7afb44899504a8723017",
    "Nb": "573aab8a2fa660278ed4a62cd769473f",
    "Ti": "88a00a6731bd790ddea75d31a80cb452",
}


def geometry(text, nat):
    """Read the cell and fractional positions in the supplied QE input/output format."""
    cell = text.split("CELL_PARAMETERS", 1)[1].splitlines()
    sites = text.split("ATOMIC_POSITIONS", 1)[1].splitlines()
    if "angstrom" not in cell[0] or "crystal" not in sites[0]:
        raise ValueError("Expected lattice in angstrom and fractional coordinates")
    return [line.split() for line in cell[1:4] + sites[1:1 + nat]]


def read_run(folder, phase, stage, grid, relaxed_geometry=None):
    stem = f"{phase}.{stage}"
    inp = (folder / f"{stem}.in").read_text()
    log = (folder / f"{stem}.out").read_text()
    nat = sum(COUNTS[phase].values())
    if ("JOB DONE." not in log or "convergence NOT achieved" in log
            or "Error in routine" in log or f"Reading input from {stem}.in" not in log):
        raise ValueError(f"{stem} is incomplete or has a mismatched log")
    if not re.search(rf"number of atoms/cell\s*=\s*{nat}\b", log):
        raise ValueError(f"Wrong atom count in {stem}")
    sites = geometry(inp, nat)
    if Counter(row[0] for row in sites[3:]) != COUNTS[phase]:
        raise ValueError(f"Wrong composition in {stem}")
    if inp.split("K_POINTS automatic")[-1].split() != [str(grid)] * 3 + ["0"] * 3:
        raise ValueError(f"Unexpected k-point mesh in {stem}")
    checksums = set(re.findall(r"MD5 check sum: (\w+)", log))
    if checksums != {PSEUDO_MD5[s] for s in COUNTS[phase]}:
        raise ValueError(f"Unexpected pseudopotentials in {stem}")
    if not all(re.search(pattern, log) for pattern in (
        r"kinetic-energy cutoff\s*=\s*40\.0+\s+Ry",
        r"charge density cutoff\s*=\s*320\.0+\s+Ry",
        r"Marzari-Vanderbilt smearing, width \(Ry\)=\s*0\.0150",
    )):
        raise ValueError(f"Unexpected cutoffs or smearing in {stem}")

    if stage != "relax" and sites != relaxed_geometry:
        raise ValueError(f"{stem} changed the relaxed geometry")
    if stage in ("relax", "refine"):
        if "bfgs converged" not in log or "End final coordinates" not in log:
            raise ValueError(f"Unfinished relaxation in {stem}")
        block, log = log.split("End final coordinates", 1)
        relaxed_geometry = geometry(block.split("Begin final coordinates")[-1], nat)

    # For vc-relax, read the final SCF after the plane-wave basis was rebuilt.
    energies = re.findall(r"^!\s+total energy\s*=\s*([-\d.]+) Ry", log, re.M)
    forces = re.findall(r"atom\s+\d+ type\s+\d+\s+force =\s*([^\n]+)", log)
    if len(energies) != 1 or len(forces) != nat or "convergence has been achieved" not in log:
        raise ValueError(f"Missing or ambiguous final SCF in {stem}")
    max_force = max(math.hypot(*map(float, row.split())) for row in forces)
    stress = re.search(r"total\s+stress.*P=\s*([-\d.]+)\n((?:.*\n){3})", log)
    if not stress:
        raise ValueError(f"Missing stress tensor in {stem}")
    # QE prints each stress row twice. The final three entries are in kbar.
    max_stress = max(abs(float(v)) for line in stress[2].splitlines() for v in line.split()[-3:])
    return {
        "stage": stage,
        "phase": phase,
        "atoms": nat,
        "grid": f"{grid}x{grid}x{grid}",
        "energy_Ry_cell": float(energies[0]),
        "max_force_eV_A": round(max_force * RY_TO_EV / BOHR_TO_ANGSTROM, 6),
        "pressure_kbar": float(stress[1]),
        "max_abs_stress_kbar": max_stress,
        "input": f"{stem}.in",
        "output": f"{stem}.out",
    }, relaxed_geometry


def compare(stage, energies):
    for name, products in REFERENCES.items():
        atoms = Counter()
        for phase, quantity in products.items():
            atoms.update({s: quantity * n for s, n in COUNTS[phase].items()})
        if atoms != COUNTS["Ti4NbN5"]:
            raise ValueError(f"Unbalanced reference mixture {name}")
        reference = sum(q * energies[p] for p, q in products.items())
        diff = (energies["Ti4NbN5"] - reference) * RY_TO_EV * 1000 / sum(atoms.values())
        yield {
            "stage": stage,
            "candidate": "Ti4NbN5",
            "reference": name,
            "reference_runs": " + ".join(
                f"{q} x {phase}.{source_stage(phase, stage)}" for phase, q in products.items()
            ),
            "candidate_minus_reference_meV_atom": round(diff, 4),
        }


def source_stage(phase, stage):
    # The ternary reference retains its initial relaxed geometry at both meshes.
    if phase == "TiNbN2":
        return {"refine": "dense", "check": "fine"}.get(stage, stage)
    return stage


def summarize(folder):
    runs, comparisons, geometries = [], [], {}
    energies = {}
    for stage, (mixed, binary, ternary) in MESHES.items():
        for phase in COUNTS:
            grid = {"Ti4NbN5": mixed, "TiNbN2": ternary}.get(phase, binary)
            if grid is None:
                continue
            run, geometries[phase] = read_run(folder, phase, stage, grid, geometries.get(phase))
            runs.append(run)
            energies[phase, stage] = run["energy_Ry_cell"]
        comparisons.extend(compare(stage, {
            phase: energies[phase, source_stage(phase, stage)] for phase in COUNTS
        }))
    return runs, comparisons


def export_candidate(folder):
    """Write the verified final single-point geometry in POSCAR format."""
    counts = COUNTS["Ti4NbN5"]
    rows = geometry((folder / "Ti4NbN5.check.in").read_text(), sum(counts.values()))
    lines = ["Ti4NbN5 | ordered 10-atom cell relaxed on 5x5x5 grid", "1.0"]
    lines.extend(" ".join(vector) for vector in rows[:3])
    lines.extend([" ".join(counts), " ".join(map(str, counts.values())), "Direct"])
    for symbol in counts:
        lines.extend(" ".join(site[1:]) for site in rows[3:] if site[0] == symbol)
    (folder / "Ti4NbN5.relaxed.vasp").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_RUNS)
    folder = parser.parse_args().folder
    runs, comparisons = summarize(folder)
    export_candidate(folder)
    for name, rows in (("energies.csv", runs), ("comparisons.csv", comparisons)):
        with (folder / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print((folder / "comparisons.csv").read_text(), end="")


if __name__ == "__main__":
    main()
