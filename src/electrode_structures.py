"""Build unrelaxed substitution structures for electrode screening."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Template:
    host: str
    dopant: str
    prototype: str
    lattice_parameter_A: float

    @property
    def anion(self):
        return "N" if self.prototype == "rocksalt" else ""

    @property
    def parent(self):
        return self.host + self.anion

    @property
    def elements(self):
        return tuple(sorted(filter(None, (self.host, self.dopant, self.anion))))


# Starting lattice parameters for geometry generation; no relaxation was applied.
TEMPLATES = (
    Template("Ti", "Nb", "rocksalt", 4.24),
    Template("V", "Nb", "rocksalt", 4.14),
    Template("Hf", "Nb", "rocksalt", 4.52),
    Template("Zr", "Nb", "rocksalt", 4.57),
    Template("Ta", "Nb", "rocksalt", 4.34),
    Template("Nb", "Ti", "bcc", 3.30),
    Template("Nb", "Ta", "bcc", 3.30),
    Template("Nb", "V", "bcc", 3.30),
    Template("Nb", "Zr", "bcc", 3.30),
    Template("Mo", "W", "bcc", 3.15),
)

REPEATS = np.array([2, 2, 5])
METAL_SITES = int(REPEATS.prod())


def write_poscar(path, template, dopant_count):
    """Write one starting geometry with spatially distributed substitutions."""
    if not 0 < dopant_count < METAL_SITES:
        raise ValueError("Expected both host and dopant to occupy metal sites.")
    if template.prototype == "rocksalt":
        primitive = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    else:
        primitive = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    lattice = REPEATS[:, None] * primitive * template.lattice_parameter_A / 2

    metal = np.array(list(product(*(range(n) for n in REPEATS)))) / REPEATS
    shifts = np.array(list(product((-1, 0, 1), repeat=3)))
    periodic_delta = metal[:, None, None, :] - metal[None, :, None, :] + shifts
    distances = np.linalg.norm(periodic_delta @ lattice, axis=-1).min(axis=-1)
    dopants = [0]
    for _ in range(1, dopant_count):
        nearest = distances[:, dopants].min(axis=1)
        dopants.append(int(np.argmax(nearest)))

    sites = {template.host: np.delete(metal, dopants, axis=0), template.dopant: metal[dopants]}
    if template.anion:
        sites[template.anion] = (metal + 0.5 / REPEATS) % 1
    lines = [f"{path.stem} | unrelaxed {template.prototype} substitution", "1.0"]
    lines += [" ".join(f"{value:.10f}" for value in vector) for vector in lattice]
    lines += [" ".join(sites), " ".join(str(len(group)) for group in sites.values()), "Direct"]
    for group in sites.values():
        lines += [" ".join(f"{value:.10f}" for value in site) for site in group]
    path.write_text("\n".join(lines) + "\n")
