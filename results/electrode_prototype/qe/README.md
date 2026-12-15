# Does ordered Ti₄NbN₅ favor separating into other nitrides?

**The strongest evidence favors separation into rocksalt TiN and hexagonal
NbN.** That mixture was lower in energy at every sampling level tested.
Keep the 20% Nb composition as a research candidate. This particular
arrangement has evidence against equilibrium bulk stability. Whether it
can form as a thin film remains open.

| Mixture compared with the refined candidate | Refinement grid (meV/atom) | Finer grid (meV/atom) | Interpretation |
|---|---:|---:|---|
| 4 TiN + hexagonal NbN | +35.27 | +28.43 | The mixture is lower on both grids. |
| 4 TiN + rocksalt NbN | +0.96 | −6.72 | The ordering of the energies changes with the grid. |
| 3 TiN + trigonal TiNbN₂ | +6.68 | −1.20 | The ordering of the energies changes with the grid. |

The [comparison table](comparisons.csv) gives the energy of one Ti₄NbN₅
cell minus the energy of a mixture containing those same ten atoms. A
positive value means the mixture has lower calculated energy. A negative
value favors this ordering over that particular mixture.

**How confident is this result?** On the 5³ refinement grid, the maximum
force on a candidate atom fell to 0.0117 eV/Å and the largest stress
component to 0.16 kbar. At the same geometry on the 6³ grid, these rose
to 0.0327 eV/Å and 28.29 kbar (2.83 GPa). The energy differences shifted
by 6.8–7.9 meV/atom. The shift measures sensitivity to the grid. We have
no statistical uncertainty interval for these screening results.

Before using these energies for a phase diagram, check denser meshes,
smearing and cutoff convergence, then relax at the converged settings.
Other metal-site arrangements, competing phases, vibrational and
configurational contributions, and thin-film strain could affect stability.
These calculations do not measure superconducting critical temperature,
microwave loss, qubit coherence or novelty in the literature.

## What was tested

One of every five metal sites is Nb in Ti₀.₈Nb₀.₂N. The smallest cell with
these proportions has four Ti, one Nb and five N atoms. We allowed both
the lattice and atom positions to change. The starting arrangement comes
from [compact_rocksalt](../../../prepare_prototype_dft.py). The
[relaxed 10-atom cell](Ti4NbN5.relaxed.vasp) is available in POSCAR format. The original
[40-atom proposal](../structures/Ti0.8Nb0.2N.vasp) has another pattern of
Nb sites. The calculation does not resolve how that pattern, a disordered
film, or the 10% and 15% proposals would behave.

| Mixture | Why include it? |
|---|---|
| 4 TiN + rocksalt NbN | Both binary phases use the parent rocksalt structure. |
| 4 TiN + hexagonal NbN | NbN also has a lower-energy structure in this calculation. |
| 3 TiN + trigonal TiNbN₂ | This uses the lowest reported energy above hull among the three entries in the [supplied Materials Project search](../../../data/materials_project_ti_nb_n_screenshot.json). |

TiNbN₂ has 50% Nb on its metal sites. Pairing it with TiN balances the
composition. We recalculated the energy of the trigonal phase and used
none of the screenshot's energy-above-hull values in the arithmetic.
The mixtures omit many other possible phases. An exact energy above the
Ti–Nb–N convex hull would require a more complete set of compatible energies.

## Calculation details

[Quantum ESPRESSO](https://www.quantum-espresso.org/) 6.7 used non-spin-polarized
PBE with GBRV ultrasoft pseudopotentials, 40 Ry wavefunction and 320 Ry
charge-density cutoffs, Marzari–Vanderbilt cold smearing of 0.015 Ry and
an electronic convergence threshold of 10⁻⁸ Ry. Variable-cell BFGS runs
targeted zero pressure with thresholds of 10⁻⁵ Ry for energy, 5 × 10⁻⁴ Ry/bohr
for force components and 1 kbar for pressure. The automatic meshes are
unshifted. Each column below refers to a different cell size.

| Stage | Ti₄NbN₅ | TiN and both NbN phases | TiNbN₂ | Geometry |
|---|---:|---:|---:|---|
| `relax` | 3³ | 6³ | 5³ | Relax each cell independently |
| `dense` | 5³ | 10³ | 8³ | Hold the first relaxed coordinates fixed |
| `fine` | 6³ | 12³ | 10³ | Hold the first relaxed coordinates fixed |
| `refine` | 5³ | 10³ | Reuse `dense` | Relax the candidate and binary phases again |
| `check` | 6³ | 12³ | Reuse `fine` | Hold the refined coordinates fixed |

TiNbN₂ retains its first relaxed geometry in every comparison. Its
8³ maximum force was 0.0123 eV/Å with a residual pressure of 2.54 kbar.
These increased to 0.0371 eV/Å and 2.96 kbar at 10³.
The `reference_runs` column lists the exact inputs to each comparison.

The [per-cell results](energies.csv) link to all inputs and logs. The
analysis takes the final self-consistent `! total energy` in Ry including
the smearing contribution. For a relaxation it uses the recalculation
after the final coordinates, when the plane-wave basis has been rebuilt.
For example, the first mixture's difference in meV per atom is

```text
(E(Ti4NbN5) − 4 × E(TiN) − E(rocksalt NbN)) × 13605.693122994 / 10
```

The largest force is the largest length of an individual atom's force
vector. Pressure averages diagonal stresses, so the table also records
the largest absolute stress component. With denser sampling the initial
Ti₄NbN₅ geometry had only 1.37 kbar of pressure but a 63.83 kbar stress
component and a 0.271 eV/Å maximum force. This prompted the second relaxation.

The earlier [fixed-cell CP2K result](../dft_compact/comparison.json)
used constrained binary references. The solver, basis, pseudopotentials,
sampling and geometries changed together. The change in energy difference
cannot be attributed to relaxation alone.

## Reproduction

Run `python compare_prototype_qe.py` from the project root to rebuild
both CSVs and the relaxed POSCAR with the Python standard library. The script checks job completion,
relaxation convergence, pseudopotential checksums, meshes, composition
balance and the transfer of relaxed coordinates to each subsequent input.

For fresh calculations, copy the `.in` files into an empty working
directory. Place these [GBRV PBE files](https://github.com/by-student-2017/PWscf_PBE_GBRV_Potentials)
in a sibling directory named `pseudo`. See [Garrity et al.](https://doi.org/10.1016/j.commatsci.2013.08.018)
for the pseudopotential method.

| File | SHA-256 |
|---|---|
| `ti_pbe_v1.4.uspp.F.UPF` | `747afa52fa17dc061e9eff72bcea534e81ffa5a4a5d33af3eb8fc9f1b3aee580` |
| `nb_pbe_v1.uspp.F.UPF` | `ca4fa06155a6ddb38faccd98b82990d0aad5053765b5361b42520073d014173f` |
| `n_pbe_v1.2.uspp.F.UPF` | `bde5d9cfd69e3781e3eda659500d1a25f6194179d404abd13dd93da27e909d32` |

Run `pw.x -in Ti4NbN5.relax.in > Ti4NbN5.relax.out` and repeat for each
phase and stage in the table. Each input includes its geometry. For
`refine`, first copy the corresponding `dense` working directory, for
example `cp -r Ti4NbN5_dense_work Ti4NbN5_refine_work`, so QE can reuse
the charge density and wavefunctions. To repeat a relaxation on another
machine, transfer the newly computed final lattice and coordinates to the
dependent input files if numerical differences arise. Run the analysis
with `--folder` pointing to that directory.

The starting hexagonal NbN and trigonal TiNbN₂ geometries were adapted
from Materials Project structures archived in
[mp-2634.cif](https://github.com/fxcoudert/topology_databases/blob/41163fcf52ff9bdb3f993c83ef7eaee6f1676b50/cif/mp-2634.cif)
and [mp-1216799.cif](https://github.com/fxcoudert/topology_databases/blob/41163fcf52ff9bdb3f993c83ef7eaee6f1676b50/cif/mp-1216799.cif).
The slightly unequal equivalent lattice parameters were averaged and the
hexagonal atomic positions rounded to their ideal symmetry sites.
The [Materials Project](https://doi.org/10.1063/1.4812323) provides
the structural data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
