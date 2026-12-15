"""Checks for the archived Ti–Nb–N energy comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from compare_prototype_qe import DEFAULT_RUNS, RY_TO_EV, compare, read_run, summarize


class PrototypeComparisonTests(TestCase):
    def test_normalization_and_sign(self):
        # The separated systems have energies of 6, 7 and 8 Ry per ten atoms.
        energies = {"Ti4NbN5": 7, "TiN": 1, "NbN": 2, "hexNbN": 3, "TiNbN2": 5}
        result = list(compare("test", energies))
        self.assertEqual(len(result), 3)
        for row, delta_ry in zip(result, (1, 0, -1), strict=True):
            self.assertAlmostEqual(row["candidate_minus_reference_meV_atom"],
                                   delta_ry * RY_TO_EV * 1000 / 10, places=4)

    def test_final_scf_and_geometry(self):
        first, geometry = read_run(DEFAULT_RUNS, "Ti4NbN5", "relax", 3)
        self.assertAlmostEqual(first["energy_Ry_cell"], -696.79285158)
        dense, _ = read_run(DEFAULT_RUNS, "Ti4NbN5", "dense", 5, geometry)
        self.assertAlmostEqual(dense["max_force_eV_A"], 0.271126, places=5)
        self.assertAlmostEqual(dense["max_abs_stress_kbar"], 63.83)
        geometry[0][0] = "0"
        with self.assertRaisesRegex(ValueError, "changed the relaxed geometry"):
            read_run(DEFAULT_RUNS, "Ti4NbN5", "dense", 5, geometry)

    def test_unfinished_log_is_rejected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for filename in ("TiN.relax.in", "TiN.relax.out"):
                text = (DEFAULT_RUNS / filename).read_text()
                (folder / filename).write_text(text.split("JOB DONE.")[0])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_run(folder, "TiN", "relax", 6)

    def test_full_archive(self):
        runs, differences = summarize(DEFAULT_RUNS)
        self.assertEqual(len(runs), 23)
        self.assertEqual(len(differences), 15)
        self.assertEqual(differences[-1]["reference_runs"], "3 x TiN.check + 1 x TiNbN2.fine")
        self.assertEqual([row["candidate_minus_reference_meV_atom"] for row in differences
                          if row["stage"] == "dense"][:2], [9.7225, 44.028])


if __name__ == "__main__":
    main()
