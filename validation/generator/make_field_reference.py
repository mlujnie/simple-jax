"""Make references/generator_fields.h5: the Gaussian modes and the lognormal
densities of lognormal_galaxies, for the tests of simple_jax.lognormal_field.

    python -m validation.generator.make_field_reference /path/to/lognormal_galaxies

lognormal_galaxies must be at branch intensity-mapping, commit bb7334c, with
dump_intermediates.patch applied and built as in the README of that patch.
The program runs on two grids, with the config-1 P_G tables of
references/generator_tables_realspace_unsmoothed.h5 (galaxies b = 1.5, and
matter) and use_cpkG = 0, as SIMPLE runs it:

    cubic   box 512^3 (Mpc/h)^3, nmax = 64: config 1's 64^3 grid
    odd     box 130 x 70 x 85 (Mpc/h)^3, nmax = 16: a 16 x 9 x 11 grid with
            cells of 8.125 Mpc/h, so the box becomes 130 x 73.125 x 89.375;
            odd n1 and n2, so no Nyquist plane in y and z

For each grid the file holds the galaxy modes G~_g and densities delta_g and
delta_m; the matter modes G~_m only for the odd grid, to keep the file small
(the tests get the cubic G~_m from G~_g and the P_G ratio, and check them
through delta_m). The catalog and velocities are not stored. The f(k) file
is a dummy (f = 1), since the velocities are not used.
"""
import os
import subprocess
import sys
import tempfile
from datetime import date

import h5py
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(HERE, "references", "generator_tables_realspace_unsmoothed.h5")
OUT = os.path.join(HERE, "references", "generator_fields.h5")
GRIDS = {  # name: (box lengths in Mpc/h, nmax, seed for the Gaussian modes)
    "cubic": ((512.0, 512.0, 512.0), 64, 12345),
    "odd": ((130.0, 70.0, 85.0), 16, 678),
}


def run(exe, tables, lengths, nmax, seed, folder, N_gal=1000):
    """Run gen_Poisson_mock_LogNormal with N_gal galaxies, position seed 2 and
    count seed 3; return the header's (n0, n1, n2) and the dumped and written
    arrays. The catalog stays in folder/catalog.bin."""
    for name, k, P in [("pkG.dat", "k_G", "P_G"), ("mpkG.dat", "k_mG", "P_mG")]:
        np.savetxt(os.path.join(folder, name), np.column_stack([tables[k], tables[P]]), fmt="%.17e")
    np.savetxt(os.path.join(folder, "f.dat"), [[1e-5, 1.0], [1.0, 1.0], [1e3, 1.0]])  # dummy f(k) = 1
    f = lambda name: os.path.join(folder, name)
    args = [f("pkG.dat"), f("mpkG.dat"), "0", f("mpkG.dat"), *map(repr, lengths), str(nmax),
            str(N_gal), "100.0", f("f.dat"), "1.5", str(seed), "2", "3", f("catalog.bin"),
            f("density.bin"), "1", "1", f("velocity.bin"), "1"]  # the order of SIMPLE's gen_Poisson
    subprocess.run([exe] + args, check=True, env=dict(os.environ, LNG_DUMP_DIR=folder),
                   stdout=subprocess.DEVNULL)
    with open(f("density.bin"), "rb") as d:  # 3 float64 lengths, 3 int32 n, then delta_m
        d.read(24)
        n = tuple(np.fromfile(d, np.int32, 3))
        delta_m = np.fromfile(d, np.float64).reshape(n)
    modes = lambda name: np.fromfile(f(name), np.float64).view(np.complex128).reshape(n[0], n[1], n[2] // 2 + 1)
    return n, dict(modes_g=modes("modes_g.bin"), modes_m=modes("modes_m.bin"),
                   delta_g=np.fromfile(f("delta_g.bin"), np.float64).reshape(n), delta_m=delta_m)


def main(lng):
    exe = os.path.join(lng, "generate_Poisson", "gen_Poisson_mock_LogNormal")
    commit = subprocess.run(["git", "-C", lng, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with h5py.File(TABLES, "r") as t:
        tables = {key: t[key][()] for key in t}
    with h5py.File(OUT, "w") as out:
        out.attrs["description"] = (
            "Gaussian modes G~ (rfft half grid, before FFTW's c2r) and lognormal densities delta "
            "of lognormal_galaxies' gen_Poisson_mock_LogNormal, use_cpkG = 0, P_G tables from "
            "generator_tables_realspace_unsmoothed.h5. Made by validation/generator/make_field_reference.py.")
        out.attrs["lognormal_galaxies_commit"] = commit + " + validation/generator/dump_intermediates.patch"
        out.attrs["created"] = str(date.today())
        for name, (lengths, nmax, seed) in GRIDS.items():
            with tempfile.TemporaryDirectory() as folder:
                n, fields = run(exe, tables, lengths, nmax, seed, folder)
            g = out.create_group(name)
            g.attrs.update(lengths=lengths, nmax=nmax, seed=seed, shape=n)
            for key, value in fields.items():
                if key != "modes_m" or name == "odd":
                    g[key] = value


if __name__ == "__main__":
    main(sys.argv[1])
