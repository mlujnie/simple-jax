"""Make references/generator_catalog.h5: galaxy catalogs of lognormal_galaxies,
for the tests of simple_jax.lognormal_catalog.

    python -m validation.generator.make_catalog_reference /path/to/lognormal_galaxies

The same build, P_G tables, grids and mode seeds as make_field_reference.py,
so the galaxy densities delta_g are those of references/generator_fields.h5
(checked here to 1e-12), with position seed 2 and count seed 3. Stored per grid:

    cubic   N_gal = 2^19 (nbar = 2 per cell): the number of galaxies in each
            cell, from floor(x / D) of the catalog's positions
    odd     N_gal = 4000 (nbar = 2.5 per cell): the whole binary catalog file,
            byte by byte, and the velocity grid that the program wrote; as in
            make_field_reference.run, f(k) = 1 and aH = 100 km/s/(Mpc/h) are
            dummies, so these are not physical velocities

A float32 position can round up onto the lower edge of the next cell (see
simple_jax/lognormal_catalog.py), so floor(x / D) can put a galaxy one cell too
far; attribute on_edge counts the coordinates that lie exactly on a cell edge
(those can be either cell). Positions equal to the box length go into the last
cell.
"""
import os
import subprocess
import sys
import tempfile
from datetime import date

import h5py
import numpy as np

from validation.generator.make_field_reference import GRIDS, TABLES, run

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = os.path.join(HERE, "references", "generator_fields.h5")
OUT = os.path.join(HERE, "references", "generator_catalog.h5")
N_GAL = {"cubic": 2**19, "odd": 4000}


def read_catalog(data):
    """The C++ binary catalog (bytes): box (3 float64), N (uint64), N x 6 float32."""
    box = np.frombuffer(data, np.float64, 3)
    N = int(np.frombuffer(data, np.uint64, 1, offset=24)[0])
    return box, np.frombuffer(data, np.float32, 6 * N, offset=32).reshape(N, 6)


def main(lng):
    exe = os.path.join(lng, "generate_Poisson", "gen_Poisson_mock_LogNormal")
    commit = subprocess.run(["git", "-C", lng, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with h5py.File(TABLES, "r") as t:
        tables = {key: t[key][()] for key in t}
    with h5py.File(OUT, "w") as out, h5py.File(FIELDS, "r") as fields:
        out.attrs["description"] = (
            "Galaxy catalogs of lognormal_galaxies' gen_Poisson_mock_LogNormal on the grids and "
            "delta_g of generator_fields.h5 (position seed 2, count seed 3). Made by "
            "validation/generator/make_catalog_reference.py.")
        out.attrs["lognormal_galaxies_commit"] = commit + " + validation/generator/dump_intermediates.patch"
        out.attrs["created"] = str(date.today())
        for name, (lengths, nmax, seed) in GRIDS.items():
            with tempfile.TemporaryDirectory() as folder:
                n, arrays = run(exe, tables, lengths, nmax, seed, folder, N_gal=N_GAL[name])
                data = open(os.path.join(folder, "catalog.bin"), "rb").read()
                with open(os.path.join(folder, "velocity.bin"), "rb") as f:
                    f.read(36)  # the input lengths (3 float64) and n (3 int32)
                    velocity = np.fromfile(f, np.float64).reshape(n + (3,))
            assert np.max(np.abs(arrays["delta_g"] - fields[name]["delta_g"][()])) < 1e-12
            box, rows = read_catalog(data)
            g = out.create_group(name)
            g.attrs.update(lengths=lengths, nmax=nmax, seed=seed, Pseed=2, useed=3,
                           N_gal=N_GAL[name], shape=n)
            if name == "cubic":
                D = box[0] / n[0]
                x = rows[:, :3].astype(np.float64)
                i = np.minimum(np.floor(x / D).astype(int), np.array(n) - 1)  # x = box length: last cell
                N_cell = np.bincount(np.ravel_multi_index(i.T, n), minlength=np.prod(n)).reshape(n)
                assert N_cell.max() < 256
                g.create_dataset("N_cell", data=N_cell.astype(np.uint8), compression="gzip")
                g.attrs["on_edge"] = np.sum((x > 0) & (x == np.round(x / D) * D))
            else:
                g["catalog_bin"] = np.frombuffer(data, np.uint8)
                g["velocity"] = velocity


if __name__ == "__main__":
    main(sys.argv[1])
