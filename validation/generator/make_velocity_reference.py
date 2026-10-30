"""Make references/generator_velocities.h5: the velocity grids of
lognormal_galaxies, for the tests of the velocities in simple_jax.lognormal_field.

    python -m validation.generator.make_velocity_reference /path/to/lognormal_galaxies

lognormal_galaxies must be at branch intensity-mapping, commit bb7334c, built
as for make_field_reference.py (the dump patch does not matter here), with
eisensteinhubaonu/compute_pk built too. The script

1. runs compute_pk with config 1's cosmology (inputs/example_cosmology.ecsv,
   Planck18; z = 2.2245, n_s = 0.9645, ln(10^10 A_s) = 3.094), with the
   arguments SIMPLE passes, for the f(k) table (the _fnu.txt file: f(k) of
   Eisenstein & Hu with massive neutrinos, Agrawal et al. 2017);
2. runs gen_Poisson_mock_LogNormal on the two grids of make_field_reference.py
   (same P_G tables and seeds) with that f(k), SIMPLE's aH = 100 E(z)/(1 + z)
   km/s/(Mpc/h) and output_velocity = 1, and checks that its delta_m is
   bitwise the delta_m stored in references/generator_fields.h5, so that the
   tests can take delta_m from there;
3. stores the f(k) table, aH and, per grid, the velocity grid v(x) as
   n0 x n1 x n2 x 3 float64 in km/s.
"""
import os
import subprocess
import sys
import tempfile
from datetime import date

import h5py
import numpy as np
from astropy.cosmology import Cosmology

from validation.generator.make_field_reference import GRIDS, TABLES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = os.path.join(HERE, "references", "generator_fields.h5")
OUT = os.path.join(HERE, "references", "generator_velocities.h5")
Z, N_S, LN_AS = 2.224537598696936, 0.9645, 3.094  # config 1 (configs/realspace_unsmoothed.yaml)


def f_table(lng, folder):
    """Run compute_pk as SIMPLE does (om0, ode0, ob0, h0, w, ns, run, As, mnu, z); return its (k, f) table."""
    c = Cosmology.read(os.path.join(HERE, "inputs", "example_cosmology.ecsv"))
    numbers = [c.Om0, c.Ode0, c.Ob0, c.h, -1.0, N_S, 0.0, np.exp(LN_AS) * 1e-10, np.sum(c.m_nu.value), Z]
    subprocess.run([os.path.join(lng, "eisensteinhubaonu", "compute_pk"), os.path.join(folder, "eh")]
                   + [repr(float(x)) for x in numbers], check=True, stdout=subprocess.DEVNULL)
    aH = 100 * np.sqrt(c.Om0 * (1 + Z)**3 + c.Ode0) / (1 + Z)  # simple.py, params["aH"]
    return np.loadtxt(os.path.join(folder, "eh_fnu.txt")), float(aH)


def velocities(exe, tables, f, aH, lengths, nmax, seed, folder):
    """Run gen_Poisson_mock_LogNormal with output_velocity = 1; return delta_m and v."""
    path = lambda name: os.path.join(folder, name)
    for name, k, P in [("pkG.dat", "k_G", "P_G"), ("mpkG.dat", "k_mG", "P_mG")]:
        np.savetxt(path(name), np.column_stack([tables[k], tables[P]]), fmt="%.17e")
    np.savetxt(path("f.dat"), f, fmt="%.17e")
    args = [path("pkG.dat"), path("mpkG.dat"), "0", path("mpkG.dat"), *map(repr, lengths), str(nmax),
            "1000", repr(aH), path("f.dat"), "1.5", str(seed), "2", "3", path("catalog.bin"),
            path("density.bin"), "1", "1", path("velocity.bin"), "1"]  # the order of SIMPLE's gen_Poisson
    subprocess.run([exe] + args, check=True, stdout=subprocess.DEVNULL)
    out = []
    for name, columns in [("density.bin", ()), ("velocity.bin", (3,))]:
        with open(path(name), "rb") as d:  # 3 float64 lengths, 3 int32 n, then the grid
            d.read(24)
            n = tuple(np.fromfile(d, np.int32, 3))
            out.append(np.fromfile(d, np.float64).reshape(n + columns))
    return out


def main(lng):
    exe = os.path.join(lng, "generate_Poisson", "gen_Poisson_mock_LogNormal")
    commit = subprocess.run(["git", "-C", lng, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with h5py.File(TABLES, "r") as t:
        tables = {key: t[key][()] for key in t}
    with tempfile.TemporaryDirectory() as folder:
        f, aH = f_table(lng, folder)
    with h5py.File(FIELDS, "r") as fields, h5py.File(OUT, "w") as out:
        out.attrs["description"] = (
            "Velocity grids v(x) (n0 x n1 x n2 x 3, km/s) of lognormal_galaxies' gen_Poisson_mock_LogNormal "
            "with output_velocity = 1, from the delta_m of generator_fields.h5 (same tables, grids and seeds), "
            "f(k) from compute_pk for config 1 and SIMPLE's aH. Made by validation/generator/make_velocity_reference.py.")
        out.attrs["lognormal_galaxies_commit"] = commit + " (the dump patch, if applied, does not change v)"
        out.attrs["created"] = str(date.today())
        out.attrs["aH"] = aH
        out["k_f"], out["f"] = f[:, 0], f[:, 1]
        for name, (lengths, nmax, seed) in GRIDS.items():
            with tempfile.TemporaryDirectory() as folder:
                delta_m, v = velocities(exe, tables, f, aH, lengths, nmax, seed, folder)
            assert np.array_equal(delta_m, fields[name]["delta_m"][()]), "delta_m differs from generator_fields.h5"
            out[name + "/v"] = v


if __name__ == "__main__":
    main(sys.argv[1])
