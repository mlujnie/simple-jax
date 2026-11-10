"""A full run of simple-jax compiled with jax.jit that also keeps the
catalog: for each seed, one compiled call makes the lognormal catalog
(IntensityMock.draw_catalog) and runs steps 1-6 on it
(IntensityMock.padded_run), and the catalog is saved together with the
meshes and P(k) made from it.

    python examples/compiled_catalog.py

runs it with the inputs of examples/quickstart.yaml (Lyman-alpha at z = 2,
256 Mpc/h, 64^3 cells, RSD) for seeds 1, 2 and 3 and writes, for each seed,
in SIMPLE's file formats (simple_jax.files) in the current folder:

* compiled_catalog_seed<seed>.h5: all galaxies, detected or not, with every
  column SIMPLE's save_to_file saves (Position, RSD_Position, Velocity,
  cosmo_redshift, RSD_redshift, luminosity, detected, flux,
  realspace_indices, RSD_indices; units in docs/outputs.md);
* compiled_catalog_seed<seed>_mock.h5: the inputs, with seed_lognormal =
  seed, and the meshes and mean intensity;
* compiled_catalog_seed<seed>_pk.h5: k, P0 and P2 of each tracer.

simple_jax.files.from_file("compiled_catalog_seed1_mock.h5",
catalog_filename="compiled_catalog_seed1.h5") loads the mock and its
catalog, and so does SIMPLE's LognormalIntensityMock.from_file.
jax.jit(mock.simulate) runs the same steps but returns no catalog. Being
compiled, a seed's mock here is a valid mock of that seed's statistics, but
not always bit for bit the mock of simulate or run_batch for that seed (see
IntensityMock.simulate).
"""
import os
from functools import partial

import jax
import numpy as np

from simple_jax import catalog, files, lognormal_catalog, tools
from simple_jax.mock import IntensityMock

# the inputs of quickstart.yaml, whose luminosity function file is next to this script
here = os.path.dirname(os.path.abspath(__file__))
inputs = tools.yaml_file_to_dictionary(os.path.join(here, "quickstart.yaml"))
inputs["luminosity_function"] = os.path.join(here, inputs["luminosity_function"])
mock = IntensityMock(inputs)


@partial(jax.jit, static_argnums=1)  # compiled once for each number of catalog rows
def catalog_and_maps(seed, rows):
    """The catalog of `rows` rows for the seed and steps 1-6 on it: the
    catalog columns of all rows, the maps, the P(k) and the number of
    galaxies N (the rows after the N galaxies are copies of the last one)."""
    cat, N = mock.draw_catalog(seed, rows)
    columns, maps, P = mock.padded_run(cat, seed)
    return columns, maps, P, N


rows = lognormal_catalog.catalog_rows(mock.N_gal)  # the rows draw_catalog uses by default
saved = {}  # the saved catalog and results of each seed
for seed in [1, 2, 3]:
    columns, maps, P, N = catalog_and_maps(seed, rows)
    if N > rows:  # more galaxies than rows: run again with rows for all, as run_batch does
        rows = catalog.padded_size(int(N))
        columns, maps, P, N = catalog_and_maps(seed, rows)
    columns = {key: np.asarray(value)[:int(N)] for key, value in columns.items()}  # the N galaxies
    results = {key: np.asarray(value) for key, value in (maps | P).items()} | {"N_galaxies": int(N)}
    name = f"compiled_catalog_seed{seed}"
    files.save_galaxy_catalog(mock, columns, name + ".h5")  # all galaxies, every column
    files.save_to_file(mock, results, name + "_mock.h5", seed=seed)  # the inputs and the meshes
    files.save_power_spectra(mock, results, name + "_pk.h5")
    saved[seed] = (columns, results)
    print(f"seed {seed}: {int(N)} galaxies, {int(columns['detected'].sum())} detected, "
          f"saved to {name}.h5, {name}_mock.h5 and {name}_pk.h5")
