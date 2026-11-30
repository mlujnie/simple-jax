"""A partial run of simple-jax with the pure pipeline, simple_jax.mock.
IntensityMock: the lognormal catalog and the intensity mesh for a seed, as
one function compiled by jax.jit. No galaxy mesh, noise or power spectra
are made; the mesh stays a JAX array (on the GPU, if JAX uses one) until it
is saved.

    python examples/partial_run.py [inputs.yaml] [seed ...]

runs it with the inputs in a YAML file (default examples/quickstart.yaml:
Lyman-alpha at z = 2, 256 Mpc/h, 64^3 cells, RSD) for the seeds given
(default 1 2 3) and saves each mesh to intensity_mesh_seed<seed>.h5 in the
current folder, in SIMPLE's file format (simple_jax.files.save_to_file):
the inputs, with seed_lognormal = seed, the mesh in units of the mean
intensity (which is the mesh's unit attribute) and the mean intensity.
simple_jax.files.from_file or SIMPLE's
LognormalIntensityMock.from_file loads it. The first seed compiles; the
others reuse the compiled function. The mesh is the intensity_mesh that
IntensityMock.simulate(seed) makes, bit for bit
(validation/tests/test_batch.py).
examples/simple-jax-tutorial.ipynb explains the steps one by one, and
examples/simple_interface_partial_run.py does a partial run with SIMPLE's
class and files.
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from simple_jax import files, tools
from simple_jax.mock import IntensityMock


def intensity_mesh_function(mock):
    """The jitted function seed -> the smoothed intensity mesh of the mock
    for that seed, in units of the mean intensity, and the mean intensity
    (in mock.unit), made of IntensityMock's pure steps. The mesh is NaN if
    the generator made more galaxies than the catalog has rows, as in
    simulate."""
    @jax.jit
    def intensity_mesh(seed):
        cat, N = mock.draw_catalog(seed)  # the generator's catalog, padded to a fixed number of rows
        L = mock.luminosities(seed, len(cat["real"]))  # step 1: luminosities, for all rows
        results = mock.catalog(cat["Position"], L, cat["Velocity"], seed)  # steps 1-2: z, flux, cells, detected
        # step 3: the copies of the last galaxy in the padded rows get zero weight (cat["real"] False)
        mesh, I_mean = mock.intensity_map(dict(results, real=cat["real"]), mock.indices(results))
        return jnp.where(N <= len(cat["real"]), mesh, jnp.nan), I_mean  # NaN if galaxies were dropped
    return intensity_mesh


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    if len(sys.argv) > 1:
        inputs = sys.argv[1]  # your YAML file; relative file names in it are read from the current folder
    else:  # quickstart.yaml, whose luminosity function file is next to this script
        inputs = tools.yaml_file_to_dictionary(os.path.join(here, "quickstart.yaml"))
        inputs["luminosity_function"] = os.path.join(here, inputs["luminosity_function"])
    seeds = [int(seed) for seed in sys.argv[2:]] or [1, 2, 3]
    mock = IntensityMock(inputs)
    intensity_mesh = intensity_mesh_function(mock)
    for seed in seeds:
        mesh, I_mean = [np.asarray(x) for x in intensity_mesh(seed)]  # the JAX arrays as numpy arrays
        filename = f"intensity_mesh_seed{seed}.h5"
        # the inputs, the mesh and the mean intensity that it is in units of
        files.save_to_file(mock, {"intensity_mesh": mesh, "mean_intensity": I_mean}, filename, seed=seed)
        print(f"seed {seed}: intensity mesh of shape {mesh.shape} in units of the mean intensity "
              f"{I_mean:.4g} {mock.unit} (mean of the mesh: {mesh.mean():.4f}), saved to {filename}")
