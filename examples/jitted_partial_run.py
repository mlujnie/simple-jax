"""A partial run of simple-jax with the pure pipeline, simple_jax.mock.
IntensityMock: the lognormal catalog and the intensity mesh for a seed, as
one function compiled by jax.jit. No galaxy mesh, noise or power spectra
are made and no files are written; the mesh stays a JAX array (on the GPU,
if JAX uses one).

    python examples/jitted_partial_run.py [config] [seed ...]

runs it on a validation config (default rsd_full: 64^3 cells, 512 Mpc/h,
z = 2.22, RSD) for the seeds given (default 1 2 3). The first seed
compiles; the others reuse the compiled function. The mesh is the
intensity_mesh that IntensityMock.simulate(seed) makes, bit for bit
(validation/tests/test_batch.py). With your own YAML file, give
IntensityMock its name instead of the validation config. The validation
configs are not installed with the library, so this runs from a clone of
the repository installed with `pip install -e .` (no extras needed).
"""
import sys

import jax

from simple_jax.mock import IntensityMock
from validation.configs import load_config  # the config with absolute file names


def intensity_mesh_function(mock):
    """The jitted function seed -> the smoothed intensity mesh (in mock.unit)
    of the mock for that seed, made of IntensityMock's pure steps."""
    @jax.jit
    def intensity_mesh(seed):
        cat, N = mock.draw_catalog(seed)  # the generator's catalog, padded to a fixed number of rows
        L = mock.luminosities(seed, len(cat["real"]))  # step 1: luminosities, for all rows
        results = mock.catalog(cat["Position"], L, cat["Velocity"], seed)  # steps 1-2: z, flux, cells, detected
        # step 3: the copies of the last galaxy in the padded rows get zero weight (cat["real"] False)
        return mock.intensity_map(dict(results, real=cat["real"]), mock.indices(results))
    return intensity_mesh


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "rsd_full"
    seeds = [int(seed) for seed in sys.argv[2:]] or [1, 2, 3]
    mock = IntensityMock(load_config(name))
    intensity_mesh = intensity_mesh_function(mock)
    for seed in seeds:
        mesh = intensity_mesh(seed)
        print(f"seed {seed}: intensity mesh of shape {mesh.shape}, mean {float(mesh.mean()):.4g} {mock.unit}")
