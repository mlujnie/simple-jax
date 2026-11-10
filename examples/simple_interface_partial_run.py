"""A partial run of simple-jax: only the lognormal catalog with velocities
and luminosities, and the intensity mesh. No galaxy mesh, no noise and no
power spectra are made, so nothing else takes memory or time.

    python examples/simple_interface_partial_run.py [config] [out_dir]

runs it on a validation config (default rsd_full: 64^3 cells, 512 Mpc/h,
z = 2.22, RSD) and writes to out_dir (default ./data):

    out_dir/lognormal/<prefix>_velocity_lognormal_rlz0.h5  the velocity grid (km/s)
    out_dir/lognormal/<prefix>_catalog.h5                   Position, Velocity, luminosity
    out_dir/lognormal/<rsd|realspace>/<prefix>_lim_instance.h5  the inputs and the intensity mesh
    out_dir/inputs/<prefix>_pkG.h5, _mpkG.h5, _Rh_xi.h5      the generator's tables

LognormalIntensityMock.from_file(<lim_instance file>, <catalog file>) loads
them again. The validation config is used as the example input; with your
own YAML file, give LognormalIntensityMock its name instead. The validation
configs are not installed with the library, so this runs from a clone of the
repository installed with `pip install -e .` (no extras needed).
examples/partial_run.py does a partial run with the pure pipeline,
IntensityMock, under jax.jit; examples/simple-jax-tutorial.ipynb explains it.
"""
import os
import sys

from simple_jax.simple_interface import LognormalIntensityMock
from validation.configs import load_config  # the config with absolute file names


def partial_run(config, out_dir):
    """The catalog (with luminosities) and the intensity mesh of `config`,
    saved under out_dir. Returns the mock."""
    lim = LognormalIntensityMock(dict(config, out_dir=out_dir))
    lim.run_lognormal_simulation(output_velocity=True)  # also keep the velocity grid
    lim.assign_redshift_along_axis(single=lim.single_redshift)  # as run()
    lim.assign_luminosity()
    lim.assign_flux()  # needed for the selection
    position = "RSD_Position" if lim.RSD else "Position"  # where the galaxies are painted
    lim.get_galaxy_indices(position, "RSD_indices" if lim.RSD else "realspace_indices")
    lim.apply_selection_function()  # which galaxies are in the intensity map
    lim.paint_intensity_mesh(position)

    # the files: the catalog columns, and the inputs with the intensity mesh
    lim.save_galaxy_catalog(keys=["Position", "Velocity", "luminosity"], galaxy_selection="all",
                            filename=lim.output_filename("lognormal", "_catalog.h5"))
    lim.save_to_file(lim.output_filename(os.path.join("lognormal", lim.space), "_lim_instance.h5"))
    return lim


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "rsd_full"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "./data"
    lim = partial_run(load_config(name), out_dir)
    print(f"{len(lim.cat['Position'])} galaxies, intensity mesh of shape "
          f"{lim.intensity_mesh.shape} in {lim.intensity_mesh.unit}, files in {out_dir}")
