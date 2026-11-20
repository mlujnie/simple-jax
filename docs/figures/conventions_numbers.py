"""The numbers of docs/conventions.md, for the quickstart setup
(examples/quickstart.yaml: Planck18, z_mid = 2, box 256 Mpc/h, 64^3 cells,
bias 1.5, flux limit 3e-17 erg/s/cm^2, n_gal of the detected galaxies,
intensity of all galaxies, Lyman alpha, I_lambda).

    python docs/figures/conventions_numbers.py      (from the repository's root)
"""
import os

import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18, z_at_value

from simple_jax import tools
from simple_jax.mock import IntensityMock
from simple_jax.model import Power_Spectrum_Model

examples = os.path.join(os.path.dirname(__file__), "..", "..", "examples")
inputs = tools.yaml_file_to_dictionary(os.path.join(examples, "quickstart.yaml"))
inputs["luminosity_function"] = os.path.join(examples, "quickstart_luminosity_function.csv")
mock = IntensityMock(inputs)
h = Planck18.h

# 1. the box in redshift and in distance
dz = mock.delta_redshift
D = lambda z: Planck18.comoving_distance(z).to_value(u.Mpc) * h  # noqa: E731, Mpc/h
print(f"1. z_mid = {mock.z_mid}, box from z = {mock.z_mid - dz:.4f} to {mock.z_mid + dz:.4f}")
print(f"   D(z_mid) - D(z_min) = {D(mock.z_mid) - D(mock.z_mid - dz):.2f} Mpc/h, "
      f"D(z_max) - D(z_mid) = {D(mock.z_mid + dz) - D(mock.z_mid):.2f} Mpc/h")
z_centre = z_at_value(Planck18.comoving_distance, (D(mock.z_mid - dz) + 128.0) / h * u.Mpc)
print(f"   redshift of the box's centre in distance: {float(z_centre):.4f}")

# 2. mean_intensity: the mean over the slices against I(z_mid)
model = Power_Spectrum_Model(inputs)
I_slices = np.asarray(model.mean_intensity_per_slice("all"))
single = Power_Spectrum_Model(dict(inputs, single_redshift=True))
I_mid = float(np.asarray(single.mean_intensity_per_slice("all"))[0])
print(f"2. I(z) of the slices: {I_slices[0]:.4e} (nearest) to {I_slices[-1]:.4e} (farthest) {model.unit}")
print(f"   mean over the slices {I_slices.mean():.4e}, I(z_mid) {I_mid:.4e}, ratio {I_slices.mean() / I_mid:.4f}")

# 3. the noise levels per slice, in (Mpc/h)^3
_, P_shot, c, n_bar, _ = model.slice_inputs()
P_shot, c, n_bar = (np.asarray(a) for a in (P_shot, c, n_bar))
for name, values in (("intensity Poisson noise", P_shot), ("1 / n_bar of the galaxy map", 1 / n_bar),
                     ("cross Poisson noise", c)):
    print(f"3. {name}: {values[0]:.2f} (nearest slice) to {values[-1]:.2f} (farthest), "
          f"mean over the slices {values.mean():.2f} (Mpc/h)^3")
print(f"   1 / (mean over the slices of n_bar): {1 / n_bar.mean():.2f} (Mpc/h)^3")
for tracer in ("intensity", "n_gal", "cross"):
    print(f"   P_shot of the model's output file, {tracer}: "
          f"{float(model.tracer_model(tracer, *model.slice_inputs())[1]):.2f} (Mpc/h)^3")

# 4. the sign of the bias: the same mock, another RSD model
plus = mock.simulate(1)
minus = IntensityMock(dict(inputs, bias=-1.5)).simulate(1)
same = all(np.array_equal(np.asarray(plus[key]), np.asarray(minus[key])) for key in plus)
print(f"4. bias = -1.5 gives exactly the mock of bias = +1.5 (seed 1): {same}")
f = float(np.asarray(mock.generator_inputs()[1][1])[0])  # the growth rate at the table's first k
for b in (1.5, -1.5):  # the Kaiser multipoles over P_lin, where the cell factor of docs/rsd.md is 1
    print(f"   b = {b}, f = {f:.4f}: P0 / P_lin = b^2 + 2 b f / 3 + f^2 / 5 = {b**2 + 2 * b * f / 3 + f**2 / 5:.3f}, "
          f"P2 / P_lin = 4 b f / 3 + 4 f^2 / 7 = {4 * b * f / 3 + 4 * f**2 / 7:.3f}")

# 5. a min_flux mesh: each mock's measured mean intensity against the expected one.
# Setup: validation/configs/realspace_probabilistic.yaml (box 128 Mpc/h, 64^3
# cells, z_mid = 2.2245, intensity and n_gal of the detected galaxies, a
# min_flux mesh with a detection probability), 320 mocks, seeds 1 to 320
from validation.configs import load_config  # noqa: E402

config = load_config("realspace_probabilistic")
mock = IntensityMock(config)
measured = np.concatenate([np.asarray(mock.run_batch(np.arange(i, i + 8))["mean_intensity"])
                           for i in range(1, 321, 8)])  # 8 mocks per call
expected = Power_Spectrum_Model(config).mean_intensity.value
ratio = measured / expected
print(f"5. measured / expected mean intensity of {len(ratio)} mocks: mean {ratio.mean():.5f} "
      f"+- {ratio.std(ddof=1) / np.sqrt(len(ratio)):.5f}, "
      f"standard deviation {ratio.std(ddof=1):.4f}, from {ratio.min():.4f} to {ratio.max():.4f}")
print(f"   mean of (expected / measured)^2, the factor on each mock's intensity P(k): {np.mean(ratio**-2):.4f}")
