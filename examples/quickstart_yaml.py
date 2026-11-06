"""Quickstart: four lognormal Lyman-alpha intensity mapping mocks in one
call, with the inputs in a YAML file.

    pip install matplotlib   # for the plot, not installed with simple-jax
    python examples/quickstart_yaml.py

It does what examples/quickstart.py does, but reads the inputs from
examples/quickstart.yaml, which explains every input, and the luminosity
function from the table examples/quickstart_luminosity_function.csv (the
same Schechter function as in quickstart.py, tabulated). It makes four mocks
(seeds 1 to 4) of the Lyman-alpha line intensity and of the detected
galaxies at z = 2 in a 256 Mpc/h box with 64^3 cells, prints the keys and
shapes of the results, and plots the mean monopole P0 of the intensity,
galaxy and cross power spectra over the four mocks. docs/outputs.md
explains the results.
"""
import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np

import simple_jax
from simple_jax import tools
from simple_jax.mock import IntensityMock

# the inputs: SIMPLE's input dictionary, read from quickstart.yaml next to
# this script. The luminosity function file name in it is relative, so it is
# made relative to this script's folder (examples/).
here = os.path.dirname(os.path.abspath(__file__))
inputs = tools.yaml_file_to_dictionary(os.path.join(here, "quickstart.yaml"))
inputs["luminosity_function"] = os.path.join(here, inputs["luminosity_function"])

# make the mock and run four seeds in one call (the first call compiles, which takes most of the time)
mock = IntensityMock(inputs)
seeds = [1, 2, 3, 4]
results = mock.run_batch(seeds)

# the results: a dictionary of JAX arrays with a first axis of len(seeds)
# (docs/outputs.md lists each key with its unit)
for key, value in results.items():
    print(f"{key:16s} shape {value.shape}")

# plot the mean and scatter of P0 over the four mocks
k = np.asarray(results["k"][0])  # the same k bins for every seed
k_N = np.pi * mock.N_mesh[0] / mock.box[0]  # Nyquist frequency in h/Mpc
fig, ax = plt.subplots(figsize=(7, 5.5))
for tracer in ["intensity", "n_gal", "cross"]:
    P0 = np.asarray(results[tracer + "_P0"])
    ax.errorbar(k, P0.mean(axis=0), P0.std(axis=0, ddof=1), label=tracer, capsize=2)
for n in range(1, 6):  # vertical lines at k_N, k_N/2, ..., k_N/5
    ax.axvline(k_N / n, color="gray", lw=0.8, ls=":" if n > 1 else "--")
ax.set(yscale="log", xlabel=r"$k$ [$h$/Mpc]", ylabel=r"$P_0(k)$ [(Mpc/$h$)$^3$]",
       title=f"quickstart_yaml.py: mean and scatter of {len(seeds)} mocks")
ax.legend()
# the code that made the plot: the simple-jax version and, from a git checkout, its commit
try:
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                            cwd=os.path.dirname(simple_jax.__file__)).stdout.strip() or "unknown commit"
except OSError:
    commit = "unknown commit"
d = mock.input_dict  # the inputs, evaluated
setup = (f"simple-jax {simple_jax.__version__} ({commit}), JAX generator, seeds {seeds}. "
         f"Lyman-alpha I_lambda at z = {mock.redshift}, {'RSD' if mock.RSD else 'real space'}, "
         f"{mock.box[0]:.0f} Mpc/h box, {mock.N_mesh[0]}^3 cells, b = {mock.bias}.\n"
         f"Input P(k): linear, from {mock.astropy_cosmo.name} with n_s = {d['n_s']}, ln(10^10 A_s) = {d['lnAs']} "
         f"(simple_jax.linear_power). Schechter LF (Konno+16) above {d['Lmin']:.0e}.\n"
         f"n_gal: detected galaxies (flux above {d['min_flux']:.0e}); "
         f"Gaussian smoothing: beam {d['sigma_beam']}, resolution {d['dlambda']}.\n"
         f"Pixel noise {d['sigma_noise'].value:.0e} {mock.unit}, no mask. "
         f"Noise and shot noise are not subtracted. No theory curve.\n"
         f"{mock.nkbin} linear k bins from {mock.kmin} to {mock.kmax} h/Mpc. "
         f"Dashed: Nyquist frequency k_N; dotted: k_N/2 to k_N/5.")
fig.text(0.01, 0.01, setup, fontsize=7)
fig.subplots_adjust(bottom=0.3)
fig.savefig("quickstart_P0.png", dpi=150)
print("plot saved to quickstart_P0.png")
