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
shapes of the results, saves each mock in SIMPLE's HDF5 files
(quickstart_seed<seed>.h5 and quickstart_seed<seed>_pk.h5), and plots the
mean monopole P0 of the intensity, galaxy and cross power spectra over the
four mocks. docs/outputs.md
explains the results.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from simple_jax import files, tools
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

# save each mock in SIMPLE's file formats (simple_jax.files), as SIMPLE's
# run(save_meshes=True) does: quickstart_seed<seed>.h5 holds the inputs (with
# seed_lognormal = seed), the meshes and the mean intensity, each with its
# unit as an attribute, and quickstart_seed<seed>_pk.h5 the P(k) of each
# tracer. simple_jax.files.from_file and read_power_spectra, or SIMPLE's
# LognormalIntensityMock.from_file, load them again.
for i, seed in enumerate(seeds):
    results_i = {key: value[i] for key, value in results.items()}  # the results of this seed
    files.save_to_file(mock, results_i, f"quickstart_seed{seed}.h5", seed=seed)
    files.save_power_spectra(mock, results_i, f"quickstart_seed{seed}_pk.h5")
print(f"mocks saved to quickstart_seed<seed>.h5 and quickstart_seed<seed>_pk.h5 for seeds {seeds}")

# plot the mean and scatter of P0 over the four mocks, in the units of the SIMPLE paper
# (Lujan Niemeyer et al. 2023, Sec. 2.1 and Figs. 3-4): the intensity in units of
# its mean u_I = <I> and the galaxies in units of u_g = 1, so the power of the
# intensity fluctuation dI = I - <I> is in u_I^2 (Mpc/h)^3, the cross power in
# u_I (Mpc/h)^3 and the galaxy power in (Mpc/h)^3 (docs/outputs.md)
u_I = float(results["mean_intensity"][0])  # <I> in mock.unit, the same for every seed here
k = np.asarray(results["k"][0])  # the same k bins for every seed
k_N = np.pi * mock.N_mesh[0] / mock.box[0]  # Nyquist frequency in h/Mpc
labels = {"intensity": r"intensity $P_{II}$ [$u_I^2$ (Mpc/$h$)$^3$]",
          "n_gal": r"galaxies $P_{gg}$ [(Mpc/$h$)$^3$]",
          "cross": r"cross $P_{gI}$ [$u_I$ (Mpc/$h$)$^3$]"}
fig, ax = plt.subplots(figsize=(7, 5))
handles = []  # for the legend: the tracers, then the vertical lines
for tracer, label in labels.items():
    P0 = np.asarray(results[tracer + "_P0"])
    handles.append(ax.errorbar(k, P0.mean(axis=0), P0.std(axis=0, ddof=1), label=label, capsize=2))
for n in range(1, 6):  # vertical lines at k_N, k_N/2, ..., k_N/5
    line = ax.axvline(k_N / n, color="gray", lw=0.8, ls=":" if n > 1 else "--",
                      label="$k_N$ (Nyquist)" if n == 1 else "$k_N/2$ to $k_N/5$")
    handles += [line] if n <= 2 else []
ax.set(yscale="log", xlabel=r"$k$ [$h$/Mpc]", ylabel=r"monopole $P_0(k)$ [unit in legend]",
       title=f"quickstart_yaml.py: mean and standard deviation of {len(seeds)} mocks")
unit = mock.unit.to_string("latex_inline")
ax.legend(handles=handles, title=rf"$u_I = \langle I \rangle$ = {u_I:.2g} {unit}", fontsize=9, title_fontsize=9)
fig.tight_layout()
fig.savefig("quickstart_P0.png", dpi=150)
print("plot saved to quickstart_P0.png")
