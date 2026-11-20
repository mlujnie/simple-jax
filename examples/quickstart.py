"""Quickstart: four lognormal Lyman-alpha intensity mapping mocks in one
call, with the inputs as a Python dictionary.

    pip install matplotlib   # for the plot, not installed with simple-jax
    python examples/quickstart.py

It makes four mocks (seeds 1 to 4) of the Lyman-alpha line intensity and of
the detected galaxies at z = 2 in a 256 Mpc/h box with 64^3 cells, prints
the keys and shapes of the results, saves each mock in SIMPLE's HDF5 files
(quickstart_seed<seed>.h5: the inputs, meshes and mean intensity;
quickstart_seed<seed>_pk.h5: the P(k)), and plots the mean monopole P0 of
the intensity, galaxy and cross power spectra over the four mocks. The
setup is that of SIMPLE's tutorial (demo/simple_tutorial_notebook.ipynb in
SIMPLE; simple-jax's copy is examples/simple-interface-tutorial.ipynb), in
a smaller box with other k bins. examples/quickstart_yaml.py does the
same with the inputs in a YAML file, examples/quickstart.yaml, which
explains every input. docs/outputs.md explains the results.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck18

from simple_jax import files
from simple_jax.mock import IntensityMock

luminosity_unit = 1e42 * u.erg / u.s


def luminosity_function(L):
    """dn/dL in 1/Mpc^3/luminosity_unit at L in luminosity_unit: a Schechter
    function with L* = 4.87e42 erg/s, phi* = 3.37e-4 Mpc^-3 and alpha = -1.8,
    fitted to the EW_0 > 60 Angstrom sample at z = 2.2 with alpha fixed
    (Konno et al. 2016, arXiv:1512.01854, Table 5, row "This work (EWgt60
    sample)"; as in SIMPLE's tutorial)."""
    Lstar, phistar, alpha = 4.87, 3.37e-4, -1.8
    return phistar * (L / Lstar)**alpha * np.exp(-L / Lstar) / Lstar


# The inputs: SIMPLE's input dictionary. examples/quickstart.yaml explains
# each one; docs/inputs.md lists all inputs.
inputs = {
    # cosmology and the input matter power spectrum (computed from the cosmology,
    # n_s and ln(10^10 A_s), since no input_pk_filename is given)
    "cosmology": Planck18,
    "n_s": 0.9645,
    "lnAs": 3.094,
    # the box: centred on z = 2, side lengths, cells; the line of sight is axis 0
    "redshift": 2.0,
    "box_size": np.array([256, 256, 256]) * u.Mpc / Planck18.h,
    "N_mesh": [64, 64, 64],
    "RSD": True,  # redshift-space distortions along the line of sight
    # the galaxies: linear bias and luminosity function above Lmin
    "bias": 1.5,
    "luminosity_function": luminosity_function,
    "luminosity_unit": luminosity_unit,
    "Lmin": 2e41 * u.erg / u.s,
    "Lmax": np.inf * u.erg / u.s,
    # the line: Lyman-alpha, mapped as I_lambda in erg/s/cm^2/arcsec^2/Angstrom
    "lambda_restframe": 1215.67 * u.angstrom,
    # detection: galaxies above this flux are detected
    "min_flux": 3e-17 * u.erg / u.s / u.cm**2,
    # the intensity map has all galaxies, the galaxy map only the detected ones
    "galaxy_selection": {"intensity": "all", "n_gal": "detected"},
    # Gaussian smoothing of the intensity map: beam across, resolution along the line of sight
    "do_angular_smooth": True,
    "sigma_beam": 6 * u.arcsec,
    "do_spectral_smooth": True,
    "dlambda": 5 * u.angstrom,
    # Gaussian pixel noise of the intensity map, sigma per cell
    "sigma_noise": 2e-22 * u.erg / u.s / u.cm**2 / u.angstrom / u.arcsec**2,
    # power spectra: tracers and k bins (h/Mpc)
    "run_pk": {"intensity": True, "n_gal": True, "cross": True},
    "kmin": 0.02,
    "kmax": 0.78,
    "nkbin": 31,
}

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
for n, ls in [(1, "--"), (2, ":"), (3, "-.")]:  # vertical lines at k_N, k_N/2 and k_N/3
    handles.append(ax.axvline(k_N / n, color="gray", lw=0.8, ls=ls,
                              label="$k_N$ (Nyquist)" if n == 1 else f"$k_N/{n}$"))
ax.set(yscale="log", xlabel=r"$k$ [$h$/Mpc]", ylabel=r"monopole $P_0(k)$ [unit in legend]",
       title=f"quickstart.py: mean and standard deviation of {len(seeds)} mocks")
unit = mock.unit.to_string("latex_inline")
ax.legend(handles=handles, title=rf"$u_I = \langle I \rangle$ = {u_I:.2g} {unit}", fontsize=9, title_fontsize=9)
fig.tight_layout()
fig.savefig("quickstart_P0.png", dpi=150)
print("plot saved to quickstart_P0.png")

# the same P(k) in physical units: in_physical_units multiplies P0 and P2 by
# <I>^2 (intensity) or <I> (cross), in float64, and returns astropy
# quantities (docs/units.md). Here the first k bin of the first mock's
# intensity P0, in mock.unit^2 (Mpc/h)^3 and in mock.unit^2 Mpc^3 (without h:
# 1 (Mpc/h)^3 = h^-3 Mpc^3), at k in h/Mpc and in 1/Mpc
results_0 = {key: value[0] for key, value in results.items()}  # the first mock
physical = mock.in_physical_units(results_0)
k, P0 = physical["k"], physical["intensity_P0"]
print(f"intensity P0 of seed {seeds[0]} in the first k bin:")
print(f"  as returned:     {float(results_0['intensity_P0'][0]):.6g} <I>^2 (Mpc/h)^3 at k = {k[0]:.4g}")
print(f"  physical units:  {P0[0]:.6g}")
print(f"  without h:       {P0.to(mock.unit**2 * u.Mpc**3)[0]:.6g} at k = {k.to(1 / u.Mpc)[0]:.4g}")
