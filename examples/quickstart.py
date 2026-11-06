"""Quickstart: four lognormal Lyman-alpha intensity mapping mocks in one
call, with the inputs as a Python dictionary.

    pip install matplotlib   # for the plot, not installed with simple-jax
    python examples/quickstart.py

It makes four mocks (seeds 1 to 4) of the Lyman-alpha line intensity and of
the detected galaxies at z = 2 in a 256 Mpc/h box with 64^3 cells, prints
the keys and shapes of the results, and plots the mean monopole P0 of the
intensity, galaxy and cross power spectra over the four mocks. The setup is
that of SIMPLE's tutorial (demo/simple_tutorial_notebook.ipynb in SIMPLE;
simple-jax's copy is examples/tutorial.ipynb), in a smaller box with other k
bins. examples/quickstart_yaml.py does the same with the inputs in a YAML
file, examples/quickstart.yaml, which explains every input.
docs/outputs.md explains the results.
"""
import os
import subprocess
import textwrap

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck18

import simple_jax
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

# for the plot caption (change it when you change the luminosity function)
lf_description = "Schechter LF of Konno et al. 2016 (z = 2.2, EW_0 > 60 AA, alpha fixed)"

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
fig, ax = plt.subplots(figsize=(7, 6.5))
for tracer in ["intensity", "n_gal", "cross"]:
    P0 = np.asarray(results[tracer + "_P0"])
    ax.errorbar(k, P0.mean(axis=0), P0.std(axis=0, ddof=1), label=tracer, capsize=2)
for n in range(1, 6):  # vertical lines at k_N, k_N/2, ..., k_N/5
    ax.axvline(k_N / n, color="gray", lw=0.8, ls=":" if n > 1 else "--")
ax.set(yscale="log", xlabel=r"$k$ [$h$/Mpc]", ylabel=r"$P_0(k)$ [(Mpc/$h$)$^3$]",
       title=f"quickstart.py: mean and scatter of {len(seeds)} mocks")
ax.legend()
# The caption states the setup. All of it but the luminosity function is read
# from the mock, so it stays right when the inputs change.
# The code that made the plot: the simple-jax version and, from a git checkout of
# simple-jax (a .git folder next to the simple_jax package), its commit. An
# installed copy has no commit: git would report the commit of whatever repository
# the installation is in.
repo = os.path.dirname(os.path.dirname(os.path.abspath(simple_jax.__file__)))
commit = "unknown commit"
if os.path.exists(os.path.join(repo, ".git")):
    try:
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                                cwd=repo).stdout.strip() or commit
    except OSError:  # git is not installed
        pass
d = mock.input_dict  # the inputs, evaluated
line = f"{mock.lambda_0} AA" if mock.lambda_0 is not None else f"{mock.nu_0:.4g} Hz"  # rest frame
if d.get("input_pk_filename") and d.get("f_growth_filename"):
    pk = f"from {d['input_pk_filename']} and {d['f_growth_filename']}"
else:
    pk = (f"linear, from {mock.astropy_cosmo.name} with n_s = {d['n_s']}, ln(10^10 A_s) = {d['lnAs']} "
          f"(A_s at 0.05/Mpc; simple_jax.linear_power)")
setup = (f"simple-jax {simple_jax.__version__} ({commit}), JAX generator, seeds {seeds}. "
         f"Map in {mock.unit} of the line at {line} (rest frame), z = {mock.redshift}, "
         f"{'RSD' if mock.RSD else 'real space'}, box {' x '.join(f'{L:.0f}' for L in mock.box)} Mpc/h, "
         f"{' x '.join(str(N) for N in mock.N_mesh)} cells. "
         f"Input P(k): {pk}. Bias b = {mock.bias}. {lf_description} above Lmin = {d['Lmin']:.1e}. "
         f"Intensity map: {mock.galaxy_selection['intensity']} galaxies; galaxy map: "
         f"{mock.galaxy_selection['n_gal']} galaxies (flux limit {d.get('min_flux', 'none')}). "
         f"Smoothing lengths: {'top-hat' if mock.tophat else 'Gaussian'} {mock.s_par:.3g} Mpc/h along "
         f"and Gaussian {mock.s_perp:.3g} Mpc/h across the line of sight (0: none). "
         f"Pixel noise sigma: {d.get('sigma_noise', 'none')}. {'No mask' if mock.mask is None else 'Masked'}. "
         f"P0 of I/I_mean and n_gal/n_mean; noise and shot noise are not subtracted. No theory curve. "
         f"{mock.nkbin} linear k bins from {mock.kmin} to {mock.kmax} h/Mpc. "
         f"Dashed: Nyquist frequency k_N; dotted: k_N/2 to k_N/5.")
fig.text(0.01, 0.01, "\n".join(textwrap.wrap(setup, 150)), fontsize=7)  # in lines of 150 characters
fig.subplots_adjust(bottom=0.24)
fig.savefig("quickstart_P0.png", dpi=150)
print("plot saved to quickstart_P0.png")
