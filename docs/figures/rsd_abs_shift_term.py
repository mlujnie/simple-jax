"""Check of the term in |s| of docs/rsd.md, equation (2): nearly Gaussian
redshift-space mocks against the model with sinc(k_par Delta) on the
velocity term, without and with the two parts of the term in |s| that
follow for a Gaussian shift s:

    P = (b [1 - eps (1 - cos(k_par Delta))] + f mu^2 sinc(k_par Delta))^2 P_lin
        + [(1 - cos(k_par Delta)) / Delta]^2 P_|s|,

eps = <|s|> / Delta = sigma_s sqrt(2 / pi) / Delta. P_|s| is the power
spectrum of |s| on the grid: s has the power spectrum
P_s = (f k_par / k^2)^2 P_lin (0 at the Nyquist frequency of the line of
sight, as the generator's velocities) and so the correlation function xi_s(r)
on the grid, sigma_s^2 = xi_s(0), rho = xi_s / sigma_s^2; for two Gaussian
variables with correlation rho,
<|s_1| |s_2|> - <|s|>^2 = (2 sigma_s^2 / pi) [rho arcsin(rho) + sqrt(1 - rho^2) - 1]
(the mean of |x y| of a bivariate normal; I did not look up a reference,
the script checks it by drawing numbers), and P_|s| is its transform.

Setup: as the first case of docs/figures/rsd_cell_factor.py (box 256 Mpc/h,
32^3 cells, Planck18, z = 2, bias 1.5, 8 bins from k_F / 2 to k_N), with the
input P(k) = amplitude x P_lin and n_mocks mocks (seeds from 1):

    python docs/figures/rsd_abs_shift_term.py 0.01 960
    python docs/figures/rsd_abs_shift_term.py 0.05 480

The second part of the formula (eps) is one of several terms of its order;
the others are not derived (docs/rsd.md), and with 0.05 P_lin the mocks lie
between the model with the fluctuation part and the model with both parts.
"""
import sys
import tempfile

import astropy.units as u
import jax.numpy as jnp
import numpy as np
from astropy.cosmology import Planck18

from simple_jax import pk_model, power_spectrum, smoothing
from simple_jax.mock import IntensityMock
from simple_jax.model import Power_Spectrum_Model

amplitude, n_mocks = float(sys.argv[1]), int(sys.argv[2])
BOX, N, BIAS = 256.0, 32, 1.5
CELL = BOX / N

# the formula for <|s_1| |s_2|> against drawn numbers, rho = 0.6
rng = np.random.default_rng(1)
x, y = rng.standard_normal((2, 10**7))
rho = 0.6
drawn = np.mean(np.abs(x) * np.abs(rho * x + np.sqrt(1 - rho**2) * y)) - 2 / np.pi
print("covariance of |s_1|, |s_2| for rho = 0.6: drawn", drawn,
      "formula", 2 / np.pi * (rho * np.arcsin(rho) + np.sqrt(1 - rho**2) - 1))


def schechter(L):
    L_star, phi_star, alpha = 4.87, 3.37e-4, -1.8
    return phi_star * (L / L_star)**alpha * np.exp(-L / L_star) / L_star


k_F, k_N = 2 * np.pi / BOX, np.pi / CELL
inputs = {"cosmology": Planck18, "n_s": 0.9645, "lnAs": 3.094, "redshift": 2.0,
          "single_redshift": True, "RSD": True, "bias": BIAS,
          "box_size": np.array([BOX] * 3) * u.Mpc / Planck18.h, "N_mesh": [N] * 3,
          "luminosity_function": schechter, "luminosity_unit": 1e42 * u.erg / u.s,
          "Lmin": 2e41 * u.erg / u.s, "Lmax": np.inf * u.erg / u.s,
          "lambda_restframe": 1215.67 * u.angstrom,
          "galaxy_selection": {"intensity": "all", "n_gal": "all"}, "run_pk": {"n_gal": True},
          "kmin": k_F / 2, "kmax": k_N, "nkbin": 8}
tmp = tempfile.TemporaryDirectory()
(k_t, P_t), (k_f, f_t), _, _ = IntensityMock(inputs).generator_inputs()
np.savetxt(tmp.name + "/pk.txt", np.column_stack([k_t, amplitude * P_t]), fmt="%.18e")
np.savetxt(tmp.name + "/f.txt", np.column_stack([k_f, f_t]), fmt="%.18e")
inputs.update(input_pk_filename=tmp.name + "/pk.txt", f_growth_filename=tmp.name + "/f.txt")
mock = IntensityMock(inputs)
runs = [mock.run_batch(np.arange(i, i + 16)) for i in range(1, n_mocks + 1, 16)]

# the three models on the k grid
model = Power_Spectrum_Model(inputs)
k, mu, _ = [np.asarray(a) for a in power_spectrum.k_grid(model.N_mesh, model.box)]
k_par = np.asarray(smoothing.wavevectors(model.N_mesh, model.box)[0])
P_lin, f = np.where(k > 0, model.Plin(k), 0.0), np.asarray(model.f_growth(k))
k_par_velocity = np.where(np.isclose(k_par, k_N), 0.0, k_par)  # no velocity at the LOS Nyquist frequency
P_s = (f * k_par_velocity / np.where(k > 0, k, 1.0)**2)**2 * P_lin * np.ones_like(k)
V, n_cells = BOX**3, N**3
xi_s = np.fft.irfftn(P_s, s=(N,) * 3) * (n_cells / V)  # (1/V) sum_k P_s e^{ik.r}
sigma2 = xi_s[0, 0, 0]
rho = np.clip(xi_s / sigma2, -1, 1)
P_abs = np.fft.rfftn(2 * sigma2 / np.pi * (rho * np.arcsin(rho) + np.sqrt(1 - rho**2) - 1)).real * (V / n_cells)
eps = np.sqrt(2 * sigma2 / np.pi) / CELL
print(f"sigma_s = {np.sqrt(sigma2):.3f} Mpc/h, <|s|> / Delta = {eps:.4f}")
sinc, one_minus_cos = np.sinc(k_par * CELL / np.pi), 1 - np.cos(k_par * CELL)
fluctuations = (one_minus_cos / CELL)**2 * P_abs
variants = {"sinc": (BIAS + f * mu**2 * sinc)**2 * P_lin,
            "sinc + fluctuations of |s|": (BIAS + f * mu**2 * sinc)**2 * P_lin + fluctuations,
            "sinc + both parts": (BIAS * (1 - eps * one_minus_cos) + f * mu**2 * sinc)**2 * P_lin + fluctuations}
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("k / k_N", np.asarray(runs[0]["k"][0]) / k_N)
matter_power = pk_model.matter_power
for name, P_m in variants.items():
    pk_model.matter_power = lambda *args, P_m=P_m: jnp.asarray(P_m)  # the model's signal on the grid
    _, P0, P2 = model.get_model("n_gal")
    for ell, P in (("P0", P0), ("P2", P2)):
        mocks = np.concatenate([np.asarray(r["n_gal_" + ell]) for r in runs])
        mean, error = mocks.mean(0), mocks.std(0, ddof=1) / np.sqrt(len(mocks))
        print(f"{ell} mocks / ({name}):", mean / P, " in standard errors:", (mean - P) / error)
pk_model.matter_power = matter_power
