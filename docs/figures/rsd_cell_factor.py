"""The worked cases of docs/rsd.md: redshift-space mocks of the built-in
generator against the model with and without sinc(k_par Delta) on the
velocity term. Writes docs/rsd_cell_factor.png and prints the numbers of
the tables in docs/rsd.md.

Setup: box 256 Mpc/h; astropy's Planck18; one redshift z = 2 for all
galaxies; bias 1.5; all galaxies of a Schechter luminosity function above
2e41 erg/s in the galaxy map (236,685 on average, 1/n_bar = 70.9 (Mpc/h)^3);
no mask, smoothing or noise; P_lin(k) and f(k) computed by
simple_jax.linear_power (n_s = 0.9645, ln(1e10 A_s) = 3.094); 12 bins from
k_F / 2 (k_F = 2 pi / 256 h/Mpc) to k_N; 480 mocks per case (seeds 1 to 480,
run_batch). Three cases:

    cells   Delta     input P(k)
    32^3    8 Mpc/h   0.05 P_lin   (small shifts, nearly Gaussian field)
    32^3    8 Mpc/h   P_lin
    64^3    4 Mpc/h   P_lin

It also prints a second table (not plotted): the same comparison in the
same 8 bins from k_F / 2 to 0.39 h/Mpc for cells of 8, 4 and 2 Mpc/h (32^3,
64^3 and 128^3 cells), input P_lin, with 240, 240 and 96 mocks (seeds from 1),
and for cells of 4 Mpc/h with the input 0.25 P_lin and 0.05 P_lin (240 mocks
each).

About 8 minutes on a 4-core CPU.

Run from the repository's root: python docs/figures/rsd_cell_factor.py
"""
import tempfile

import astropy.units as u
import matplotlib
import numpy as np
from astropy.cosmology import Planck18

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simple_jax import lognormal_catalog  # noqa: E402
from simple_jax.mock import IntensityMock  # noqa: E402
from simple_jax.model import Power_Spectrum_Model  # noqa: E402

BOX, SEEDS = 256.0, np.arange(1, 481)
CASES = [(32, 0.05), (32, 1.0), (64, 1.0)]  # cells per side, factor on P_lin


def schechter(L):
    """dn/dL in Mpc^-3 per 1e42 erg/s, L in 1e42 erg/s."""
    L_star, phi_star, alpha = 4.87, 3.37e-4, -1.8
    return phi_star * (L / L_star)**alpha * np.exp(-L / L_star) / L_star


def run(n_cells, amplitude, tmp_dir, seeds=SEEDS, batch=16, kmax=None, nkbin=12):
    """k, and for P0 and P2: the mean of the mocks, its standard error, the
    model with the cell factor and the Kaiser formula itself. kmax None: k_N."""
    k_F, k_N = 2 * np.pi / BOX, np.pi * n_cells / BOX
    inputs = {"cosmology": Planck18, "n_s": 0.9645, "lnAs": 3.094, "redshift": 2.0,
              "single_redshift": True, "RSD": True, "bias": 1.5,
              "box_size": np.array([BOX] * 3) * u.Mpc / Planck18.h, "N_mesh": [n_cells] * 3,
              "luminosity_function": schechter, "luminosity_unit": 1e42 * u.erg / u.s,
              "Lmin": 2e41 * u.erg / u.s, "Lmax": np.inf * u.erg / u.s,
              "lambda_restframe": 1215.67 * u.angstrom,
              "galaxy_selection": {"intensity": "all", "n_gal": "all"}, "run_pk": {"n_gal": True},
              "kmin": k_F / 2, "kmax": kmax or k_N, "nkbin": nkbin}
    # P_lin(k) and f(k) of the cosmology, as the mock would compute them, P_lin times amplitude
    (k, P), (k_f, f), _, _ = IntensityMock(inputs).generator_inputs()
    np.savetxt(tmp_dir + "/pk.txt", np.column_stack([k, amplitude * P]), fmt="%.18e")
    np.savetxt(tmp_dir + "/f.txt", np.column_stack([k_f, f]), fmt="%.18e")
    inputs.update(input_pk_filename=tmp_dir + "/pk.txt", f_growth_filename=tmp_dir + "/f.txt")
    mock = IntensityMock(inputs)
    # the shifts s = v_x / aH (Mpc/h) of the galaxies of the generator's catalog of seed 1
    pk, f_table, aH, _ = mock.generator_inputs()
    velocity = lognormal_catalog.generate(*pk, 1.5, [BOX] * 3, n_cells, mock.N_gal, 1, f_table, aH)[2]
    print(f"{n_cells}^3 cells, {amplitude:g} P_lin: sigma_s = {np.std(velocity[:, 0]) / aH:.3f} Mpc/h")
    runs = [mock.run_batch(seeds[i:i + batch]) for i in range(0, len(seeds), batch)]
    out = {"k": np.asarray(runs[0]["k"][0])}
    models = {name: Power_Spectrum_Model(inputs, rsd_cell_factor=factor).get_model("n_gal")
              for name, factor in (("model", True), ("kaiser", False))}
    for i, ell in enumerate(("P0", "P2")):
        mocks = np.concatenate([np.asarray(r["n_gal_" + ell]) for r in runs])
        out[ell] = {"mean": mocks.mean(0), "error": mocks.std(0, ddof=1) / np.sqrt(len(mocks)),
                    "model": models["model"][1 + i], "kaiser": models["kaiser"][1 + i]}
    return out


fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex="col", sharey="row")
styles = {"kaiser": dict(color="#eb6834", marker="s", label="Kaiser formula"),
          "model": dict(color="#2a78d6", marker="o", label=r"with sinc($k_\parallel \Delta$) on $f\mu^2$")}
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for column, (n_cells, amplitude) in enumerate(CASES):
    with tempfile.TemporaryDirectory() as tmp_dir:
        out = run(n_cells, amplitude, tmp_dir)
    k_N = np.pi * n_cells / BOX
    print(f"{n_cells}^3 cells, Delta = {BOX / n_cells:g} Mpc/h, k_N = {k_N:.4f} h/Mpc, {amplitude:g} P_lin")
    print("k [h/Mpc]     ", out["k"])
    print("k / k_N       ", out["k"] / k_N)
    for row, ell in enumerate(("P0", "P2")):
        ax, P = axes[row, column], out[ell]
        for name, style in styles.items():
            ax.errorbar(out["k"], P["mean"] / P[name], P["error"] / np.abs(P[name]), ls="-", lw=1,
                        ms=4, capsize=2, **style)
            print(f"{ell} mocks / {name:6s}", P["mean"] / P[name])
        print(f"{ell} error / model ", P["error"] / np.abs(P["model"]))
        ax.axhline(1, color="0.4", lw=0.8)
        for fraction, name in ((1, "$k_N$"), (2, "$k_N/2$"), (3, "$k_N/3$")):
            ax.axvline(k_N / fraction, color="0.6", lw=0.8, ls=":")
            if row == 0:
                ax.text(k_N / fraction, 1.012, name, ha="right", va="bottom", fontsize=8,
                        color="0.3", transform=ax.get_xaxis_transform())
        ax.grid(alpha=0.2)
    power = r"$P_{\rm lin}$" if amplitude == 1 else rf"{amplitude:g} $P_{{\rm lin}}$"
    axes[0, column].set_title(rf"$\Delta$ = {BOX / n_cells:g} Mpc/$h$, input {power}", pad=18, fontsize=10)
    axes[1, column].set_xlabel(r"$k$ [$h$/Mpc]")
axes[0, 0].set_ylabel("monopole: mocks / model")
axes[1, 0].set_ylabel("quadrupole: mocks / model")
axes[0, 0].set_ylim(0.75, 1.12)
axes[1, 0].set_ylim(0.0, 2.5)  # cuts off the last points of the model with sinc, see the printed numbers
axes[1, 0].legend(title="model", frameon=False, loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("docs/rsd_cell_factor.png", dpi=150)

# the same k bins for three cell sizes, and for cells of 4 Mpc/h with a smaller input P(k)
for n_cells, amplitude, n_mocks, batch in ((32, 1.0, 240, 16), (64, 1.0, 240, 16), (128, 1.0, 96, 4),
                                           (64, 0.25, 240, 16), (64, 0.05, 240, 16)):
    with tempfile.TemporaryDirectory() as tmp_dir:
        out = run(n_cells, amplitude, tmp_dir, np.arange(1, n_mocks + 1), batch, kmax=0.39, nkbin=8)
    print(f"{n_cells}^3 cells, Delta = {BOX / n_cells:g} Mpc/h, {amplitude:g} P_lin, {n_mocks} mocks, "
          "k [h/Mpc]", out["k"])
    for ell in ("P0", "P2"):
        for name in ("kaiser", "model"):
            print(f"{ell} mocks / {name:6s}", out[ell]["mean"] / out[ell][name])
        print(f"{ell} error / model ", out[ell]["error"] / np.abs(out[ell]["model"]))
