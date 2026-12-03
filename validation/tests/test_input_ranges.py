"""An input of the right type whose value is out of its range raises a
ValueError that names the key (simple_jax.inputs: above_zero, not_negative).

Before (simple-jax 1148380; project files
pr-checks/simple-jax-input-ranges/before_1148380.log), IntensityMock took a
negative, NaN or infinite lambda_restframe, nu_restframe, sigma_noise,
dlambda, dnu, sigma_beam or footprint_radius, a negative or NaN min_flux, a
negative or zero Lmin, NaN in obs_mask, and a luminosity function with
negative or NaN values, all without an error: a negative noise sigma or
smoothing length acted as the positive one, and a NaN went into the maps.

The setup is that of test_input_errors.py: Planck18, z = 2, a 128 Mpc/h box
with 32^3 cells, a Schechter luminosity function. No mock is drawn.

* test_out_of_range: each value raises a ValueError when the mock is made,
  whose message starts as given.
* test_message: three messages (one value and a mesh, which is counted, in
  full; a function of z by its end and its redshift).
* test_tables: the values in files (each row of an ECSV table of z, also
  outside the box's redshifts, and of the CSV tables of the luminosity
  function and of the selection function).
* test_model_masks: the masks of Power_Spectrum_Model.
* test_accepted: the ends of the ranges that have a meaning keep working:
  min_flux 0 (every galaxy is detected) and infinity (none), sigma_noise 0,
  smoothing lengths 0, kmin 0, mask weights above 1, dn/dL = 0 (a cut).
"""
import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from validation.tests.test_input_errors import DROP, FLUX, I_LAMBDA, NU_LINE, inputs, make, schechter

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

nan, inf = np.nan, np.inf
SMOOTH = {"do_spectral_smooth": True}
SKY = {"run_pk": {"sky_subtracted_intensity": True}}
N = (32, 32, 32)


def mesh(value):
    """A mesh of ones whose first cell is `value`."""
    m = np.ones(N)
    m[0, 0, 0] = value
    return m


def table(dn_dL=1e-4, L=10.0):
    """A luminosity function table of four rows; the third has dn_dL and L."""
    return {"L": np.array([0.1, 1.0, L, 100.0]), "dn/dL": np.array([1e-2, 1e-3, dn_dL, 1e-6])}


ABOVE_0 = "above 0 (and not NaN or infinite)"
FROM_0 = "of 0 or more (and not NaN or infinite)"
OUT = []  # the changes of the reference input, and how the error message starts
for v in (-1.0, 0.0, nan, inf):  # must be above 0
    OUT += [
        ({"lambda_restframe": v * u.AA}, f"lambda_restframe = {v * u.AA!r} must be a wavelength {ABOVE_0}"),
        (dict(NU_LINE, nu_restframe=v * u.GHz), f"nu_restframe = {v * u.GHz!r} must be a frequency {ABOVE_0}"),
        (dict(SKY, footprint_radius=v * u.deg), f"footprint_radius = {v * u.deg!r} must be an angle {ABOVE_0}"),
        ({"nkbin": DROP, "dk": v}, f"dk = {v} must be a wavenumber {ABOVE_0}"),
        ({"luminosity_function": table(L=v)}, f"luminosity_function: the L of the table must be {ABOVE_0}; 1 of 4 "
                                              f"are not, the first is L = {v:g}"),
    ]
for v in (-1.0, 0.0, inf):  # NaN and, for kmax, 0 and -1 raised before, with another message
    OUT.append(({"Lmin": v * u.erg / u.s}, f"Lmin = {v * (u.erg / u.s)!r} must be a luminosity {ABOVE_0}"))
OUT.append(({"kmax": inf}, f"kmax = inf must be a wavenumber {ABOVE_0}"))
for v in (-1.0, nan, inf):  # must be 0 or more
    OUT += [
        ({"sigma_noise": v * I_LAMBDA}, f"sigma_noise = {v * I_LAMBDA!r} must be an "
                                        f"intensity {FROM_0}"),
        ({"sigma_noise": mesh(v) * I_LAMBDA}, "sigma_noise = an array of shape (32, 32, 32) in erg / (Angstrom s "
                                              f"arcsec2 cm2) must be an intensity {FROM_0}; 1 of its 32768"),
        ({"sigma_noise": lambda z, v=v: v * I_LAMBDA}, f"sigma_noise = {v * I_LAMBDA!r} "
         "must be a function of z that returns a quantity (it returned this at z = "),
        (dict(SMOOTH, dlambda=v * u.AA), f"dlambda = {v * u.AA!r} must be a wavelength {FROM_0}"),
        (dict(NU_LINE, **SMOOTH, dnu=v * u.MHz), f"dnu = {v * u.MHz!r} must be a frequency {FROM_0}"),
        ({"do_angular_smooth": True, "sigma_beam": v * u.arcsec},
         f"sigma_beam = {v * u.arcsec!r} must be an angle {FROM_0}"),
        ({"kmin": v}, f"kmin = {v} must be a wavenumber {FROM_0}"),
        ({"obs_mask": mesh(v)}, "obs_mask = an array of shape (32, 32, 32) without a unit must be a mask (0 or 1) "
                                f"or weights {FROM_0}; 1 of its 32768"),
        ({"luminosity_function": table(dn_dL=v)}, "luminosity_function: the dn/dL of the table must be 0 or more "
         f"(and not NaN or infinite); 1 of 4 are not, the first is dn/dL = {v:g} at L = 10"),
        ({"luminosity_function": lambda L, v=v: np.where(L > 1, v, schechter(L))},
         "luminosity_function: the dn/dL of the function must be 0 or more (and not NaN or infinite); "),
    ]
for v in (-1.0, nan):  # a flux limit may be infinite: no galaxy is detected
    OUT += [
        ({"min_flux": v * FLUX}, f"min_flux = {v * FLUX!r} must be a flux of 0 or more (and not NaN)"),
        ({"min_flux": mesh(v) * FLUX}, "min_flux = an array of shape (32, 32, 32) in erg / (s cm2) must be a mesh of "
                                       "fluxes of 0 or more (and not NaN); 1 of its 32768"),
        ({"min_flux": lambda z, v=v: v * FLUX}, f"min_flux = {v * FLUX!r} must be a function of z that "
                                                "returns a quantity (it returned this at z = "),
    ]
# dk larger than kmax - kmin: no bin (before: a mock with nkbin = 0 or -1)
OUT.append(({"nkbin": DROP, "dk": 0.5}, "dk = 0.5 leaves no k bin: floor((kmax - kmin) / dk) - 1 = 0 with "
                                        "kmin = 0.05 and kmax = 0.75 h/Mpc"))


@pytest.mark.parametrize("changes, message", OUT)
def test_out_of_range(changes, message):
    with pytest.raises(ValueError) as error:
        make(**changes)
    assert str(error.value).startswith(message), str(error.value)


def test_message():
    with pytest.raises(ValueError) as error:
        make(sigma_noise=-2e-22 * I_LAMBDA)
    assert str(error.value) == ("sigma_noise = <Quantity -2.e-22 erg / (Angstrom s arcsec2 cm2)> must be an "
                                "intensity of 0 or more (and not NaN or infinite)")
    sigma = np.ones(N)
    sigma[:2] = -1  # two slices
    with pytest.raises(ValueError) as error:
        make(sigma_noise=sigma * I_LAMBDA)
    assert str(error.value) == ("sigma_noise = an array of shape (32, 32, 32) in erg / (Angstrom s arcsec2 cm2) "
                                "must be an intensity of 0 or more (and not NaN or infinite); 2048 of its 32768 "
                                "values are not")
    with pytest.raises(ValueError) as error:  # the function's value and its redshift
        make(min_flux=lambda z: -3e-17 * FLUX)
    assert str(error.value).endswith(") of 0 or more (and not NaN)")
    assert "it returned this at z = 1.9" in str(error.value)
    with pytest.raises(ValueError) as error:  # not the message that Lmin is not below Lmax
        make(Lmax=nan * u.erg / u.s)
    assert str(error.value) == "Lmax = <Quantity nan erg / s> must be a luminosity above Lmin (and not NaN)"


def test_tables(tmp_path):
    def ecsv(column, values, z=(1.5, 2.0, 2.5)):
        name = str(tmp_path / f"{column}.ecsv")
        Table({"redshift": list(z), column: values}).write(name, format="ascii.ecsv", overwrite=True)
        return name

    def csv(**columns):
        name = str(tmp_path / "table.csv")
        Table(columns).write(name, format="csv", overwrite=True)
        return name

    for v in (-1.0, nan):
        name = ecsv("min_flux", [3e-17, v, 3e-17] * FLUX)
        with pytest.raises(ValueError, match="min_flux = '.*' must be a table of fluxes of 0 or more "
                                             r"\(and not NaN\); 1 of its 3 values are not"):
            make(min_flux=name)
    name = ecsv("min_flux", [3e-17, 3e-17, 3e-17] * FLUX, z=(1.5, nan, 2.5))
    with pytest.raises(ValueError, match="min_flux = '.*' must be a table with redshifts of 0 or more"):
        make(min_flux=name)
    # each row of a sigma_noise or limit_ngal table, also where the interpolation to the box's redshifts
    # (1.9 to 2.1) stays in range: a row at z = 5, and a negative row at z = 2.5 next to 9e-22 at z = 1.5
    for v in (-1.0, nan, inf):
        for values, z in [([v, v, v], (1.5, 2.0, 2.5)), ([2e-22, 2e-22, v], (1.5, 2.5, 5.0))]:
            name = ecsv("sigma_noise", values * I_LAMBDA, z)
            with pytest.raises(ValueError, match="sigma_noise = '.*' must be a table with values of sigma_noise "
                                                 r"of 0 or more \(and not NaN or infinite\); . of its 3"):
                make(sigma_noise=name)
        name = ecsv("limit_ngal", [1e-4, 1e-4, v] * u.Mpc**-3, (1.5, 2.5, 5.0))
        with pytest.raises(ValueError, match="limit_ngal = '.*' must be a table with values of limit_ngal of 0"):
            make(min_flux=DROP, limit_ngal=name)
    name = ecsv("sigma_noise", [9e-22, 2e-22, -1e-22] * I_LAMBDA)
    with pytest.raises(ValueError, match="sigma_noise = '.*' must be a table with values of sigma_noise of 0"):
        make(sigma_noise=name)
    make(sigma_noise=ecsv("sigma_noise", [9e-22, 0, 1e-22] * I_LAMBDA))  # 0 in a row is allowed
    make(min_flux=DROP, limit_ngal=ecsv("limit_ngal", [1e-4, 1e-4, 0] * u.Mpc**-3))
    name = ecsv("sigma_noise", [2e-22, 2e-22, 2e-22] * I_LAMBDA, z=(1.5, -2.0, 2.5))
    with pytest.raises(ValueError, match="sigma_noise = '.*' must be a table with redshifts of 0 or more"):
        make(sigma_noise=name)
    # the luminosity function as a CSV file
    with pytest.raises(ValueError, match="luminosity_function: the dn/dL of the table must be 0 or more"):
        make(luminosity_function=csv(**table(dn_dL=-1e-4)))
    # the selection function (used with a min_flux mesh): flux ratios of 0 or more, probabilities from 0 to 1
    S_mesh = {"min_flux": np.ones(N) * 3e-17 * FLUX}
    for r, p, message in [([0.5, -1.0, 2.0], [0.0, 0.5, 1.0], "a table of flux ratios of 0 or more"),
                          ([0.5, nan, 2.0], [0.0, 0.5, 1.0], "a table of flux ratios of 0 or more"),
                          ([0.5, 1.0, 2.0], [0.0, -0.5, 1.0], "a table of probabilities p of 0 or more"),
                          ([0.5, 1.0, 2.0], [0.0, nan, 1.0], "a table of probabilities p of 0 or more"),
                          ([0.5, 1.0, 2.0], [0.0, 0.5, 1.5], "a table of probabilities p of at most 1; its "
                                                             "largest is 1.5")]:
        with pytest.raises(ValueError, match="selection_function = '.*' must be " + message):
            make(selection_function=csv(flux_ratio=r, p=p), **S_mesh)
    make(selection_function=csv(flux_ratio=[0.0, 1.0, 2.0], p=[0.0, 0.5, 1.0]), **S_mesh)  # the ends are allowed


def test_model_masks():
    from simple_jax.model import Power_Spectrum_Model
    for key in ("galaxy_mask", "intensity_mask"):
        for v in (-1.0, nan, inf):
            with pytest.raises(ValueError, match=f"{key} = an array of shape .* must be a mask .* of 0 or more"):
                Power_Spectrum_Model(inputs(), **{key: mesh(v)})
        Power_Spectrum_Model(inputs(), **{key: mesh(0.0)})


def test_accepted():
    assert make(min_flux=0 * FLUX).S_lim == 0  # every galaxy is detected
    assert make(min_flux=inf * FLUX, galaxy_selection={"intensity": "all", "n_gal": "all"}).S_lim == inf  # none is
    assert make(min_flux=mesh(inf) * FLUX).S_lim_mesh[0, 0, 0] == inf
    assert make(min_flux=mesh(0) * FLUX).S_lim_mesh[0, 0, 0] == 0
    make(min_flux=lambda z: 0 * FLUX), make(min_flux=lambda z: inf * FLUX)
    assert make(sigma_noise=0 * I_LAMBDA).sigma_noise == 0
    assert make(sigma_noise=mesh(0) * I_LAMBDA).sigma_noise[0, 0, 0] == 0
    make(sigma_noise=lambda z: 0 * I_LAMBDA)
    smooth = make(do_spectral_smooth=True, dlambda=0 * u.AA, do_angular_smooth=True, sigma_beam=0 * u.arcsec)
    assert (smooth.s_par, smooth.s_perp) == (0, 0)  # no smoothing
    assert make(**dict(NU_LINE, do_spectral_smooth=True, dnu=0 * u.MHz)).s_par == 0
    assert make(kmin=0).kmin == 0
    assert make(Lmax=inf * u.erg / u.s).lf["Lmax"] == pytest.approx(2e9)  # 1e10 Lmin in 1e42 erg/s
    make(obs_mask=mesh(0)), make(obs_mask=mesh(0.5)), make(obs_mask=mesh(2)), make(obs_mask=np.ones(N, dtype=bool))
    make(luminosity_function=table(dn_dL=0.0))  # dn/dL = 0: a cut
    make(luminosity_function=lambda L: np.where(L > 50, 0.0, schechter(L)))
    from simple_jax.mock import IntensityMock
    with pytest.warns(FutureWarning, match="dk is deprecated"):  # make() turns a warning into an error
        assert IntensityMock(inputs(nkbin=DROP, dk=0.2)).nkbin == 2  # floor(0.7 / 0.2) - 1
    with pytest.warns(FutureWarning, match="dk is deprecated"):
        assert IntensityMock(inputs(nkbin=DROP, dk=0.35)).nkbin == 1  # one bin is enough
