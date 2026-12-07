"""The strings of the inputs are read without Python's eval
(simple_jax.inputs.evaluate and parse; fix plan PR 6b, audit finding M12).

Before (simple-jax 2fbc1e5, as SIMPLE), every string of the input dictionary
and every text attribute of a loaded mock file went through eval, with
Python's builtins: 'kmin: __import__("os").system(...) or 0.02' in a YAML
file ran the command and the mock was made, and 'min_flux: input' became
Python's input function, taken as a function of z, which waited for the
keyboard. A string that neither eval nor astropy's Quantity could read was
kept as text, so a misspelled unit in min_flux failed as a file that is not
found (audit of c48cfd5, project files
simple-jax-audit-fable/repro/R4/validation_yaml.py).

* test_shipped_strings: every string of every config in validation/configs/
  and of examples/quickstart.yaml, and the expressions that the tests and the
  validation code give as strings, read to exactly what eval gave (the old
  evaluate is copied below), type included.
* test_parse: what the parser accepts, with its values.
* test_refused: function calls, names, attributes, strings, indexing,
  comparisons, large powers and arithmetic with lists raise, and name what
  is refused; an expression that would write a file writes none.
* test_audit_examples: the two inputs of the audit raise when the mock is
  made, and the command does not run.
* test_unit_typo: a misspelled unit in min_flux, sigma_noise, Lmin, box_size
  or dlambda of the quickstart file raises a ValueError that names the key,
  the string and the unit; a quantity in astropy's own form is accepted.
* test_text_keys: the names of files, folders and cosmologies are kept as
  given, also where they could be read as an expression; min_flux as the
  name of a file that exists is kept, and one that does not exist raises.
* test_file_attributes_are_not_expressions: a text attribute of a mock file
  that is an expression (also one the parser accepts) raises; the
  attributes that save_to_file writes come back.
"""
import os

import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.cosmology import Planck18

from validation.configs import VALIDATION_DIR, load_config

pytestmark = pytest.mark.fast
pytest.importorskip("jax")  # skips this file without JAX (Python 3.8)

EXAMPLES = os.path.join(os.path.dirname(VALIDATION_DIR), "examples")
CONFIGS = sorted(name[:-5] for name in os.listdir(os.path.join(VALIDATION_DIR, "configs")))
# the expressions given as strings in validation/*.py and validation/tests/ (2fbc1e5)
OTHER_STRINGS = [
    ("nu_restframe", "2.4660677486488925e15 * u.Hz"), ("dnu", "1055.48 * u.GHz"),
    ("min_flux", "5e-18 * u.erg / u.s / u.cm**2"), ("limit_ngal", "4e-3 / u.Mpc**3"),
    ("limit_ngal", "1e-2 / u.Mpc**3"), ("limit_ngal", "-1e-3 / u.Mpc**3"),
    ("box_size", "np.array([128, 128, 128]) * u.Mpc / cosmo.h"),
    ("box_size", "np.array([384.0, 256.0, 320.0]) * u.Mpc / cosmo.h"),
    ("voxel_length", "np.array([8.0, 8.0, 8.0]) * u.Mpc / cosmo.h"),
    ("sigma_noise", "4.25e-12 * u.erg / u.s / u.cm**2 / u.sr / u.AA"),
    ("sigma_noise", "5.3e-23 * u.erg / u.s / u.cm**2 / u.arcsec**2 / u.AA"),
    ("sigma_beam", "2 * u.arcmin"), ("dlambda", "5.41 * u.angstrom"),
    ("RSD", "False"), ("RSD", "True"), ("footprint_radius", "9 arcmin"), ("Lmin", "1e41 erg / s"),
]


def old_evaluate(value, cosmo):
    """simple_jax.mock.evaluate of 2fbc1e5, which this pull request removes."""
    if not isinstance(value, str):
        return value
    try:
        return eval(value, {"np": np, "u": u, "const": const, "cosmo": cosmo})
    except Exception:
        try:
            return u.Quantity(value)
        except Exception:
            return value


def assert_identical(new, old, name):
    assert type(new) is type(old), (name, new, old)
    if isinstance(old, u.Quantity):
        assert new.unit == old.unit and str(new.unit) == str(old.unit), (name, new, old)
    assert np.array_equal(new, old) and np.shape(new) == np.shape(old), (name, new, old)


def shipped_strings():
    """(file, key, value) of every top-level string of the shipped YAML files."""
    strings = [("validation/tests", key, value) for key, value in OTHER_STRINGS]
    for name in CONFIGS:
        # without the 311^3 mask and noise meshes (made by python -m validation.paper, not stored)
        strings += [(name, key, value) for key, value in load_config(name).items()
                    if isinstance(value, str) and not (value.endswith("_311.h5") and not os.path.exists(value))]
    with open(os.path.join(EXAMPLES, "quickstart.yaml")) as f:
        strings += [("quickstart", key, os.path.join(EXAMPLES, value) if key == "luminosity_function" else value)
                    for key, value in yaml.safe_load(f).items() if isinstance(value, str)]
    return strings


def test_shipped_strings():
    from simple_jax import inputs
    strings = shipped_strings()
    assert len(strings) > 200 and len({value for _, _, value in strings}) > 40
    for file, key, value in strings:
        assert_identical(inputs.evaluate(key, value, Planck18), old_evaluate(value, Planck18), (file, key))


h = Planck18.h
ACCEPTED = [("2", 2), ("-1e-3", -1e-3), ("+2.5", 2.5), ("1 + 2 * 3 - 4 / 8", 6.5), ("2**3", 8.0),
            ("(1 + 2) * 3", 9), ("True", True), ("False", False), ("None", None),
            ("[64, 64, 64]", [64, 64, 64]), ("(1, 2.5)", [1, 2.5]), ("np.inf", np.inf), ("-np.inf", -np.inf),
            ("2 * np.pi", 2 * np.pi), ("np.array([1, 2, 3])", np.array([1, 2, 3])),
            ("np.array((1.5, 2))", np.array([1.5, 2])), ("np.array([[1, 2], [3, 4]]) * 2", np.array([[2, 4], [6, 8]])),
            ("1215.67 * u.angstrom", 1215.67 * u.angstrom), ("u.Mpc", u.Mpc), ("u.Mpc**3", u.Mpc**3),
            ("4e-3 / u.Mpc**3", 4e-3 / u.Mpc**3), ("2**0.5 * u.Mpc**-3", 2**0.5 * u.Mpc**-3),
            ("const.c / (1215.67 * u.AA)", const.c / (1215.67 * u.AA)), ("cosmo.h", h),
            ("np.array([512, 256, 256]) * u.Mpc / cosmo.h", np.array([512, 256, 256]) * u.Mpc / h),
            ("  6 * u.arcsec ", 6 * u.arcsec), ("1e42 * u.erg / u.s", 1e42 * u.erg / u.s),
            # a list times or divided by a unit or a quantity is the array, as in Python
            ("[512, 256, 256] * u.Mpc / cosmo.h", [512, 256, 256] * u.Mpc / h),
            ("(512, 256, 256) * u.Mpc", (512, 256, 256) * u.Mpc), ("u.Mpc * [1, 2]", u.Mpc * [1, 2]),
            ("[1, 2] / u.Mpc", [1, 2] / u.Mpc), ("[1, 2] * const.c", [1, 2] * const.c)]


@pytest.mark.parametrize("expression, value", ACCEPTED)
def test_parse(expression, value):
    from simple_jax import inputs
    assert_identical(inputs.parse(expression, Planck18), value, expression)
    assert_identical(inputs.evaluate("kmin", expression, Planck18), value, expression)


# the expression, and a part of the error that names what is refused
REFUSED = [("__import__('os').system('echo hi') or 0.02", "is not allowed"),
           ("input", "'input' is not allowed"), ("open('{file}', 'w')", "is not allowed"),
           ("np.array([1, open('{file}', 'w')])", "is not allowed"),
           ("np.ones(3)", "'np.ones(3)' is not allowed"), ("np.array([1, 2], dtype=object)", "is not allowed"),
           ("np.array(3)", "is not allowed"), ("np.load", "'np.load' is not allowed"),
           ("u.Quantity(3)", "'u.Quantity(3)' is not allowed"), ("u.Unit", "no unit 'Unit'"),
           ("u.def_unit", "no unit 'def_unit'"), ("u.__dict__", "no unit '__dict__'"),
           ("u.Mpc.to(u.km)", "is not allowed"), ("u.Mpc.__class__", "is not allowed"),
           ("const.si", "no constant 'si'"), ("const.Constant", "no constant 'Constant'"), ("cosmo.H0", "'cosmo.H0' is not allowed"),
           ("cosmo.H(2.0)", "is not allowed"), ("cosmo", "'cosmo' is not allowed"), ("np", "'np' is not allowed"),
           ("(1).__class__", "is not allowed"), ("'abc'", "'abc' is not a number"), ("b'abc'", "is not a number"),
           ("1j", "is not a number"), ("np.array([1, 2])[0]", "is not allowed"), ("1 < 2", "is not allowed"),
           ("1 if True else 2", "is not allowed"), ("[x for x in [1]]", "is not allowed"),
           ("lambda: 1", "is not allowed"), ("{1: 2}", "is not allowed"), ("7 // 2", "is not allowed"),
           ("7 % 2", "is not allowed"), ("not True", "is not allowed"), ("f'{1}'", "is not allowed"),
           ("9**9**9", "the exponent 9 ** 9 must be a number up to 100"), ("10**400", "the exponent 400"),
           ("2**u.Mpc", "the exponent u.Mpc"), ("2**True", "the exponent True"),
           ("2**-400", "the exponent -400"), ("np.ones([3])", "is not allowed"),
           ("np.array([1], [2])", "is not allowed"),
           ("[0] * 10**9", "arithmetic with the list"), ("10**9 * [0]", "arithmetic with the list '[0]'"),
           ("[1, 2] + [3]", "arithmetic with the list"), ("3 * [1, 2] * u.Mpc", "arithmetic with the list"),
           ("[1, 2] + u.Mpc", "arithmetic with the list"), ("[1, 2] ** u.Mpc", "arithmetic with the list"),
           ("-[1, 2]", "arithmetic with the list"),
           ("3e-17 * u.erg / u.s / u.cm^2", "is not a power in Python: write ** for a power"),
           ("(1 == 1) and 2", "is not allowed"), ("x := 3", "invalid syntax")]


@pytest.mark.parametrize("expression, message", REFUSED)
def test_refused(expression, message, tmp_path):
    from simple_jax import inputs
    file = tmp_path / "written.txt"
    expression = expression.replace("{file}", str(file))
    with pytest.raises(ValueError) as error:
        inputs.evaluate("kmin", expression, Planck18)
    text = str(error.value)
    assert text.startswith(f"kmin = {expression!r} is neither an expression") and message in text, text
    assert not file.exists()


def test_large_values_do_not_hang():
    from simple_jax import inputs
    with pytest.raises(ValueError, match="is neither an expression"):  # in floats: an overflow at once
        inputs.evaluate("kmin", "(((9**100)**100)**100)**100")
    with pytest.raises(ValueError, match="is neither an expression"):  # deeper than Python's parser goes
        inputs.evaluate("kmin", "(" * 5000 + "1" + ")" * 5000)


def quickstart(old, new, tmp_path):
    """The name of a copy of examples/quickstart.yaml with `old` replaced by `new`."""
    with open(os.path.join(EXAMPLES, "quickstart.yaml")) as f:
        text = f.read().replace("quickstart_luminosity_function.csv",
                                os.path.join(EXAMPLES, "quickstart_luminosity_function.csv"))
    assert old in text
    filename = str(tmp_path / "input.yaml")
    with open(filename, "w") as f:
        f.write(text.replace(old, new))
    return filename


def test_audit_examples(tmp_path):
    from simple_jax.mock import IntensityMock
    marker = tmp_path / "CODE_EXECUTED"
    command = f"__import__('os').system('touch {marker}') or 0.02"
    with pytest.raises(ValueError, match="kmin = .* is neither an expression"):
        IntensityMock(quickstart("kmin: 0.02", f"kmin: {command}", tmp_path))
    assert not marker.exists()
    eval(command)  # the control: eval runs it, as simple-jax 2fbc1e5 did
    assert marker.exists()
    with pytest.raises(ValueError, match="min_flux = 'input' is neither the name of an existing file, an "
                                         "expression that simple-jax can read nor a quantity: 'input' is not allowed"):
        IntensityMock(quickstart("min_flux: 3e-17 * u.erg / u.s / u.cm**2", "min_flux: input", tmp_path))


TYPOS = [("min_flux", "u.s / u.cm**2\n", "u.s / u.cmm**2\n", "astropy.units has no unit 'cmm'"),
         ("sigma_noise", "u.angstrom / u.arcsec**2", "u.angstrm / u.arcsec**2", "no unit 'angstrm'"),
         ("Lmin", "Lmin: 2e41 * u.erg", "Lmin: 2e41 * u.ergs", "no unit 'ergs'"),
         ("box_size", "u.Mpc / cosmo.h", "u.Mpcc / cosmo.h", "no unit 'Mpcc'"),
         ("dlambda", "dlambda: 5 * u.angstrom", "dlambda: 5 * u.angstroem", "no unit 'angstroem'"),
         ("min_flux", "min_flux: 3e-17 * u.erg / u.s / u.cm**2", "min_flux: 3e-17 erg/s/cmm^2", "cmm"),
         ("sigma_beam", "sigma_beam: 6 * u.arcsec", "sigma_beam: 6 arcsecs", "arcsecs")]


@pytest.mark.parametrize("key, old, new, message", TYPOS)
def test_unit_typo(key, old, new, message, tmp_path):
    from simple_jax.mock import IntensityMock
    with pytest.raises(ValueError) as error:  # not FileNotFoundError or AttributeError
        IntensityMock(quickstart(old, new, tmp_path))
    text = str(error.value)
    assert text.startswith(f"{key} = '") and "is neither" in text and message in text, text


def test_quantity_strings(tmp_path):
    from simple_jax.mock import IntensityMock
    reference = IntensityMock(quickstart("kmin: 0.02", "kmin: 0.02", tmp_path))
    mock = IntensityMock(quickstart("min_flux: 3e-17 * u.erg / u.s / u.cm**2", "min_flux: 3e-17 erg/s/cm^2",
                                    tmp_path))
    assert mock.S_lim == reference.S_lim == 3e-17
    mock = IntensityMock(quickstart("sigma_beam: 6 * u.arcsec", "sigma_beam: 0.1 arcmin", tmp_path))
    assert mock.s_perp == pytest.approx(reference.s_perp, rel=1e-12)


def test_astropy_quantity_that_is_python_syntax():
    # '1e-3 / Mpc**3' is Python syntax, but with a name that parse refuses; astropy reads it as a quantity
    from simple_jax import inputs
    assert_identical(inputs.evaluate("limit_ngal", "1e-3 / Mpc**3"), u.Quantity(1e-3, u.Mpc**-3), "limit_ngal")
    with pytest.raises(ValueError, match="'Mpcc' is not allowed"):  # parse's reason, if astropy refuses too
        inputs.evaluate("limit_ngal", "1e-3 / Mpcc**3")
    # only a bare name is tried as a quantity: astropy would read '7 % 2' as 7 percent squared (0.0007)
    with pytest.raises(ValueError, match="'7 % 2' is not allowed"):
        inputs.evaluate("kmin", "7 % 2")


def test_seed_as_text(tmp_path, monkeypatch):
    # LognormalIntensityMock takes the seed before IntensityMock reads the strings; SIMPLE's own
    # tests/test_lim_input.yaml has "seed_lognormal: None" (before: the text 'None' was kept as the seed)
    from simple_jax.simple_interface import LognormalIntensityMock
    assert LognormalIntensityMock(quickstart("seed_lognormal: 1", "seed_lognormal: '7'", tmp_path)).seed_lognormal == 7
    seed = LognormalIntensityMock(quickstart("seed_lognormal: 1", "seed_lognormal: '7.0'", tmp_path)).seed_lognormal
    assert seed == 7 and type(seed) is int  # a whole number written as a float is the integer
    # None draws a seed, as SIMPLE does: the number that numpy's randint gives
    monkeypatch.setattr(np.random, "randint", lambda high: 4321 if high == 2**32 - 1 else None)
    assert LognormalIntensityMock(quickstart("seed_lognormal: 1", "seed_lognormal: None", tmp_path)).seed_lognormal == 4321
    for text in ("'7.5'", "'[7]'", "'True'", "seven", "np.inf", "-np.inf"):
        with pytest.raises(ValueError, match="seed_lognormal = "):
            LognormalIntensityMock(quickstart("seed_lognormal: 1", f"seed_lognormal: {text}", tmp_path))


def test_text_keys(tmp_path):
    from simple_jax import inputs
    # text that eval would read as an expression stays text
    for key, text in [("out_dir", "2 * 3"), ("outfile_prefix", "np.pi"), ("cosmology", "Planck18"),
                      ("luminosity_function", "u.Mpc"), ("input_pk_filename", "1e3"),
                      ("f_growth_filename", "True"), ("obs_mask", "cosmo.h"), ("selection_function", "7")]:
        assert inputs.evaluate(key, text, Planck18) is text
    # the name of a file that exists is a file name, also if it reads as an expression
    os.chdir(tmp_path)
    for key in ["min_flux", "limit_ngal", "sigma_noise"]:
        assert inputs.evaluate(key, "7") == 7
        with open("7", "w"):
            pass
        assert inputs.evaluate(key, "7") == "7"
        os.remove("7")
        with pytest.raises(ValueError, match=f"{key} = 'table.ecsv' is neither the name of an existing file, "):
            inputs.evaluate(key, "table.ecsv")
    with pytest.raises(ValueError, match="Lmin = 'table.ecsv' is neither an expression"):
        inputs.evaluate("Lmin", "table.ecsv")


def saved_mock(tmp_path):
    """A mock file of simple_jax.files with the inputs of the quickstart
    file, one mesh of zeros and the mean intensity 1 (no mock is drawn)."""
    from simple_jax import files
    from simple_jax.simple_interface import LognormalIntensityMock
    lim = LognormalIntensityMock(quickstart("out_dir: ./quickstart_output", f"out_dir: {tmp_path}", tmp_path))
    filename = str(tmp_path / "mock.h5")
    # a mesh needs its mean intensity (the meshes are saved in units of it)
    mesh = np.zeros(lim.N_mesh, dtype=np.float32)
    files.save_to_file(lim, {"intensity_mesh": mesh, "mean_intensity": 1.0}, filename)
    return lim, filename


def test_file_attributes_come_back(tmp_path):
    import h5py
    from simple_jax import files
    lim, filename = saved_mock(tmp_path)
    with h5py.File(filename, "r") as f:  # text as save_to_file writes it
        assert f.attrs["min_flux"] == "3e-17 erg / (s cm2)" and f.attrs["Lmax"] == "inf erg / s"
        text = [key for key, value in f.attrs.items() if isinstance(value, str)]
    assert len(text) >= 10
    new, _ = files.from_file(filename)
    for key in text:
        assert_identical(new.mock.input_dict[key], lim.mock.input_dict[key], key)


@pytest.mark.parametrize("key, text", [("Lmin", "2e41 * u.erg / u.s"), ("kmin", "__import__('os').getcwd()"),
                                       ("min_flux", "3e-17 * u.erg / u.s / u.cm**2"), ("min_flux", "input"),
                                       ("RSD", "True"), ("lambda_restframe", "const.c / (2.466e15 * u.Hz)")])
def test_file_attributes_are_not_expressions(key, text, tmp_path):
    import h5py
    from simple_jax import files, inputs
    _, filename = saved_mock(tmp_path)
    if "__" not in text and text != "input":
        inputs.parse(text)  # an expression that an input may hold
    with h5py.File(filename, "a") as f:
        f.attrs[key] = text
    with pytest.raises(ValueError, match=f"the attribute {key} = .* of .*mock.h5 is neither a number nor a quantity"):
        files.from_file(filename)
