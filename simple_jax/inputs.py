"""Checks of the input dictionary, before and while IntensityMock reads it,
and the reader of its strings.

A key that the code does not know used to be ignored, so a misspelled key
(sigma_nosie, Rsd, nkbins) silently gave the default, and a switch written
as text (RSD: 'no') switched the option on, since every non-empty string is
true in Python. These checks raise instead, and warn about a key that is
given but not used.

A string such as '1215.67 * u.angstrom' used to be evaluated with Python's
eval, as in SIMPLE, so a YAML file or the attributes of a saved mock could
run any code. evaluate reads such a string with parse instead, which
knows only what an input needs: numbers, arithmetic, np.array, np.inf,
np.pi, astropy's units and constants, and cosmo.h.

Plain Python: nothing here needs JAX.
"""
import ast
import difflib
import operator
import os
import warnings

import astropy.constants as const
import astropy.units as u
import numpy as np

# Every key that the classes of simple-jax read (docs/inputs.md describes
# each). They are SIMPLE's keys (SIMPLE 25add5b, simple/simple.py).
KNOWN_KEYS = [
    # cosmology and input P(k)
    "cosmology", "n_s", "lnAs", "bias", "input_pk_filename", "f_growth_filename",
    # box
    "redshift", "box_size", "N_mesh", "voxel_length", "single_redshift", "RSD",
    # line and map
    "lambda_restframe", "nu_restframe", "brightness_temperature",
    # luminosity function
    "luminosity_unit", "luminosity_function", "Lmin", "Lmax",
    # detection
    "galaxy_selection", "min_flux", "limit_ngal", "selection_function",
    # smoothing
    "do_spectral_smooth", "dlambda", "dnu", "do_spectral_tophat_smooth", "do_angular_smooth", "sigma_beam",
    # noise, mask and sky subtraction
    "sigma_noise", "obs_mask", "footprint_radius",
    # power spectra
    "run_pk", "kmin", "kmax", "nkbin", "dk",
    # SIMPLE's class (simple_interface.LognormalIntensityMock): seed and output files
    "seed_lognormal", "out_dir", "outfile_prefix",
]
# Keys of SIMPLE that simple-jax dropped, and what happens instead. They
# are accepted, so that an input written for SIMPLE still loads, with a
# warning if they ask for what simple-jax does not do (see check_keys).
DROPPED_KEYS = {
    "verbose": "simple-jax prints nothing",
    "calc_pk_lognormal": "simple-jax does not compute lognormal_galaxies' own P(k) of the catalog",
    "output_galidx": "simple-jax does not write the galaxies' cell indices of lognormal_galaxies",
}
# The keys that switch an option on or off
SWITCHES = ["single_redshift", "RSD", "brightness_temperature", "do_spectral_smooth",
            "do_spectral_tophat_smooth", "do_angular_smooth"] + list(DROPPED_KEYS)


def unknown_key_error(key, known, where="input"):
    """The ValueError for a key that is not in `known`: it names the key and
    the known key closest to it (difflib: the most letters in common, in
    order, here without regard to upper and lower case, so that Rsd finds
    RSD), or lists all known keys if none is close."""
    lower = {k.lower(): k for k in known}  # the known keys by their lower-case form
    close = [lower[k] for k in difflib.get_close_matches(str(key).lower(), list(lower), n=1)]
    hint = f"Did you mean '{close[0]}'?" if close else "The known keys are: " + ", ".join(known) + "."
    return ValueError(f"unknown {where} key '{key}'. {hint}")


def check_keys(d):
    """Raise a ValueError for a key of the input dictionary d that
    simple-jax does not know, naming the closest known key. A key that
    simple-jax dropped from SIMPLE is accepted (check_switches warns if it
    is switched on)."""
    for key in d:
        if key not in KNOWN_KEYS and key not in DROPPED_KEYS:
            raise unknown_key_error(key, KNOWN_KEYS + list(DROPPED_KEYS))


def check_switches(d):
    """Raise a ValueError unless each switch that is given in d is True or
    False (or None, as if not given). Text such as 'no' or 'false' is
    refused: Python takes every non-empty string as true, so it would switch
    the option on. Call it on the evaluated inputs, where a YAML string
    'False' has become False. A key that simple-jax dropped from SIMPLE
    gives a warning if it is switched on, since then the user asks for what
    is not done."""
    for key in SWITCHES:
        check_bool(key, d.get(key))
        if key in DROPPED_KEYS and d.get(key):  # True (after check_bool it is a boolean or None)
            warnings.warn(f"the input '{key}' is ignored: {DROPPED_KEYS[key]}.")


def check_bool(name, value):
    """Raise a ValueError unless value is True, False or None (numpy's
    booleans, which an HDF5 file returns, are accepted too)."""
    if value is not None and not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} = {value!r} must be True or False (a boolean, not {type(value).__name__})")


def check_run_pk(run_pk, tracers):
    """Raise a ValueError unless run_pk (None: not given) is a dictionary
    whose keys are tracers and whose values are True or False."""
    if run_pk is None:
        return
    dictionary("run_pk", run_pk)
    for tracer, value in run_pk.items():
        if tracer not in tracers:
            raise unknown_key_error(tracer, tracers, "run_pk")
        check_bool(f"run_pk['{tracer}']", value)


def warn_unused(d, flux_limit_mesh):
    """Warn about each key that is given in d (the evaluated inputs) but not
    used, with the reason. flux_limit_mesh: whether min_flux is a mesh.
    A smoothing length whose switch is given as False does not warn: the
    user switched the smoothing off and may switch it on again. It warns if
    the switch is not given at all, since then it was probably forgotten.
    do_spectral_tophat_smooth: True warns unless do_spectral_smooth is True:
    it only chooses the shape of the smoothing that do_spectral_smooth
    switches on."""
    given = {key for key, value in d.items() if value is not None}
    by_wavelength = "lambda_restframe" in given  # the line is given by its rest wavelength
    unused = [
        # (the key, whether it is unused, why)
        ("dlambda", "do_spectral_smooth" not in given, "do_spectral_smooth: True is not given"),
        ("dnu", "do_spectral_smooth" not in given, "do_spectral_smooth: True is not given"),
        ("dlambda", d.get("do_spectral_smooth") and not by_wavelength,
         "the line is given by nu_restframe, so the smoothing length is dnu"),
        ("dnu", d.get("do_spectral_smooth") and by_wavelength,
         "the line is given by lambda_restframe, so the smoothing length is dlambda"),
        ("do_spectral_tophat_smooth", d.get("do_spectral_tophat_smooth") and not d.get("do_spectral_smooth"),
         "do_spectral_smooth is not True, so nothing is smoothed along the line of sight"),
        ("sigma_beam", "do_angular_smooth" not in given, "do_angular_smooth: True is not given"),
        ("limit_ngal", "min_flux" in given, "min_flux is given and sets the flux limit"),
        ("nu_restframe", by_wavelength, "lambda_restframe is given and sets the line"),
        ("selection_function", not flux_limit_mesh,
         "it is used only with a min_flux mesh (one flux limit per cell)"),
    ]
    for key, is_unused, why in unused:
        if key in given and is_unused:
            warnings.warn(f"the input '{key}' is given but not used: {why}.")


# The keys whose strings are text (the name of a file, of a cosmology or of
# a folder): never read as an expression
TEXT_KEYS = ["cosmology", "input_pk_filename", "f_growth_filename", "luminosity_function", "obs_mask",
             "selection_function", "out_dir", "outfile_prefix"]
# The keys whose string is the name of a file (a table or a mesh) or a value
FILE_OR_VALUE_KEYS = ["min_flux", "limit_ngal", "sigma_noise"]

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: operator.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
NUMPY_NAMES = {"inf": np.inf, "pi": np.pi}  # np.array is the one function, see parse
MAX_POWER = 100  # the largest exponent: units need 3 or 4


def evaluate(key, value, cosmo=None):
    """The input `key` as IntensityMock uses it. A value that is not a
    string is returned as it is, and so is the string of a key that takes
    text (TEXT_KEYS) and, for min_flux, limit_ngal and sigma_noise, the name
    of a file that exists. Any other string is an expression (parse), like
    '1215.67 * u.angstrom' or 'np.array([512, 512, 512]) * u.Mpc / cosmo.h'
    with cosmo the astropy cosmology of the inputs, or a quantity as astropy
    reads it, like '9 arcmin' or '1e-3 / Mpc**3' (and as simple_jax.files
    writes it; astropy's reader of quantities has its own grammar of numbers
    and unit names and evaluates nothing). A string that is neither raises a
    ValueError that names the key and the string.

    SIMPLE evaluates the string with eval and, if that and u.Quantity fail,
    keeps it as text, so a misspelled unit became "a file name" and failed
    later as a file that is not found.
    """
    if not isinstance(value, str) or key in TEXT_KEYS:
        return value
    if key in FILE_OR_VALUE_KEYS and os.path.exists(value):
        return value
    if key in SWITCHES and value.strip() not in ("True", "False", "None"):
        check_bool(key, value)  # raises: text such as 'no' for a switch
    if key in DICTIONARY_KEYS:
        dictionary(key, value)  # raises: text for a key that takes a dictionary
    try:
        return parse(value, cosmo)
    except SyntaxError as error:  # not written as Python: a quantity such as '9 arcmin'?
        try:
            return u.Quantity(value)
        except Exception as quantity_error:  # astropy's reason says more than Python's "invalid syntax"
            reason = f"{error.msg} as an expression; as a quantity: {str(quantity_error).rstrip('.')}"
    except UnknownName as error:  # a quantity in astropy's form can also be Python syntax: '1e-3 / Mpc**3'
        try:
            return u.Quantity(value)
        except Exception:
            reason = str(error)  # parse's reason names the name that is refused
    except Exception as error:  # written as Python, but with something parse does not accept
        reason = str(error)
    file = "the name of an existing file, " if key in FILE_OR_VALUE_KEYS else ""
    raise ValueError(f"{key} = {value!r} is neither {file}an expression that simple-jax can read nor "
                     f"a quantity: {reason}. An expression may hold numbers, + - * / **, lists, "
                     "np.array([...]), np.inf, np.pi, astropy units (u.Mpc) and constants (const.c), and "
                     "cosmo.h; anything else must be given in a Python dictionary, as its value.")


class UnknownName(ValueError):
    """A bare name in an expression (Mpc, input). Only then is the string
    also tried as an astropy quantity ('1e-3 / Mpc**3'); for anything else
    that parse refuses, astropy could read another meaning into Python
    syntax ('7 % 2' would be 7 percent squared, 0.0007)."""


def parse(expression, cosmo=None):
    """The value of an expression written as Python, without eval: the
    syntax tree that Python's ast module makes of it is walked, and only
    these nodes have a value:

    * numbers, True, False and None;
    * lists and tuples of them, and np.array(list);
    * + - * / ** of two values and + - of one. The exponent is a plain
      number of at most MAX_POWER, and a whole number that is raised to a
      power becomes a float (2**3 is 8.0). A list takes no arithmetic, but
      for * or / with a unit or a quantity, where it is the array of its
      entries ([512, 512, 512] * u.Mpc), as it is for Python;
    * np.inf, np.pi, u.<unit> (astropy.units), const.<constant>
      (astropy.constants) and cosmo.h (the h of the cosmology `cosmo`).

    Everything else (other names, attributes and function calls, strings,
    comparisons, indexing, ...) raises a ValueError that names it. Raises
    a SyntaxError if the expression is not Python at all."""
    return value_of(ast.parse(expression.strip(), mode="eval").body, cosmo)


def value_of(node, cosmo):
    """The value of one node of the syntax tree (see parse)."""
    if isinstance(node, ast.Constant):
        # bool is a subclass of int, so True and False pass here too
        if node.value is None or isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"{node.value!r} is not a number")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [value_of(item, cosmo) for item in node.elts]
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](operand_of(node.operand, cosmo))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = operands(node, cosmo)
        if isinstance(node.op, ast.Pow):
            # a plain, small exponent: 9**9**9 would compute for hours
            if isinstance(right, bool) or not isinstance(right, (int, float)) or abs(right) > MAX_POWER:
                raise ValueError(f"the exponent {text_of(node.right)} must be a number up to {MAX_POWER}")
            if isinstance(left, int):  # in floats, where a large power is inf, not a long integer
                left = float(left)
        return BINARY[type(node.op)](left, right)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        module, name = node.value.id, node.attr
        if module == "np" and name in NUMPY_NAMES:
            return NUMPY_NAMES[name]
        if module == "u" and isinstance(getattr(u, name, None), u.UnitBase):
            return getattr(u, name)
        if module == "u":
            raise ValueError(f"astropy.units has no unit '{name}'")
        if module == "const" and isinstance(getattr(const, name, None), const.Constant):
            return getattr(const, name)
        if module == "const":
            raise ValueError(f"astropy.constants has no constant '{name}'")
        if module == "cosmo" and name == "h":
            if cosmo is None:
                raise ValueError("cosmo.h needs the cosmology of the inputs")
            return cosmo.h
    if (isinstance(node, ast.Call) and text_of(node.func) == "np.array" and len(node.args) == 1
            and not node.keywords and isinstance(node.args[0], (ast.List, ast.Tuple))):
        return np.array(value_of(node.args[0], cosmo))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError(f"'^' in '{text_of(node)}' is not a power in Python: write ** for a power")
    if isinstance(node, ast.Name):
        raise UnknownName(f"'{node.id}' is not allowed")
    raise ValueError(f"'{text_of(node)}' is not allowed")


def operands(node, cosmo):
    """The two values that the + - * / ** of `node` acts on. A list is
    allowed only where Python makes an array of it: times or divided by an
    astropy unit or quantity ([512, 512, 512] * u.Mpc). With a number, *
    would repeat the list (10**9 * [0] fills the memory), so that and all
    other arithmetic with a list is refused."""
    values = [value_of(node.left, cosmo), value_of(node.right, cosmo)]
    for i, side in enumerate([node.left, node.right]):
        if isinstance(values[i], list):
            with_unit = isinstance(values[1 - i], (u.UnitBase, u.Quantity))
            if not (with_unit and isinstance(node.op, (ast.Mult, ast.Div))):
                raise ValueError(f"arithmetic with the list '{text_of(side)}' is not allowed; "
                                 "write np.array([...])")
            values[i] = np.array(values[i])
    return values


def operand_of(node, cosmo):
    """The value of a node that + or - in front acts on: not a list."""
    if isinstance(node, (ast.List, ast.Tuple)):
        raise ValueError(f"arithmetic with the list '{text_of(node)}' is not allowed; write np.array([...])")
    return value_of(node, cosmo)


def text_of(node):
    """The node written out as Python, for the error messages (ast.unparse
    is new in Python 3.9; before, the node's description by ast.dump)."""
    return ast.unparse(node) if hasattr(ast, "unparse") else ast.dump(node)


# What each input must be, by the name its error message uses
MESSAGES = {"cosmology": "the cosmology", "redshift": "the redshift of the middle of the box",
            "box_size": "the box's three side lengths", "luminosity_function": "the luminosity function",
            "luminosity_unit": "the unit of L in the luminosity function",
            "Lmin": "the luminosity of the faintest galaxies",
            "galaxy_selection": "which galaxies each map holds, e.g. {'intensity': 'all', 'n_gal': 'detected'}",
            "bias": "the linear galaxy bias", "dlambda": "the spectral smoothing length, with do_spectral_smooth",
            "dnu": "the spectral smoothing length for a line given by nu_restframe, with do_spectral_smooth",
            "sigma_beam": "the beam's standard deviation, with do_angular_smooth",
            "footprint_radius": "the radius of the footprint, for a sky-subtracted tracer"}


# the keys that take a dictionary, each with an example
DICTIONARY_KEYS = {"galaxy_selection": "{'intensity': 'all', 'n_gal': 'detected'}",
                   "run_pk": "{'intensity': True, 'n_gal': True}"}


def dictionary(key, value):
    """value, or a ValueError that names the key and shows an example if it
    is not a dictionary (galaxy_selection: 'all' was a TypeError)."""
    if not isinstance(value, dict):
        raise ValueError(f"{key} = {value!r} must be a dictionary such as {DICTIONARY_KEYS[key]}")
    return value


def shape_of(value):
    """The shape of a value: () for one number or quantity, (3,) for three.
    A list of quantities is read as astropy reads it (numpy cannot take its
    shape); what is not numbers at all (a function, text) has shape ()."""
    try:
        return np.shape(u.Quantity(value))
    except Exception:
        pass
    try:
        return np.shape(value)
    except Exception:
        return ()


def shown(value):
    """The value as an error message shows it: itself, or for an array of
    more than 6 numbers (a mesh) its shape and unit, since printing a mesh
    takes dozens of lines."""
    shape = shape_of(value)
    if np.prod(shape) <= 6:
        return repr(value)
    unit = f" in {value.unit}" if hasattr(value, "unit") else " without a unit"
    return f"an array of shape {shape}{unit}"


def required(d, key):
    """d[key], or a ValueError that names the key and what it is if it is
    not given (None counts as not given)."""
    if d.get(key) is None:
        raise ValueError(f"the input '{key}' is required ({MESSAGES[key]}), but it is not given")
    return d[key]


def in_unit(key, value, unit, what, like=None, plain_number=False, shape=()):
    """The input `key` as a number (or an array of numbers) in `unit`, or a
    ValueError that names the key, what it must be (`what`, e.g. "a
    length"), an example unit (`like`; by default `unit` itself) and the
    value given. plain_number: a number without a unit is in `unit` (kmin,
    kmax and dk, as in SIMPLE); otherwise it is refused, as astropy refuses
    to convert it. shape: the shape the value must have, by default () for
    one value (a list of one value is refused too: the code downstream
    needs a number); None for any shape (a mesh)."""
    try:
        quantity = u.Quantity(value, unit) if plain_number else u.Quantity(value)
        result = quantity.to_value(unit)
    except Exception as error:
        hint = ""
        if not hasattr(value, "unit") and not isinstance(value, str):
            hint = " It has no unit: multiply it by an astropy unit."
        like = u.Unit(unit).to_string() if like is None else like
        raise ValueError(f"{key} = {shown(value)} must be {what}: an astropy quantity in a unit such as {like}."
                         f"{hint} (astropy: {error})") from None
    if shape is not None and np.shape(result) != shape:
        wanted = "one value" if shape == () else f"{shape[0]} values"
        raise ValueError(f"{key} = {shown(value)} must be {what}: {wanted}, not an array of shape "
                         f"{np.shape(result)}")
    return result


def number(key, value, what="a number"):
    """The input `key` as a float, or a ValueError that names the key. Not
    a number: True or False (float(True) is 1.0), NaN and infinity, and a
    quantity with a unit (astropy reads the YAML text '3.094 3.1', two
    numbers by a slip, as 3.094 in a unit of 3.1, whose float is 9.59)."""
    try:
        if isinstance(value, (bool, np.bool_)) or getattr(value, "unit", 1) != 1:
            raise TypeError
        result = float(value)
    except Exception:
        result = np.nan
    if not np.isfinite(result):
        raise ValueError(f"{key} = {shown(value)} must be {what}")
    return result


def whole(key, value, what="a whole number above 0"):
    """The input `key` as an int, or a ValueError that names the key if it
    is not a whole number above 0 (31.5 bins were rounded down to 31)."""
    result = number(key, value, what)
    if result != int(result) or result < 1:
        raise ValueError(f"{key} = {shown(value)} must be {what}")
    return int(result)


def three(key, values, what):
    """The three entries of the input `key` (one per axis, the line of sight
    first), or a ValueError that names the key if it does not have three."""
    if shape_of(values) != (3,):
        raise ValueError(f"{key} = {shown(values)} must have three {what}, one per axis (the line of sight first)")
    return values


def above_zero(key, value, numbers, what):
    """Raise a ValueError that names the key unless all `numbers` (the
    value in its unit) are finite and above 0. For the keys whose 0, NaN or
    infinity fails in the next line with an error that does not name them
    (a division by the box size, a unit of scale 0, a number of cells)."""
    if not np.all(np.isfinite(numbers) & (np.asarray(numbers) > 0)):
        raise ValueError(f"{key} = {shown(value)} must be {what} above 0 (and not NaN or infinite)")


def not_negative(key, value, numbers, what, infinite=False):
    """Raise a ValueError that names the key unless all `numbers` (the
    value in its unit) are 0 or more and not NaN, and finite unless
    `infinite` (a flux limit of infinity is a limit above every galaxy).
    For the keys whose negative value or NaN gave a mock without an error
    (a negative noise sigma or smoothing length acted as the positive one,
    a NaN went into the maps). For an array (a mesh, a table) the message
    counts the values that are not."""
    numbers = np.asarray(numbers, dtype=float)
    good = numbers >= 0  # False for NaN
    if not infinite:
        good = good & np.isfinite(numbers)
    if not np.all(good):
        count = f"; {np.sum(~good)} of its {numbers.size} values are not" if numbers.size > 1 else ""
        limits = "not NaN" if infinite else "not NaN or infinite"
        raise ValueError(f"{key} = {shown(value)} must be {what} of 0 or more (and {limits}){count}")
