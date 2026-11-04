"""Smoothing of the intensity mesh in JAX, as SIMPLE's aniso_filter_gaussian,
aniso_filter, angular_tophat_filter, sigma_par and sigma_perp
(simple/simple.py, SIMPLE fb42ed3). The transfer functions are computed in
float64, the smoothed fields (apply_filter) in float32.

A field I(x) is smoothed by multiplying its Fourier transform by a real
transfer function D(k_par, k_perp), where x is the line of sight (LOS),
k_par = k_x and k_perp^2 = k_y^2 + k_z^2:

    I~_smoothed(k) = D(k_par, k_perp) I~(k),
    aniso_filter_gaussian:  D = exp(-k_par^2 s_par^2 / 2) exp(-k_perp^2 s_perp^2 / 2),
    aniso_filter:           D = sinc(k_par s_par / 2) exp(-k_perp^2 s_perp^2 / 2),
    angular_tophat_filter:  D = 2 J_1(k_perp R) / (k_perp R),

with sinc(y) = sin(y) / y. A smoothing length of 0 means no smoothing in that
direction. SIMPLE's logging and its warning for smoothing lengths below the
cell size are not translated.

All k are in h/Mpc and lengths in Mpc/h.
"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)  # float64 by default; meshes are made float32 explicitly
import jax.numpy as jnp  # noqa: E402

C = 299792.458  # speed of light in km/s


def sigma_par_wavelength(dlambda, lambda_restframe, H_z):
    """LOS smoothing length for an observed-frame wavelength width dlambda of
    a line at rest wavelength lambda_restframe (in the same units), with
    H_z = H(z) in km/s/(Mpc/h): c dlambda / (lambda_restframe H(z))."""
    return C * dlambda / (lambda_restframe * H_z)


def sigma_par_frequency(dnu, nu_restframe, z, H_z):
    """LOS smoothing length for an observed-frame frequency width dnu of a
    line at rest frequency nu_restframe (in the same units), with H_z = H(z)
    in km/s/(Mpc/h): c dnu (1 + z) / (nu_obs H(z)), nu_obs = nu_restframe / (1 + z)."""
    return C * dnu * (1 + z)**2 / (nu_restframe * H_z)


def sigma_perp(sigma_beam, z, D_A):
    """Comoving angular smoothing length (1 + z) D_A(z) sigma_beam, with
    sigma_beam in radians and the angular diameter distance D_A in Mpc/h."""
    return (1 + z) * D_A * sigma_beam


def wavevectors(N_mesh, box_size):
    """|k_par| = |k_x| and k_perp, on the rfft half grid of a mesh with
    N_mesh cells and side lengths box_size, broadcastable to its shape."""
    kx, ky, kz = [2 * np.pi * jnp.fft.fftfreq(n, d=l / n) for n, l in zip(N_mesh, box_size)]
    kz = kz[: N_mesh[2] // 2 + 1]  # the halved last axis (k_z = -k_N at N_mesh[2] / 2)
    return jnp.abs(kx)[:, None, None], jnp.sqrt(ky[None, :, None]**2 + kz[None, None, :]**2)


def aniso_filter_gaussian(k_par, k_perp, s_par, s_perp):
    """D for Gaussian spectral and angular smoothing."""
    return jnp.exp(-0.5 * k_perp**2 * s_perp**2) * jnp.exp(-0.5 * k_par**2 * s_par**2)


def aniso_filter(k_par, k_perp, s_par, s_perp):
    """D for top-hat spectral (of width s_par) and Gaussian angular smoothing."""
    # jnp.sinc(y) is sin(pi y) / (pi y), and 1 at y = 0
    return jnp.exp(-0.5 * k_perp**2 * s_perp**2) * jnp.sinc(0.5 * k_par * s_par / np.pi)


# Coefficients of Cephes j1 (S. L. Moshier, Cephes Math Library 2.8), as in
# scipy.special.j1 (scipy/xsf, include/xsf/cephes/j1.h)
J1_RP = [-8.99971225705559398224E8, 4.52228297998194034323E11,
         -7.27494245221818276015E13, 3.68295732863852883286E15]
J1_RQ = [1.0, 6.20836478118054335476E2, 2.56987256757748830383E5,
         8.35146791431949253037E7, 2.21511595479792499675E10,
         4.74914122079991414898E12, 7.84369607876235854894E14,
         8.95222336184627338078E16, 5.32278620332680085395E18]
J1_PP = [7.62125616208173112003E-4, 7.31397056940917570436E-2,
         1.12719608129684925192E0, 5.11207951146807644818E0,
         8.42404590141772420927E0, 5.21451598682361504063E0,
         1.00000000000000000254E0]
J1_PQ = [5.71323128072548699714E-4, 6.88455908754495404082E-2,
         1.10514232634061696926E0, 5.07386386128601488557E0,
         8.39985554327604159757E0, 5.20982848682361821619E0,
         9.99999999999999997461E-1]
J1_QP = [5.10862594750176621635E-2, 4.98213872951233449420E0,
         7.58238284132545283818E1, 3.66779609360150777800E2,
         7.10856304998926107277E2, 5.97489612400613639965E2,
         2.11688757100572135698E2, 2.52070205858023719784E1]
J1_QQ = [1.0, 7.42373277035675149943E1, 1.05644886038262816351E3,
         4.98641058337653607651E3, 9.56231892404756170795E3,
         7.99704160447350683650E3, 2.82619278517639096600E3,
         3.36093607810698293419E2]
J1_Z1, J1_Z2 = 1.46819706421238932572E1, 4.92184563216946036703E1  # j_{1,1}^2, j_{1,2}^2


def jinc(x):
    """J_1(x) / x for x >= 0, with Cephes j1 (as scipy.special.j1), so that
    it works under jit and grad: jax.scipy.special has no accurate J_1 (in
    JAX 0.12, bessel_jn(x, v=1) gives nan at x = 0, errors above 1e-4 from
    x = 42 and up to 3 for x < 200)."""
    # x <= 5: J_1(x) = x (x^2 - Z1) (x^2 - Z2) RP(x^2) / RQ(x^2), divided by x
    z = x**2
    small = (z - J1_Z1) * (z - J1_Z2) * jnp.polyval(jnp.array(J1_RP), z)
    small = small / jnp.polyval(jnp.array(J1_RQ), z)
    # x > 5: J_1(x) = sqrt(2 / (pi x)) [P cos(x - 3 pi / 4) - w Q sin(x - 3 pi / 4)],
    # with w = 5 / x and P, Q rational functions of w^2. x5 = max(x, 5) keeps
    # this branch finite (and its gradient free of nan) where it is not used.
    x5 = jnp.maximum(x, 5.0)
    w = 5.0 / x5
    P = jnp.polyval(jnp.array(J1_PP), w**2) / jnp.polyval(jnp.array(J1_PQ), w**2)
    Q = jnp.polyval(jnp.array(J1_QP), w**2) / jnp.polyval(jnp.array(J1_QQ), w**2)
    phase = x5 - 0.75 * np.pi
    large = np.sqrt(2 / np.pi) * (P * jnp.cos(phase) - w * Q * jnp.sin(phase)) / x5**1.5
    return jnp.where(x <= 5.0, small, large)


def angular_tophat_filter(k_perp, R):
    """D for an angular top-hat of comoving radius R (as SIMPLE's
    get_sky_background uses it), 1 at k_perp = 0."""
    return 2 * jinc(k_perp * R)


def apply_filter(field, D):
    """The real field with its Fourier transform multiplied by D (on the rfft
    half grid), in float32: D (computed in float64) is rounded to float32."""
    field_tilde = jnp.fft.rfftn(jnp.asarray(field, jnp.float32))  # complex64
    return jnp.fft.irfftn(field_tilde * jnp.asarray(D, jnp.float32), s=field.shape)
