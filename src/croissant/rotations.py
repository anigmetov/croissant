from functools import partial

import jax
import numpy as np
import s2fft
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.time import Time
from lunarsky import MCMF

from .utils import lmax_from_shape


def rotate_alm(alm, rotation, dl_array=None):
    """Rotate spherical harmonic coefficients with arbitrary batch axes.

    Spin-weighted fields rotate through the same Wigner-D action once their
    coefficients have been formed in a consistent spin basis. This helper
    therefore applies one spatial rotation to every leading batch/component
    axis without treating Q and U as independent scalar maps.
    """
    alm = jax.numpy.asarray(alm)
    lmax = lmax_from_shape(alm.shape)
    if dl_array is None:
        dl_array = s2fft.generate_rotate_dls(lmax + 1, rotation[1])
    rotate_one = partial(
        s2fft.utils.rotation.rotate_flms,
        L=lmax + 1,
        rotation=rotation,
        dl_array=dl_array,
    )
    batch_shape = alm.shape[:-2]
    flat = alm.reshape((-1,) + alm.shape[-2:])
    rotated = jax.vmap(rotate_one)(flat)
    return rotated.reshape(batch_shape + alm.shape[-2:])


def jd_to_et(jd_tdb):
    """Convert a TDB Julian date to SPICE ephemeris seconds from J2000."""
    return (np.asarray(jd_tdb, dtype=np.float64) - 2451545.0) * 86400.0


def _mepa_frame(et, fallback_frame=None):
    if et is not None:
        obstime = Time("J2000", scale="tdb") + float(et) * units.s
    else:
        obstime = getattr(
            fallback_frame,
            "obstime",
            Time("J2000", scale="tdb"),
        )
    return MCMF(obstime=obstime)


def get_rot_mat(from_frame, to_frame, et=None):
    """
    Get the rotation matrix that transforms from one frame to another.

    Parameters
    ----------
    from_frame : str or astropy frame
        The coordinate frame to transform from.
    to_frame : str or astropy frame
        The coordinate frame to transform to.

    Returns
    -------
    rmat : np.ndarray
        The rotation matrix.

    """
    try:
        from_name = from_frame.name
    except AttributeError:
        from_name = from_frame
    try:
        to_name = to_frame.name
    except AttributeError:
        to_name = to_frame
    if str(from_name).lower() == "mepa":
        from_frame = _mepa_frame(et, fallback_frame=to_frame)
        from_name = "mcmf"
    if str(to_name).lower() == "mepa":
        to_frame = _mepa_frame(et, fallback_frame=from_frame)
        to_name = "mcmf"
    # skycoord does not support galactic -> cartesian, do the inverse
    if from_name.lower() == "galactic":
        from_frame = to_frame
        to_frame = "galactic"
        return_inv = True
    else:
        return_inv = False
    x, y, z = np.eye(3)  # unit vectors
    sc = SkyCoord(
        x=x, y=y, z=z, frame=from_frame, representation_type="cartesian"
    )
    rmat = sc.transform_to(to_frame).cartesian.xyz.value
    if return_inv:
        rmat = rmat.T
    return rmat


def rotmat_to_euler(mat, eulertype="ZYZ"):
    """
    Convert a rotation matrix to Euler angles in the specified convention.

    Parameters
    ----------
    mat : np.ndarray
        The rotation matrix.
    eulertype : {"ZYX", "ZYZ"}
        The Euler angle convention to use.

    Returns
    -------
    eul : tup
        The Euler angles in the specified convention.

    Notes
    -----
    The preferred convention for croissant is ZYZ, since it uses s2fft
    for rotations and spherical harmonics.

    ``ZYZ'' is the convention typically used for Wigner D matrices, which
    s2fft uses. Wikipedia calls it Euler angles Z1-Y2-Z3. This would be
    used in s2fft.utils.rotation.rotate_flms.

    ``ZYX'' is the default healpy convention, what you would make ``rot''
    when you call healpy.Rotator(rot, euletype="ZYX"). Wikipedia refers
    to this as Tait-Bryan angles X1-Y2-Z3.

    """
    if eulertype == "ZYX":
        return rotmat_to_eulerZYX(mat)
    elif eulertype == "ZYZ":
        return rotmat_to_eulerZYZ(mat)
    else:
        raise ValueError("Invalid Euler angle convention.")


def rotmat_to_eulerZYX(mat):
    """
    Convert a rotation matrix to Euler angles in the ZYX convention. This is
    sometimes referred to as Tait-Bryan angles X1-Y2-Z3.

    Parameters
    ----------
    mat : np.ndarray
        The rotation matrix.

    Returns
    --------
    eul : tup
        The Euler angles in the order yaw, -pitch, roll. This is the input
        healpy.rotator.Rotator expects when ``eulertype'' is ZYX.

    """
    beta = -np.arcsin(mat[0, 2])  # pitch
    cb = np.cos(beta)
    if np.abs(cb) > 1e-10:  # can divide by cos(beta)
        gamma = np.arctan2(mat[1, 2] / cb, mat[2, 2] / cb)  # roll
        alpha = np.arctan2(mat[0, 1] / cb, mat[0, 0] / cb)  # yaw
    # else: cos(beta) = 0, sensitive only to alpha+gamma or alpha-gamma;
    # this is called gimbal lock. We take gamma = 0.
    else:
        gamma = 0
        alpha = np.arctan2(-mat[1, 0], mat[1, 1])

    eul = (alpha, -beta, gamma)  # healpy convention for ZYX
    return eul


def rotmat_to_eulerZYZ(mat):
    """
    Convert a rotation matrix to Euler angles in the ZYZ convention. This is
    sometimes referred to as Euler angles Z1-Y2-Z3.

    Parameters
    ----------
    mat : np.ndarray
        The rotation matrix.

    Returns
    --------
    eul : tup
        The Euler angles in the order alpha, beta, gamma. This is the input
        s2fft.utils.rotation.rotate_flms expects.

    """
    alpha = np.arctan2(mat[1, 2], mat[0, 2])
    cos_beta = mat[2, 2]
    beta = np.arctan2(np.sqrt(1 - cos_beta**2), cos_beta)
    gamma = np.arctan2(mat[2, 1], -mat[2, 0])
    eul = (alpha, beta, gamma)
    return eul


def generate_euler_dl(lmax, from_frame, to_frame, et=None):
    """
    Generate the Euler angles and reduced Wigner d-function values for a
    coordinate transformation.

    Parameters
    ----------
    lmax : int
        The maximum spherical harmonic degree.
    from_frame : str or astropy frame
        The coordinate system of the input alm.
    to_frame : str or astropy frame
        The coordinate system of the output alm.

    Returns
    -------
    euler : jnp.ndarray
        The Euler angles for the coordinate transformation.
    dl_array : jnp.ndarray
        The reduced Wigner d-function values for the coordinate transformation.

    """
    rmat = get_rot_mat(from_frame, to_frame, et=et)
    euler = rotmat_to_euler(rmat, eulertype="ZYZ")
    dl_array = s2fft.generate_rotate_dls(lmax + 1, euler[1])
    return euler, dl_array


def _gal_to_eq_mcmf(alm, eul=None, dl_array=None, world="moon"):
    """
    Rotate alm from galactic to equatorial or mcmf coordinates.

    Parameters
    ----------
    alm : array_like
        The input alm in galactic coordinates. Last two axes should be
        the (l, m) indices. Preceding are batch dimensions.
    eul : tuple
        The Euler angles for the galactic to equatorial transformation.
    dl_array : jnp.ndarray
        Precomputed reduced Wigner d-function values for the galactic
        to equatorial transformation. If not provided, it will be
        computed on the fly.
    world : {"moon", "earth"}
        Whether to use the galactic to equatorial transformation for
        the moon or the earth (equatorial coordinates are different for
        the two worlds). This is ignored if eul and dl_array are
        provided.

    Returns
    -------
    alm_eq : jnp.ndarray
        The output alm in equatorial coordinates.

    """
    lmax = lmax_from_shape(alm.shape)
    if eul is None or dl_array is None:
        if world == "moon":
            frame = "mcmf"
        elif world == "earth":
            frame = "fk5"
        else:
            raise ValueError("Invalid world. Must be 'moon' or 'earth'.")
        eul, dl_array = generate_euler_dl(lmax, "galactic", frame)
    return rotate_alm(alm, eul, dl_array=dl_array)


def gal2eq(alm, eul=None, dl_array=None):
    """
    Rotate alm from galactic to equatorial coordinates.

    Parameters
    ----------
    alm : array_like
        The input alm in galactic coordinates. Last two axes should be
        the (l, m) indices. Preceding are batch dimensions.
    eul : tuple
        The Euler angles for the galactic to equatorial transformation.
    dl_array : jnp.ndarray
        Precomputed reduced Wigner d-function values for the galactic
        to equatorial transformation. If not provided, it will be
        computed on the fly.

    Returns
    -------
    alm_eq : jnp.ndarray
        The output alm in equatorial coordinates.

    """
    return _gal_to_eq_mcmf(alm, eul=eul, dl_array=dl_array, world="earth")


def gal2mcmf(alm, eul=None, dl_array=None):
    """
    Rotate alm from galactic to MCMF coordinates (moon equatorial).

    Parameters
    ----------
    alm : array_like
        The input alm in galactic coordinates. Last two axes should be
        the (l, m) indices. Preceding are batch dimensions.
    eul : tuple
        The Euler angles for the galactic to MCMF transformation.
    dl_array : jnp.ndarray
        Precomputed reduced Wigner d-function values for the galactic
        to MCMF transformation. If not provided, it will be
        computed on the fly.

    Returns
    -------
    alm_eq : jnp.ndarray
        The output alm in equatorial coordinates.

    """
    return _gal_to_eq_mcmf(alm, eul=eul, dl_array=dl_array, world="moon")


def gal2mepa(alm, et, eul=None, dl_array=None):
    """Rotate Galactic coefficients to the Moon mean-Earth/polar-axis frame."""
    lmax = lmax_from_shape(alm.shape)
    if eul is None or dl_array is None:
        eul, dl_array = generate_euler_dl(
            lmax,
            "galactic",
            "mepa",
            et=et,
        )
    return rotate_alm(alm, eul, dl_array=dl_array)
