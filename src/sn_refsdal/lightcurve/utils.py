"""
Utility functions for light curve data processing.
Author: Sacha Guerrini
"""

import warnings

import numpy as np
from pycs3.gen import lc_func


def flux_to_mag(f, ferr, zp=0.0):
    """
    Convert flux to magnitude and flux error to magnitude error.

    Parameters
    ----------
    f : float or array-like
        Flux value(s).
    ferr : float or array-like
        Flux error value(s).
    zp : float, optional
        Zero point for the magnitude conversion. Default is 0.0.
    """
    mag = -2.5 * np.log10(f) + zp
    magerr = 2.5 / np.log(10) * ferr / f
    return mag, magerr


def mag_to_flux(mag, magerr, zp=0.0):
    """
    Convert magnitude to flux and magnitude error to flux error.

    Parameters
    ----------
    mag : float or array-like
        Magnitude value(s).
    magerr : float or array-like
        Magnitude error value(s).
    zp : float, optional
        Zero point for the flux conversion. Default is 0.0.
    """
    f = 10 ** ((zp - mag) / 2.5)
    ferr = f * (np.log(10) / 2.5) * magerr
    return f, ferr


def get_time_delays(lcs: list[lc_func.LightCurve], ref_lc: lc_func.LightCurve):
    """
    Compute the time delays between a reference light curve and a list of other light curves.

    Parameters
    ----------
    lcs : list of lc_func.LC
        List of light curve objects to compare.
    ref_lc : lc_func.LC
        Reference light curve object.

    Returns
    -------
    delays : list[float]
        List of time delays for each light curve relative to the reference.
    """
    delays = [lc.timeshift - ref_lc.timeshift for lc in lcs]
    return delays


def constant_ml_value(
    lc: lc_func.LightCurve,
):
    """
    Compute the constant microlensing value for a given light curve.
    Returns an error if the microlensing is not constant.

    Parameters
    ----------
    lc : lc_func.LC
        Light curve object to analyze.

    Returns
    -------
    ml_value : float
        Constant microlensing value.
    """
    if lc.ml is None:
        return 0.0

    if len(lc.ml.mllist) != 1 or len(lc.ml.mllist[0].params) != 1:
        warnings.warn(
            "Microlensing is not constant for this light curve (Object: {}). Be careful".format(
                lc.object
            )
        )

    return float(lc.ml.mllist[0].params[0])


def get_relative_magnifications(
    lcs: list[lc_func.LightCurve], ref_lc: lc_func.LightCurve
):
    """
    Compute the relative magnifications between a reference light curve and a list of other light curves.

    Parameters
    ----------
    lcs : list of lc_func.LC
        List of light curve objects to compare.
    ref_lc : lc_func.LC
        Reference light curve object.

    Returns
    -------
    rel_mags : list[float]
        List of relative magnifications for each light curve relative to the reference.
    """
    effective_mag_offsets = [float(lc.magshift + constant_ml_value(lc)) for lc in lcs]
    reference_offset = float(ref_lc.magshift + constant_ml_value(ref_lc))
    relative_mag_offset = [
        eff_mag - reference_offset for eff_mag in effective_mag_offsets
    ]
    relative_magnifications = [10 ** (0.4 * rel_mag) for rel_mag in relative_mag_offset]
    return relative_magnifications
