"""
Functions to perform the fitting of loaded light curve data using PyCS3.
Author: Sacha Guerrini
"""

import warnings
from typing import Optional

import pycs3.gen.lc_func as lc_func
import pycs3.gen.polyml as polyml
import pycs3.gen.splml as splml
import pycs3.spl.topopt as spl_opt


def fit_spline(
    lcs: list[lc_func.LightCurve],
    nit: int,
    knotstep_rough: int,
    knotstep_fine: int,
    microlensing: str = "none",
    hyperparameters_ml: Optional[dict] = None,
    verbose: bool = False,
):
    """
    Fit a spline to the provided light curves using PyCS3 with optional microlensing modeling.

    Parameters
    ----------
    lcs : list of lc_func.LightCurve
        List of light curve objects to fit.
    nit : int
        Number of iterations for the optimization.
    knotstep_rough : int
        Knot step size for the rough optimization.
    knotstep_fine : int
        Knot step size for the fine optimization.
    microlensing : str, optional
        Type of microlensing to apply. Options are "none", "poly", or "spline". Default is "none".
    hyperparameters_ml : dict, optional
        Hyperparameters for microlensing modeling. Required if microlensing is "poly" or "spline". Default is None.
    verbose : bool, optional
        If True, print detailed information during the fitting process. Default is False.

    Returns
    -------
    spline : spl_opt.Spline
        The fitted spline object.
    """
    if microlensing not in ["none", "poly", "spline"]:
        raise ValueError("microlensing must be one of 'none', 'poly', or 'spline'")

    if microlensing == "none":
        # Apply a polynomial microlensing of degree 0 (i.e., no microlensing) to each light curve for magnitude shifts
        # Get the autoseason gap from the light curves spanned number of days
        autoseasonsgap = max([lc.jds.max() - lc.jds.min() for lc in lcs]) + 10
        for lc in lcs:
            polyml.addtolc(lc, nparams=1, autoseasonsgap=autoseasonsgap)

    if microlensing == "poly":
        if hyperparameters_ml is None:
            raise ValueError(
                "For 'poly' microlensing, hyperparameters_ml must be provided"
            )
        if "nparams" or "autoseasongap" not in hyperparameters_ml:
            raise ValueError(
                "For 'poly' microlensing, 'nparams' and 'autoseasongap' must be provided in hyperparameters_ml"
            )

        # Check type of the hyperparameters_ml values
        if not isinstance(hyperparameters_ml["nparams"], int):
            raise TypeError("hyperparameters_ml['nparams'] must be an integer")
        if not isinstance(hyperparameters_ml["autoseasongap"], (int, float)):
            raise TypeError("hyperparameters_ml['autoseasongap'] must be a number")

        nparams_ml = hyperparameters_ml["nparams"]
        autoseasongap_ml = hyperparameters_ml["autoseasongap"]

        if verbose:
            print(
                f"Adding polynomial microlensing with nparams={nparams_ml} and autoseasongap={autoseasongap_ml} to each light curve"
            )

        for lc in lcs:
            polyml.addtolc(lc, nparams=nparams_ml, autoseasongap=autoseasongap_ml)

    if microlensing == "spline":
        if hyperparameters_ml is None:
            raise ValueError(
                "For 'spline' microlensing, hyperparameters_ml must be provided"
            )
        if "knotstep_ml" and "n_ml" not in hyperparameters_ml:
            raise ValueError(
                "For 'spline' microlensing, 'knotstep_ml' or 'n_ml' must be provided in hyperparameters_ml"
            )

        # Check the typing of the hyperparameters_ml values
        if "knotstep_ml" in hyperparameters_ml and not isinstance(
            hyperparameters_ml["knotstep_ml"], (int, float)
        ):
            raise TypeError(
                "Microlensing hyperparameter 'knotstep_ml' must be a number"
            )
        if "n_ml" in hyperparameters_ml and not isinstance(
            hyperparameters_ml["n_ml"], int
        ):
            raise TypeError("Microlensing hyperparameter 'n_ml' must be an integer")

        # Warn the user that n_ml is ignored if knotstep_ml is provided
        if "knotstep_ml" in hyperparameters_ml and "n_ml" in hyperparameters_ml:
            warnings.warn(
                "Both 'knotstep_ml' and 'n_ml' are provided in hyperparameters_ml. 'n_ml' will be ignored in favor of 'knotstep_ml'."
            )

        if verbose:
            if "knotstep_ml" in hyperparameters_ml:
                print(
                    f"Adding spline microlensing with knotstep={hyperparameters_ml['knotstep_ml']} to each light curve"
                )
            else:
                print(
                    f"Adding spline microlensing with n={hyperparameters_ml['n_ml']} to each light curve"
                )

        for lc in lcs:
            splml.addtolc(
                lc,
                n=hyperparameters_ml["n_ml"] if "n_ml" in hyperparameters_ml else 5,
                knotstep=hyperparameters_ml["knotstep_ml"],
            )

    # Perform the optimisation
    spline = spl_opt.opt_rough(lcs, nit=nit, knotstep=knotstep_rough, verbose=verbose)
    spline = spl_opt.opt_fine(lcs, nit=nit, knotstep=knotstep_fine, verbose=verbose)

    if verbose:
        print(
            f"Fitting completed.\n"
            f"Goodness of fit (chi2/dof): {spline.lastr2nostab:.2f}\n"
        )
    return spline
