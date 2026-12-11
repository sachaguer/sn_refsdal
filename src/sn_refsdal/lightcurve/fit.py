"""
Functions to perform the fitting of loaded light curve data using PyCS3.
Author: Sacha Guerrini
"""

import os
import shutil
import warnings
from typing import Optional

import pycs3.gen.lc_func as lc_func
import pycs3.gen.polyml as polyml
import pycs3.gen.spl as spl
import pycs3.gen.splml as splml
import pycs3.gen.util as util
import pycs3.pipe.optimiser as optimiser
import pycs3.sim.draw as sim_draw
import pycs3.sim.run as sim_run
import pycs3.sim.twk as twk
import pycs3.spl.topopt as spl_opt

from sn_refsdal.lightcurve.utils import constant_ml_value

DEFAULT_CONFIG_OPT = {"max_core": 8, "n_curve_stat": 16, "max_iter": 30}


# ==========================
# Functions related to the fitting of light curves using PyCS3 routines
# ==========================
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
        if not {"nparams", "autoseasongap"} <= hyperparameters_ml.keys():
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
            polyml.addtolc(lc, nparams=nparams_ml, autoseasonsgap=autoseasongap_ml)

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


# ==========================
# Functions related to the uncertainty estimation of the fitted spline using PyCS3 routines
# ==========================
def estimate_internal_uncertainty(
    lcs: list[lc_func.LightCurve],
    n_copies: int,
    n_pkl_files: int,
    output_path: str,
    mock_id: str,
    kwargs_optim: dict = {},
    tsrand: int = 10,
):
    """
    Estimate the internal uncertainty of the fitted spline by creating multiple copies of the light curves. The internal uncertainty is estimated by fitting splines varying the initial conditions of the optimizer. The function heavily relies on the PyCS3 routines.

    Parameters
    ----------
    lcs : list of lc_func.LightCurve
        List of light curve objects to fit.
    n_copies : int
        Number of copies to create for each light curve.
    n_pkl_files : int
        Number of pickle files to save the results.
    output_path : str, optional
        Path to save the output pickle files. If None, no files will be saved.
    kwargs_optim : dict, optional
        Additional keyword arguments to pass to the optimizer. Default runs the fit without microlensing.
    tsrand : int, optional
        Range of time shifts to apply to the light curves for generating copies. Default is 10 (Shift between -10 and 10).

    Returns
    -------
    success_dic : dict
        Dictionary containing the success status of each fit for the generated copies.
    """
    # Clean the target directory if it exists
    if os.path.exists(output_path + f"/sims_internal_{mock_id}"):
        shutil.rmtree(output_path + f"/sims_internal_{mock_id}")

    # Generate copies of the light curves
    sim_draw.multidraw(
        lcs,
        onlycopy=True,
        n=n_copies,
        npkl=n_pkl_files,
        simset=f"internal_{mock_id}",
        destpath=output_path,
    )

    # Clean the target directory for the optimisation
    if os.path.exists(output_path + f"/sims_internal_{mock_id}_opt_spl"):
        shutil.rmtree(output_path + f"/sims_internal_{mock_id}_opt_spl")

    kwargs_fit_spline = {
        "nit": kwargs_optim.get("nit", 5),
        "knotstep_rough": kwargs_optim.get("knotstep", None),
        "knotstep_fine": kwargs_optim.get("knotstep", None),
        "microlensing": kwargs_optim.get("microlensing", False),
        "hyperparameters_ml": kwargs_optim.get("hyperparameters_ml", {}),
        "verbose": kwargs_optim.get("verbose", False),
    }

    # Run the fitting on the generated copies
    success_dict = sim_run.multirun(
        f"internal_{mock_id}",
        lcs,
        fit_spline,
        kwargs_fit_spline,
        optset="spl",
        tsrand=tsrand,
        keepopt=True,
        destpath=output_path,
    )

    return success_dict


def estimate_external_uncertainty(
    lcs: list[lc_func.LightCurve],
    spline: spl.Spline,
    n_copies: int,
    n_pkl_files: int,
    output_path: str,
    mock_id: str,
    optim_directory: str,
    model_directory: str,
    kwargs_optim: dict = {},
    tsrand: int = 10,
):
    """
    Estimate the external uncertainty of the fitted spline by creating multiple copies of the light curves and tweaking their microlensing to reproduce the power spectrum of the residuals. The external uncertainty is estimated by fitting splines varying the microlensing of the light curves.

    Parameters
    ----------
    lcs : list of lc_func.LightCurve
        List of light curve objects to fit.
    spline : spl.Spline
        The fitted spline object.
    n_copies : int
        Number of copies to create for each light curve.
    n_pkl_files : int
        Number of pickle files to save the results.
    output_path : str
        Path to save the output pickle files. If None, no files will be saved.
    tweakml_path : str
        Path to save the microlensing tweaking results.
    kwargs_optim : dict, optional
        Additional keyword arguments to pass to the optimizer. Default runs the fit without microlensing.
    tsrand : int, optional
        Range of time shifts to apply to the light curves for generating copies. Default is 10 (Shift between -10 and 10).
    """
    # Characterise the noise in the residuals of the light curve.
    fit_vector = optimiser.get_fit_vector(
        lcs, spline
    )  # Estimate the input noise properties (target).

    knotstep = kwargs_optim.get("knotstep", None)
    if knotstep is None:
        raise ValueError(
            "knotstep must be provided in kwargs_optim for spline microlensing"
        )
    mltype = kwargs_optim.get("mltype", "none")
    hyperparameters_ml = kwargs_optim.get("hyperparameters_ml", None)
    if mltype not in ["none", "poly", "spline"]:
        raise ValueError("mltype must be one of 'none', 'poly', or 'spline'")
    if mltype in ["poly", "spline"] and hyperparameters_ml is None:
        raise ValueError(
            "For 'poly' or 'spline' microlensing, hyperparameters_ml must be provided in kwargs_optim"
        )

    polyml = False
    for lc in lcs:
        if lc.ml is None:
            # Add a flat microlensing to the light curve if it doesn't have one
            splml.addtolc(lc, n=2)

        elif lc.ml.mltype == "poly":
            polyml = True
            # Preserve the constant term of the constant term in the magnitude shift.
            constant_ml = constant_ml_value(lc)
            lc.shiftmag(constant_ml)

            # polynomial microlensing cannot be tweaked so will be replaced by a spline microlensing
            lc.rmml()

    if polyml:
        warnings.warn(
            "Polynomial microlensing detected in the light curves. It will be replaced by a spline microlensing for the external uncertainty estimation."
        )

        # Do a round of optimisation without microlensing to get a better estimate of the spline and the residuals
        spline = spl_opt.opt_fine(
            lcs,
            nit=kwargs_optim.get("nit", 5),
            knotstep=knotstep,
            verbose=False,
            bokeps=knotstep / 3.0,
            stabext=100,
        )

        for lc in lcs:
            splml.addtolc(lc, n=2)

        os.makedirs(output_path + f"/sims_external_{mock_id}", exist_ok=True)
        util.writepickle(
            [lcs, spline],
            output_path + f"/{model_directory}/adapted_fit_polyml_{mock_id}.pkl",
        )

    # Run the optimisation to characterise the noise in the residuals of the light curves
    tweak_ml_list = characterise_noise(
        lcs,
        spline,
        fit_vector,
        knotstep=knotstep,
        mltype=mltype,
        optim_directory=optim_directory,
        tolerance=kwargs_optim.get("tolerance", 0.75),
        config=kwargs_optim.get("config", DEFAULT_CONFIG_OPT),
        hyperparameters_ml=hyperparameters_ml,
    )

    # Clean the target directory if it exists
    if os.path.exists(output_path + f"/sims_external_{mock_id}"):
        shutil.rmtree(output_path + f"/sims_external_{mock_id}")

    # Compute the residuals and generate the mocks
    sim_draw.saveresiduals(lcs, spline)
    sim_draw.multidraw(
        lcs,
        spline=spline,
        n=n_copies,
        npkl=n_pkl_files,
        simset=f"external_{mock_id}",
        destpath=output_path,
        tweakml=tweak_ml_list,
        truetsr=tsrand,
    )

    kwargs_fit_spline = {
        "nit": kwargs_optim.get("nit", 5),
        "knotstep_rough": kwargs_optim.get("knotstep", None),
        "knotstep_fine": kwargs_optim.get("knotstep", None),
        "microlensing": kwargs_optim.get("mltype", "none"),
        "hyperparameters_ml": kwargs_optim.get("hyperparameters_ml", None),
        "verbose": kwargs_optim.get("verbose", False),
    }

    if os.path.exists(output_path + f"/sims_external_{mock_id}_opt_spl"):
        shutil.rmtree(output_path + f"/sims_external_{mock_id}_opt_spl")

    success_dict = sim_run.multirun(
        f"external_{mock_id}",
        lcs,
        fit_spline,
        kwargs_fit_spline,
        optset="spl",
        tsrand=tsrand,
        keepopt=True,
        destpath=output_path,
    )

    return success_dict


# ===========================
# Utility functions for aspects related to the fitting or uncertainty estimation of light curves using PyCS3 routines
# ===========================
def characterise_noise(
    lcs: list[lc_func.LightCurve],
    spline: spl.Spline,
    fit_vector: list,
    knotstep: int,
    mltype: str,
    optim_directory: str,
    tolerance: float = 0.75,
    config: dict = DEFAULT_CONFIG_OPT,
    hyperparameters_ml: Optional[dict] = None,
):
    """
    Optimises amplitude and redness parameters to reproduce the power spectrum of the residuals between the light curves and the fitted spline.

    Parameters
    ----------
    lcs : list of lc_func.LightCurve
        List of light curve objects to fit.
    spline : spl.Spline
        The fitted spline object.
    fit_vector : list
        List of fit parameters.
    knotstep : int
        Knot step size for the spline.
    mltype : str
        Type of microlensing applied. Options are "none", "poly", or "spline".
    optim_directory : str
        Directory to save the optimisation results.
    stream : str
        Stream name for the optimisation.
    tolerance : float, optional
        Tolerance for the optimisation. Default is 0.75.
    config : dict, optional
        Additional configuration parameters for the optimisation. A default configuration is used if not provided.

    Returns
    -------
    list[function]
        List of functions to tweak the microlensing of the light curves based on the optimisation results.
    """
    os.makedirs(optim_directory, exist_ok=True)

    # Computes the residuals as an attribute of the light curves
    sim_draw.saveresiduals(lcs, spline)

    # Define the function attach_ml necessary to the optimiser
    def attach_ml(lcs, mltype):
        if mltype == "none":  # I do nothing if there is no microlensing to attach.
            # Add a polynomial of degree 0 (i.e., no microlensing) to each light curve for magnitude shifts
            for lcml in lcs:
                polyml.addtolc(lcml, nparams=1, autoseasonsgap=60_000.0)

        # spline microlensing
        elif mltype == "spline":
            if hyperparameters_ml is None:
                raise ValueError(
                    "For 'spline' microlensing, hyperparameters_ml must be provided"
                )

            mlknotstep = hyperparameters_ml.get("knotstep_ml", 30.0)
            for lcml in lcs:
                mlbokeps_ad = mlknotstep / 3.0  # maybe change this
                splml.addtolc(lcml, knotstep=mlknotstep, bokeps=mlbokeps_ad)

        # polynomial microlensing
        elif mltype == "poly":
            if hyperparameters_ml is None:
                raise ValueError(
                    "For 'poly' microlensing, hyperparameters_ml must be provided"
                )

            nparams = hyperparameters_ml.get("nparams", 1)
            autoseasonsgap = hyperparameters_ml.get("autoseasongap", 60.0)
            for ind, lcml in enumerate(lcs):
                polyml.addtolc(lcml, nparams=nparams, autoseasonsgap=autoseasonsgap)

        else:
            raise ValueError("mltype must be one of 'none', 'poly', or 'spline'")

    # Define the optimiser (dichotomy)
    dic_opt = optimiser.DicOptimiser(
        lcs,
        fit_vector,
        spline,
        attach_ml,
        mltype,
        knotstep=knotstep,
        savedirectory=optim_directory,
        recompute_spline=True,
        max_core=config["max_core"],
        n_curve_stat=config["n_curve_stat"],
        shotnoise=None,
        tweakml_type="PS_from_residuals",
        tweakml_name="PS",
        display=False,
        verbose=False,
        correction_PS_residuals=True,
        max_iter=config["max_iter"],
        tolerance=tolerance,
        theta_init=None,
    )

    _ = dic_opt.optimise()
    dic_opt.analyse_plot_results()
    _, B_best = dic_opt.get_best_param()
    A = dic_opt.A_correction
    dic_opt.reset_report()
    dic_opt.report()

    if dic_opt.success:
        print(
            f"Optimisation successully completed (tolerance = {tolerance} sigma). Best parameters: A = {A}, B = {B_best}"
        )
    else:
        print(
            f"Optimisation failed (tolerance = {tolerance} sigma). Best parameters: A = {A}, B = {B_best}. Best parameters were kept but be careful."
        )

    # Declare the functions obtained from the optimisation
    tweak_ml_list = []
    for k in range(len(lcs)):
        tweak_ml_list.append(
            lambda lcs, spline: twk.tweakml_PS(
                lcs,
                spline,
                B_best[k][0],
                f_min=1 / 300.0,
                psplot=False,
                verbose=False,
                interpolation="linear",
                A_correction=A[k],
            )
        )

    return tweak_ml_list
