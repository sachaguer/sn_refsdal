"""
Scripts to download, format, and save light curve data of SN Refsdal.
It also contains functions to load the data into `PyCS3` light curve objects.
"""

from typing import Optional

import numpy as np
import pandas as pd
import pycs3.gen.lc_func as lc_func

from sn_refsdal.lightcurve.utils import flux_to_mag

TABLE_COLUMNS = {
    "object": "Obj",
    "filter": "Filt",
    "MJD": "MJD",
    "flux": "Flux",
    "flux_error": "e_Flux",
}

ZERO_POINT = 2.5 * np.log10(
    3631.0e6
)  # AB magnitude zero point in microJy (matching units in Kelly et al. 2023)


def load_lc_to_pycs(
    object: str,
    filter: str,
    table: pd.DataFrame,
    properties: Optional[dict] = None,
    verbose: bool = False,
    table_columns: dict = TABLE_COLUMNS,
    start_date: Optional[float] = None,
    end_date: Optional[float] = None,
):
    """
    Load light curve data into PyCS3 light curve objects.

    Parameters
    ----------
    object : str
        Name of the object to load.
    filter : str
        Filter name to load.
    table : pd.DataFrame
        DataFrame containing the light curve data.
    properties : dict, optional
        Additional properties to set for the light curve objects. Default is None.
    verbose : bool, optional
        If True, print information about the loading process. Default is False.
    table_columns : dict, optional
        Mapping of column names in the DataFrame to expected names. Default is TABLE_COLUMNS matching Kelly et al. 2023.
    start_date : float, optional
        Start date for filtering the light curve data. Default is None, in which case no filtering is applied.
    end_date : float, optional
        End date for filtering the light curve data. Default is None, in which case no filtering is applied.
    Returns
    -------
    PyCS3 light curve objects
        Loaded light curve objects.
    """
    # Load the column names
    column_object, column_filter, column_mjd, column_flux, column_flux_error = (
        table_columns[key] for key in ("object", "filter", "MJD", "flux", "flux_error")
    )

    # Select the dates within [start_date, end_date]
    date_mask = np.ones(len(table), dtype=bool)
    if start_date is not None:
        date_mask &= table[column_mjd] >= start_date
    if end_date is not None:
        date_mask &= table[column_mjd] <= end_date

    selection = (
        (table[column_object] == object)  # Select the object
        & (table[column_filter] == filter)  # Select the filter
        & (date_mask)  # Select the date range
        & (np.isfinite(table[column_flux]))  # Select finite flux values
        & (np.isfinite(table[column_flux_error]))  # Select finite flux error values
        & (table[column_flux] > 0)  # Select positive flux values
    )

    mjd = table.loc[selection, column_mjd].values
    flux = table.loc[selection, column_flux].values
    flux_error = table.loc[selection, column_flux_error].values

    mag, magerr = flux_to_mag(flux, flux_error, zp=ZERO_POINT)

    # Run the PyCS3 light curve factory
    lc = lc_func.factory(
        mjd,
        mag,
        magerr,
        properties=properties,
        verbose=verbose,
        telescopename=f"HST-{filter}",
        object=object,
    )

    return lc


def load_lcs_to_pycs(
    objects: list[str],
    filter: str,
    table: pd.DataFrame,
    properties: Optional[dict] = None,
    verbose: bool = False,
    table_columns: dict = TABLE_COLUMNS,
    start_dates: Optional[list[float]] = None,
    end_dates: Optional[list[float]] = None,
):
    """
    Load multiple light curve data into PyCS3 light curve objects.

    Parameters
    ----------
    objects : list of str
        List of object names to load.
    filters : list of str
        List of filter names to load.
    table : pd.DataFrame
        DataFrame containing the light curve data.
    properties : dict, optional
        Additional properties to set for the light curve objects. Default is None.
    verbose : bool, optional
        If True, print information about the loading process. Default is False.
    table_columns : dict, optional
        Mapping of column names in the DataFrame to expected names. Default is TABLE_COLUMNS matching Kelly et al. 2023.
    start_dates : list of float, optional
        List of start dates for filtering the light curve data for each object. Default is None, in which case no filtering is applied.
    end_dates : list of float, optional
        List of end dates for filtering the light curve data for each object. Default is None, in which case no filtering is applied.

    Returns
    -------
    list of PyCS3 light curve objects
        Loaded light curve objects.
    """
    lcs = [
        load_lc_to_pycs(
            object=obj,
            filter=filter,
            table=table,
            properties=properties,
            verbose=verbose,
            table_columns=table_columns,
            start_date=start_dates[i] if start_dates is not None else None,
            end_date=end_dates[i] if end_dates is not None else None,
        )
        for i, obj in enumerate(objects)
    ]
    return lcs
