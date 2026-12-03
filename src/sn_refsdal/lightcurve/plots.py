"""
Functions to produce plots of the time-delay measurement results
Author: Sacha Guerrini
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from sn_refsdal.lightcurve.data import ZERO_POINT
from sn_refsdal.lightcurve.utils import mag_to_flux


def add_text_avoiding_data(ax, text, x, y, yerr=None, gap=0.05):
    """Place a top-right annotation, adding y-axis headroom if data overlaps."""
    if not np.isfinite(gap) or gap < 0 or gap >= 1:
        raise ValueError("gap must be finite and between 0 and 1.")

    annotation = ax.text(
        0.98,
        0.98,
        text,
        transform=ax.transAxes,
        horizontalalignment="right",
        verticalalignment="top",
    )
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    text_bbox = annotation.get_window_extent(renderer)
    axes_bbox = ax.get_window_extent(renderer)

    x_values, y_values = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    )
    if yerr is None:
        y_errors = np.zeros_like(y_values)
    else:
        y_errors = np.broadcast_to(np.asarray(yerr, dtype=float), y_values.shape)

    point_x = ax.transData.transform(np.column_stack((x_values, y_values)))[:, 0]
    points_under_text = (
        np.isfinite(point_x)
        & (point_x >= text_bbox.x0 - 6)
        & (point_x <= text_bbox.x1 + 6)
    )
    if np.any(points_under_text):
        highest_point = np.max(
            y_values[points_under_text] + np.abs(y_errors[points_under_text])
        )
        y_lower, y_upper = ax.get_ylim()
        target_fraction = (text_bbox.y0 - axes_bbox.y0) / axes_bbox.height - gap
        if highest_point > y_lower:
            if target_fraction <= 0:
                raise ValueError(
                    "gap is too large to fit the annotation above the data."
                )
            required_upper = y_lower + (highest_point - y_lower) / target_fraction
            if required_upper > y_upper:
                ax.set_ylim(y_lower, required_upper)

    return annotation


def plot_lightcurve(
    lcs: dict,
    filters: list[str],
    splines: Optional[dict] = None,
    plot_flux: bool = False,
    recentre_on_peak: bool = True,
    show: bool = True,
    close: bool = True,
    savefig: Optional[str] = None,
):
    """
    Produce a plot of the lightcurves and optionally the best fit obtained.

    Parameters
    ----------
    lcs : dict
        Dictionnary relating filters to their measured light curves.
    filters : list of str
        List of the filters for which to plot the lightcurves.
    splines : Optional[dict]
        Models for the intrinsic light curve for each filter. If None, no model is plotted.
    plot_flux : bool
        If True, the lightcurves are plotted in flux units instead of magnitudes.
    recentre_on_peak : bool
        If True, the lightcurves are recentred on the peak of the lightcurve.
    show : bool
        If True, the plot is displayed.
    close : bool
        If True, the plot is closed after being displayed or saved.
    savefig : Optional[str]
        If provided, the plot is saved to the specified file path.
    """
    fig, axs = plt.subplots(
        nrows=len(filters),
        ncols=1,
        figsize=(12, 5 * len(filters)),
        sharex=True,
    )

    # Collect quantities to plot
    image_times = {filter: [lc.getjds() for lc in lcs[filter]] for filter in filters}
    image_y = {filter: [lc.getmags() for lc in lcs[filter]] for filter in filters}
    image_yerr = {filter: [lc.getmagerrs() for lc in lcs[filter]] for filter in filters}

    # Convert to flux if requested
    if plot_flux:
        for filter in filters:
            for i in range(len(image_y[filter])):
                image_y[filter][i], image_yerr[filter][i] = mag_to_flux(
                    image_y[filter][i],
                    image_yerr[filter][i],
                    zp=ZERO_POINT,
                )

    # Get the limit for the x-axis (time) based on the lightcurve data
    min_jds = min(
        min([min(times) for times in image_times[filter]] for filter in filters)
    )
    max_jds = max(
        max([max(times) for times in image_times[filter]] for filter in filters)
    )
    model_jds = np.linspace(min_jds, max_jds, 1000)

    # Compute the model magnitudes or fluxes if splines are provided
    if splines is not None:
        model_y = {filter: splines[filter].eval(model_jds) for filter in filters}

        # Convert model to flux if requested
        if plot_flux:
            for filter in filters:
                model_y[filter], _ = mag_to_flux(
                    model_y[filter],
                    np.zeros_like(model_y[filter]),
                    zp=ZERO_POINT,
                )

    # Recentre the lightcurves on the peak if requested
    peak_jds = {filter: 0.0 for filter in filters}
    if recentre_on_peak:
        if splines is None:
            raise ValueError("Cannot recentre on peak without splines provided.")

        for filter in filters:
            if plot_flux:
                peak_jds.update({filter: model_jds[np.argmax(model_y[filter])]})
            else:
                peak_jds.update({filter: model_jds[np.argmin(model_y[filter])]})

    # Plot the lightcurves and models
    for i, filter in enumerate(filters):
        print(filter)
        ax = axs[i] if len(filters) > 1 else axs
        lcs_ = lcs[filter]

        # Plot the lightcurve data points
        for j in range(len(image_times[filter])):
            ax.errorbar(
                image_times[filter][j] - peak_jds[filter],
                image_y[filter][j],
                yerr=image_yerr[filter][j],
                fmt="o",
                label=f"Image {lcs_[j].object}",
                alpha=0.7,
                capsize=3,
            )

        # Plot the model if provided
        if splines is not None:
            ax.plot(
                model_jds - peak_jds[filter],
                model_y[filter],
                label="Best Fit",
                color="black",
                linewidth=2,
            )

        ylabel = r"Flux ($\mu$Jy)" if plot_flux else "Magnitude"
        ax.set_ylabel(ylabel)
        ax.text(
            0.02,
            0.95,
            f"Filter: {filter}",
            transform=ax.transAxes,
            verticalalignment="top",
        )

        if i == len(filters) - 1:
            xlabel = (
                "Time relative to peak (days)"
                if recentre_on_peak
                else "Time (Julian days)"
            )
            ax.set_xlabel(xlabel)

            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=3, frameon=False
            )

    if savefig is not None:
        plt.savefig(savefig, bbox_inches="tight")
    if show:
        plt.show()
    if close:
        plt.close()


def plot_residuals(
    lcs: dict,
    filters: list[str],
    splines: dict,
    recentre_on_peak: bool = True,
    normalise: bool = True,
    show: bool = True,
    close: bool = True,
    savefig: Optional[str] = None,
    annotation_gap: float = 0.05,
):
    """
    Produce a plot of the residuals between the lightcurves and the best fit obtained.

    Parameters
    ----------
    lcs : dict
        Dictionnary relating filters to their measured light curves.
    filters : list of str
        List of the filters for which to plot the lightcurves.
    splines : dict
        Models for the intrinsic light curve for each filter.
    recentre_on_peak : bool
        If True, the lightcurves are recentred on the peak of the lightcurve.
    normalise : bool
        If True, the residuals are normalised by the error bars.
    annotation_gap : float
        Minimum vertical gap between overlapping data and the annotation, as a
        fraction of the axes height. Must be between 0 and 1.
    show : bool
        If True, the plot is displayed.
    close : bool
        If True, the plot is closed after being displayed or saved.
    savefig : Optional[str]
        If provided, the plot is saved to the specified file path.
    """

    n_objects = len(lcs[filters[0]])
    objects = [lc.object for lc in lcs[filters[0]]]

    fig, axs = plt.subplots(
        nrows=n_objects,
        ncols=len(filters),
        figsize=(12, 5 * len(filters)),
        sharex=True,
    )

    # Collect quantities to plot
    image_times = {filter: [lc.getjds() for lc in lcs[filter]] for filter in filters}

    # Get the limit for the x-axis (time) based on the lightcurve data
    min_jds = min(
        min([min(times) for times in image_times[filter]] for filter in filters)
    )
    max_jds = max(
        max([max(times) for times in image_times[filter]] for filter in filters)
    )
    model_jds = np.linspace(min_jds, max_jds, 1000)

    model_y = {filter: splines[filter].eval(model_jds) for filter in filters}

    # Recentre the lightcurves on the peak if requested
    peak_jds = {filter: 0.0 for filter in filters}
    if recentre_on_peak:
        for filter in filters:
            peak_jds.update({filter: model_jds[np.argmin(model_y[filter])]})

    # Get the quantities to plot: residuals and their errors
    plot_y = {
        filter: [lc.getmags() - splines[filter].eval(lc.getjds()) for lc in lcs[filter]]
        for filter in filters
    }
    plot_yerr = {filter: [lc.getmagerrs() for lc in lcs[filter]] for filter in filters}

    # Normalize the residuals by the error bars if requested
    if normalise:
        for filter in filters:
            for j in range(len(plot_y[filter])):
                plot_y[filter][j] /= plot_yerr[filter][j]
            for j in range(len(plot_yerr[filter])):
                plot_yerr[filter][j] /= plot_yerr[filter][j]

    # Plot the residuals
    for i, filter in enumerate(filters):
        chi2_total = 0.0
        for j in range(len(image_times[filter]) - 1, -1, -1):
            if n_objects == 1:
                ax = axs[i] if len(filters) > 1 else axs
            else:
                ax = axs[j, i] if len(filters) > 1 else axs[j]

            ax.errorbar(
                image_times[filter][j] - peak_jds[filter],
                plot_y[filter][j],
                yerr=plot_yerr[filter][j],
                fmt="o",
                label=f"Image {objects[j]}",
                alpha=0.7,
                capsize=3,
            )
            ax.axhline(0, color="k", linestyle="--")
            ax.minorticks_on()

            residuals = plot_y[filter][j] / plot_yerr[filter][j]
            chi2 = np.sum(residuals**2)
            chi2_total += chi2

            dof = len(residuals) - 1  # degrees of freedom
            pte = 1 - stats.chi2.cdf(chi2, dof)  # p-value
            add_text_avoiding_data(
                ax,
                rf"{lcs[filter][j].object}: $\chi^2$={chi2:.2f} / {dof}, PTE={pte:.3g}",
                image_times[filter][j] - peak_jds[filter],
                plot_y[filter][j],
                plot_yerr[filter][j],
                gap=annotation_gap,
            )

            ylabel = r"$\Delta m / \sigma_m$" if normalise else r"$\Delta m$"
            ax.set_ylabel(ylabel)

            if j == 0:
                ax.set_title(
                    rf"Filter {filter} - Total $\chi^2$={chi2_total:.2f} / {dof * n_objects}, PTE={1 - stats.chi2.cdf(chi2_total, dof * n_objects):.3g}"
                )

            if j == n_objects - 1:
                xlabel = (
                    "Time relative to peak (days)"
                    if recentre_on_peak
                    else "Time (Julian days)"
                )
                ax.set_xlabel(xlabel)

                if i == len(filters) - 1:
                    ax.legend(
                        loc="lower center",
                        bbox_to_anchor=(0.5, -0.5),
                        ncol=3,
                        frameon=False,
                    )

    if savefig is not None:
        plt.savefig(savefig, bbox_inches="tight")
    if show:
        plt.show()
    if close:
        plt.close()
