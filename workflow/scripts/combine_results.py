"""
Combines the results using the mock light curves to estimate the uncertainties on the time delays and magnifications.
Author: Sacha Guerrini
"""

# %%
# if interactive
import logging
import os
import sys
from pathlib import Path

# Import plotting libraries
import matplotlib.pyplot as plt

# Import standard libraries
import numpy as np

# Import PyCS3
import pycs3.tdcomb.comb as comb
import pycs3.tdcomb.plot as comb_plot
import seaborn as sns
import yaml

# Import sn_refsdal


# %%
try:
    from IPython import get_ipython

    ipython = get_ipython()
except Exception:
    ipython = None

# enable autoreload for interactive session
if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")
else:
    # Force unbuffered stdout and stderr
    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
    sys.stderr = os.fdopen(sys.stderr.fileno(), "w", buffering=1)

if ipython is not None:
    ipython.run_line_magic("matplotlib", "inline")

    os.chdir(os.path.abspath("../"))
    from snakemake_helpers import snakemake_interactive

    snakemake = snakemake_interactive(
        "combine_results", workdir="../", wildcards={}
    )  # Add the name of the considered rule
else:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from snakemake.script import Snakemake

        snakemake: Snakemake

params = snakemake.params
config = snakemake.config

# Load matplotlib plot style
plt.style.use(config["plot_style"])

# Load seaborn color palette
sns.set_palette(config["sns_color_palette"])

# Ensure log directory exists
logfile = snakemake.log[0]
Path(logfile).parent.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)],
)

logging.info("Starting script: %s", __file__)

# %%
# Create the group list to combine the results
versions = config["versions"]
path_config_version = config["config_version"]

with open(path_config_version, "r") as f:
    config_version = yaml.safe_load(f)

results_dir = config["results_dir"]

# %%
filters_combined = []

testmode = False
nbins = 5000

# Check if the versions have the same number of objects
n_objects_list = [len(config_version[version]["objects"]) for version in versions]

if len(set(n_objects_list)) != 1:
    raise ValueError(
        "The versions have different number of objects. Please ensure that all versions have the same number of objects."
    )

n_objects = n_objects_list[0]
n_delays = n_objects * (n_objects - 1) // 2

binslist = [np.linspace(-500, 500, nbins) for _ in range(n_delays)]

# Iterate on the version to combine the different filters estimate
for version in versions:
    logging.info("Combining the results for version %s", version)

    filters = config_version[version]["filters"]
    logging.info("Filters to combine: %s", filters)

    objects = config_version[version]["objects"]

    group_list = [
        comb.getresults(
            comb.CScontainer(
                filter_name,
                result_file_delays=os.path.join(
                    results_dir,
                    f"plots/{version}/sims_internal_{filter_name}_opt_spl_delays.pkl",
                ),
                result_file_errorbars=os.path.join(
                    results_dir,
                    f"plots/{version}/sims_external_{filter_name}_opt_spl_errorbars.pkl",
                ),
                colour=f"C{i}",
            )
        )
        for i, filter_name in enumerate(filters)
    ]

    for g, group in enumerate(group_list):
        logging.info("Computing the results for filter %s", filters[g])
        group.binslist = binslist
        group.linearize(testmode=testmode)

    # Combine the results from the different filters
    combined = comb.combine_estimates(group_list, sigmathresh=0.0, testmode=testmode)
    combined.binslist = binslist
    combined.linearize(testmode=testmode)
    combined.name = f"{version} (Marginalisation)"
    combined.plotcolor = "C3"  # type: ignore

    mult = comb.mult_estimates(group_list)
    mult.name = f"{version} (Multiplication)"
    mult.plotcolor = "C4"  # type: ignore

    comb_plot.delayplot(
        group_list + [combined] + [mult],
        rplot=10,
        refgroup=group_list[0],
        hidedetails=True,
        showbias=False,
        showran=False,
        showlegend=True,
        figsize=(15, 10),
        horizontaldisplay=False,
        legendfromrefgroup=False,
        auto_radius=True,
        tick_step_auto=True,
        autoobj=objects,
        filename=results_dir + f"/plots/{version}/time_delay_whisker_plot.pdf",
    )
    logging.info(
        "Combined results for version %s saved to %s",
        version,
        results_dir + f"/plots/{version}/time_delay_whisker_plot.pdf",
    )
    filters_combined.append(combined)

# %%
# Combine the results from the different versions
combined_versions = comb.combine_estimates(
    filters_combined, sigmathresh=0.0, testmode=testmode
)
combined_versions.binslist = binslist
combined_versions.linearize(testmode=testmode)
combined_versions.name = "Combined (Marginalisation)"
combined_versions.plotcolor = "black"  # type: ignore

# %%
for i, (ver, combi) in enumerate(zip(versions, filters_combined)):
    combi.name = ver
    combi.plotcolor = f"C{i}"

comb_plot.delayplot(
    filters_combined + [combined_versions],
    rplot=10,
    refgroup=combined_versions,
    hidedetails=True,
    showbias=False,
    showran=False,
    showlegend=True,
    figsize=(15, 10),
    horizontaldisplay=False,
    legendfromrefgroup=False,
    auto_radius=True,
    tick_step_auto=True,
    autoobj=objects,
    filename=results_dir + "/plots/time_delay_whisker_plot.pdf",
)
# %%
