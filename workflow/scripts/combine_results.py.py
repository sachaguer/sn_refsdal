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
filters = config["filters"]
objects = config["objects"]
results_dir = config["results_dir"]

group_list = [
    comb.getresults(
        comb.CScontainer(
            filter_name,
            result_file_delays=os.path.join(
                results_dir, f"plots/sims_internal_{filter_name}_opt_spl_delays.pkl"
            ),
            result_file_errorbars=os.path.join(
                results_dir, f"plots/sims_external_{filter_name}_opt_spl_errorbars.pkl"
            ),
            colour=f"C{i}",
        )
    )
    for i, filter_name in enumerate(filters)
]

# %%
testmode = False
nbins = 5000
n_objects = len(config["objects"])
n_delays = n_objects * (n_objects - 1) // 2

binslist = [np.linspace(-500, 500, nbins) for _ in range(n_delays)]
for g, group in enumerate(group_list):
    logging.info("Computing the results for filter %s", filters[g])
    group.binslist = binslist
    group.linearize(testmode=testmode)

# %%
comb_plot.delayplot(
    group_list,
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
)

# %%
# Combine the results from the different filters
combined = comb.combine_estimates(group_list, sigmathresh=0.0, testmode=testmode)
combined.linearize(testmode=testmode)
combined.name = "Combined (Marginalisation)"
combined.plotcolor = "C3"  # type: ignore

comb_plot.delayplot(
    group_list + [combined],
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
)

# %%
mult = comb.mult_estimates(group_list)
mult.name = "Combined (Multiplication)"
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
    filename=results_dir + "/plots/time_delay_whisker_plot.pdf",
)
# %%
