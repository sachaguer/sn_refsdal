"""
Script to plot the results of the mock data analysis.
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
import pycs3.gen.stat as stat
import pycs3.gen.util as util
import pycs3.sim.plot as sim_plot

# Import standard libraries
# Import PyCS3
import pycs3.sim.run as sim_run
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
        "plot_mock_results", workdir="../", wildcards={"version": "fiducial"}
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
version = params.version  # type: ignore
path_config_version = config["config_version"]

with open(path_config_version, "r") as f:
    config_version = yaml.safe_load(f)

filters = config_version[version]["filters"]
results_dir = config["results_dir"]

simresults_internal = {}

for i, filter_name in enumerate(filters):
    simresults_internal[filter_name] = sim_run.collect(
        directory=results_dir + f"/{version}/sims_internal_{filter_name}_opt_spl",
        name=f"{filter_name} internal",
        plotcolour=f"C{i}",
    )


# %%
sim_plot.hists(
    [simresults_internal[filter_name] for filter_name in filters],
    r=params.time_delay_range,  # type: ignore
    nbins=params.nbins,  # type: ignore
    showqs=False,
    dataout=True,
    usemedian=True,
    outdir=results_dir + f"/plots/{version}/",
    filename=results_dir + f"/plots/{version}/mock_internal_results_histogram.pdf",
)

# %%
# Now plot the results from the external uncertainty estimation
simresults_external = {}

for i, filter_name in enumerate(filters):
    simresults_external[filter_name] = sim_run.collect(
        directory=results_dir + f"/{version}/sims_external_{filter_name}_opt_spl",
        name=f"{filter_name} external",
        plotcolour=f"C{i}",
    )


# %%
sim_plot.hists(
    [simresults_external[filter_name] for filter_name in filters],
    r=50,  # type: ignore
    nbins=params.nbins,  # type: ignore
    showqs=False,
    dataout=True,
    usemedian=True,
    outdir=results_dir + f"/plots/{version}",
    filename=results_dir + f"/plots/{version}/mock_external_results_histogram.pdf",
)

# %%
# Plot the resulting errors for the external uncertainty estimation
# TODO: rewrite a function to do this plot so it is more readable
sim_plot.measvstrue(
    [simresults_external[filter_name] for filter_name in filters],
    errorrange=25.0,
    r=15.0,
    nbins=1,
    binclip=True,
    binclipr=50.0,
    plotpoints=True,
    dataout=True,
    outdir=results_dir + f"/plots/{version}",
    filename=results_dir + f"/plots/{version}/mock_external_results_measvstrue.pdf",
)

# %%
# Plot the match between the real residuals and the simulated ones for each filter.
for i, filter_name in enumerate(filters):
    # Load the light curve and spline used for the simulation
    lcs, spline = util.readpickle(
        results_dir + f"/{version}/model/adapted_fit_polyml_{filter_name}.pkl"
    )

    stats = stat.anaoptdrawn(
        lcs,
        spline,
        simset=f"external_{filter_name}",
        optset="spl",
        showplot=False,
        nplots=1,
        directory=results_dir + f"/{version}/",
        r=1.0,
        plotpath=results_dir + f"/plots/{version}",
        id=filter_name,
    )

# %%
