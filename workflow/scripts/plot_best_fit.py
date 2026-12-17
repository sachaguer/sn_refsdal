"""
Plot the lightcurves obtained from the best-fit.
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

# PyCS3 imports
import pycs3.gen.util as util
import seaborn as sns
import yaml

# sn_refsdal imports
from sn_refsdal.lightcurve.plots import plot_lightcurve, plot_residuals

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
        "plot_best_fit", workdir="../", wildcards={"version": "fiducial"}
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
# Extract the filters from the config
version = snakemake.wildcards.version  # type: ignore

path_config_version = config["config_version"]

with open(path_config_version, "r") as f:
    config_version = yaml.safe_load(f)[version]

filters = config_version["filters"]

lcs = {}
splines = {}
for i, filter in enumerate(filters):
    # Load the lightcurve and spline data for the current filter
    _lcs, _spline = util.readpickle(snakemake.input[i])
    lcs[filter] = _lcs
    splines[filter] = _spline
    logging.info(f"Loaded data for filter {filter}")

# %%
version = snakemake.wildcards.version  # type: ignore
# Generate the output directory if it doesn't exist
os.makedirs(config["results_dir"] + f"/plots/{version}", exist_ok=True)

# %%
output_path_lightcurve = snakemake.output.best_fit

plot_lightcurve(
    lcs=lcs,
    filters=filters,
    splines=splines,
    plot_flux=True,
    recentre_on_peak=True,
    show=True,
    close=True,
    savefig=output_path_lightcurve,
)
# %%
output_path_residuals = snakemake.output.residuals

plot_residuals(
    lcs=lcs,
    filters=filters,
    splines=splines,
    recentre_on_peak=True,
    normalise=True,
    annotation_gap=0.15,
    show=True,
    close=True,
    savefig=output_path_residuals,
)

# %%
