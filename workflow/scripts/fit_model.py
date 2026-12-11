"""
This script is used to fit a model to the light curve of SN Refsdal given some input parameters.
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
import pyarrow.parquet as pq

# PyCS3 imports
import pycs3.gen.util as util
import seaborn as sns

# sn_refsdal imports
from sn_refsdal.lightcurve.data import load_lcs_to_pycs
from sn_refsdal.lightcurve.fit import fit_spline
from sn_refsdal.lightcurve.utils import get_relative_magnifications, get_time_delays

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
        "fit_model", workdir="../", wildcards={"version": "fiducial", "filter": "F125W"}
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
light_curve_path = snakemake.input
table = pq.read_table(light_curve_path).to_pandas()

objects = list(table["Obj"].unique())
start_date_cross = config["start_date_cross"]
start_date_sx = config["start_date_sx"]

start_dates = [start_date_cross] * (len(objects) - 1) + [start_date_sx]

lcs = load_lcs_to_pycs(
    objects,
    filter=snakemake.wildcards.filter,  # type: ignore
    table=table,
    verbose=True,
    start_date=start_dates,
)

# %%
# Apply an initial timeshift to the SX light curve
timeshift = config["SX_initial_timeshift"]
lc_sx = lcs[objects.index("SX")]
lc_sx.shifttime(timeshift)

# Fit the lightcurve
spline = fit_spline(
    lcs,
    nit=params.nit,  # type: ignore
    knotstep_rough=params.knotstep_rough,  # type: ignore
    knotstep_fine=params.knotstep_fine,  # type: ignore
    microlensing=params.microlensing,  # type: ignore
    hyperparameters_ml=params.hyperparameters_ml,  # type: ignore
    verbose=True,
)


# %%
# Save the fitted spline to a file
output_path = snakemake.output.fit_result
version = snakemake.wildcards.version  # type: ignore

os.makedirs(config["results_dir"] + f"/{version}/model", exist_ok=True)
util.writepickle([lcs, spline], output_path)

# %%
# Save the obtained delays and magnifications to a file
output_timedelays_path = snakemake.output.timedelays
output_magnifications_path = snakemake.output.magnifications

timedelays = get_time_delays(lcs, lcs[objects.index("S1")])
magnifications = get_relative_magnifications(lcs, lcs[objects.index("S1")])

S1_index = objects.index("S1")
with open(output_timedelays_path, "w") as f:
    for i, delay in enumerate(timedelays):
        f.write(f"{objects[S1_index]}{objects[i]}: {delay}\n")

with open(output_magnifications_path, "w") as f:
    for i, mag in enumerate(magnifications):
        f.write(f"{objects[S1_index]}{objects[i]}: {mag}\n")

# %%
