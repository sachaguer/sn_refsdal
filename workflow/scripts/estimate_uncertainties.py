"""
Script to generate the mocks used to assess uncertainties on the time-delay measurement.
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
# Import PyCS3
import pycs3.gen.util as util
import seaborn as sns

# Import sn_refsdal
from sn_refsdal.lightcurve.fit import (
    estimate_external_uncertainty,
    estimate_internal_uncertainty,
)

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
        "estimate_uncertainties",
        workdir="../",
        wildcards={"version": "fiducial", "filter": "F125W"},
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
    force=True,
)

logging.info("Starting script: %s", __file__)

# %%
logging.info("Run for filter: %s", snakemake.wildcards.filter)  # type: ignore
path_input = snakemake.input[0]
version = snakemake.wildcards.version  # type: ignore
output_path = config["results_dir"] + f"/{version}/"

lcs, spline = util.readpickle(path_input)

# %%
# First get the internal uncertainty
logging.info("Estimating internal uncertainty")

kwargs_optim = {
    "nit": params.nit,  # type: ignore
    "knotstep": params.knotstep,  # type: ignore
    "microlensing": params.microlensing,  # type: ignore
    "hyperparameters_ml": params.hyperparameters_ml,  # type: ignore
    "tolerance": params.tolerance,  # type: ignore
}

success_dict = estimate_internal_uncertainty(
    lcs,
    n_copies=params.n_copies,  # type: ignore
    n_pkl_files=params.n_pkl_files,  # type: ignore
    output_path=output_path,
    mock_id=snakemake.wildcards.filter,  # type: ignore
    kwargs_optim=kwargs_optim,
    tsrand=10,
)

# %%
# Report on the result
logging.info("Internal uncertainty estimation completed")
logging.info(
    "Success status of each fit for the generated copies: %s", success_dict["success"]
)

if not success_dict["success"]:
    logging.warning("Some fits were not successful. Please check the logs for details.")
    logging.warning("Failed IDs: %s", success_dict["failed_id"])
    logging.warning("Error messages: %s", success_dict["error_list"])

if success_dict["success"]:
    # Create a .workdone file to indicate that the internal uncertainty estimation was successful
    workdone_path = snakemake.output.workdone_internal
    with open(workdone_path, "w") as f:
        f.write("Internal uncertainty estimation completed successfully.\n")

# %%
# Get the external uncertainty
logging.info("Estimating external uncertainty")

success_dict = estimate_external_uncertainty(
    lcs,
    spline,
    n_copies=params.n_copies,  # type: ignore
    n_pkl_files=params.n_pkl_files,  # type: ignore
    output_path=output_path,
    mock_id=snakemake.wildcards.filter,  # type: ignore
    optim_directory=output_path + f"/optim_{snakemake.wildcards.filter}/",  # type: ignore
    model_directory="model",
    kwargs_optim=kwargs_optim,
    tsrand=10,
)

# %%
logging.info(
    "External uncertainty estimation completed. Success status of each fit for the generated copies: %s",
    success_dict["success"],
)

if not success_dict["success"]:
    logging.warning("Some fits were not successful. Please check the logs for details.")
    logging.warning("Failed IDs: %s", success_dict["failed_id"])
    logging.warning("Error messages: %s", success_dict["error_list"])

if success_dict["success"]:
    # Create a .workdone file to indicate that the external uncertainty estimation was successful
    workdone_path = snakemake.output.workdone_external
    with open(workdone_path, "w") as f:
        f.write("External uncertainty estimation completed successfully.\n")
# %%
