"""
Python scrip to download data relative to SN Refsdal reanalysis.

Requirements: numpy, pandas, astropy, matplotlib, astroquery

Help:
    python download_light_curve.py --help

Execution:
    python download_light_curve.py \
        --output_dir <output_dir> \
        --path_photometry <path_photometry>

Default saves the results in the `data` directory in the subdirectory `lightcurves` and downloads the photometry table from the ApJ website.
"""

# %%
import argparse
import os
import re
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# %%
# ----------------------------------------------
# Photometry Table
# ----------------------------------------------
PATH_PHOTOMETRY = "https://content.cld.iop.org/journals/0004-637X/948/2/93/revision1/apjac4ccbt3_mrt.txt"  # Link to the photometry table available on the ApJ website

_DASHES = re.compile(r"^-{10,}\s*$")
_COLDEF = re.compile(
    r"^\s*(\d+)\s*-\s*(\d+)\s+([AIF][\d.]*)\s+(\S+)\s+(\S+)\s*(.*?)\s*$"
)
_RANGE = re.compile(r"\[\s*([-+0-9.eE]+)\s*/\s*([-+0-9.eE]+)\s*\]")


# %%
def download_photometry_table(path=PATH_PHOTOMETRY, output_dir="data/lightcurves"):
    """
    Download the photometry table from the ApJ website and save it as a parquet file in the specified output directory.

    Parameters
    ----------
    path : str
        URL of the photometry table to download.
    output_dir : str
        Directory where the downloaded file will be saved.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Download the photometry table
    response = urllib.request.urlopen(path)
    data = response.read().decode("utf-8")

    # Save the raw text file
    raw_file_path = os.path.join(output_dir, "photometry_table.txt")
    with open(raw_file_path, "w") as f:
        f.write(data)

    print("Data downloaded successfully.")

    # Parse the table and convert to a pandas DataFrame
    df, meta = parse_table(data)

    # Validate the DataFrame against the metadata
    warnings = validate(df, meta)
    if warnings:
        print("Warnings during validation:")
        for warning in warnings:
            print(f" - {warning}")

    output_file = os.path.join(output_dir, "photometry_table.parquet")
    # Save the DataFrame as a parquet file
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_file)

    # Check one can reopen it
    df_reopened = pq.read_table(output_file).to_pandas()
    if not df.equals(df_reopened):
        print("Warning: The saved parquet file does not match the original DataFrame.")

    print(f"Photometry table downloaded and saved to {output_file}")


def parse_table(text):
    """
    Parse the AAS table text and return a pandas DataFrame.
    """
    lines = text.splitlines()

    # Extract the header
    title = next(
        (ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("Title:")), None
    )
    try:
        i_hdr = next(
            i
            for i, ln in enumerate(lines)
            if ln.strip().startswith("Bytes Format Units Label")
        )
    except StopIteration:
        raise ValueError(
            "No 'Bytes Format Units Label' header found: is this an MRT table?"
        )

    cols = []
    i = i_hdr + 1
    while i < len(lines) and not _DASHES.match(lines[i]):
        i += 1  # Skip the dashes line right after the header
    i += 1
    while i < len(lines) and not _DASHES.match(lines[i]):
        m = _COLDEF.match(lines[i])
        if m:
            start, end, fmt, unit, label, expl = m.groups()
            rng = _RANGE.search(expl)
            cols.append(
                dict(
                    start=int(start),
                    end=int(end),
                    fmt=fmt,
                    unit=None if unit == "---" else unit,
                    name=label,
                    description=expl,
                    range=(float(rng.group(1)), float(rng.group(2))) if rng else None,
                )
            )
        i += 1
    if not cols:
        raise ValueError("Could not read any columns definition from the header")

    # notes: everything between the end of the column definitions and the data block
    i_last_dash = max(k for k, ln in enumerate(lines) if _DASHES.match(ln))
    notes = " ".join(ln.strip() for ln in lines[i + 1 : i_last_dash] if ln.strip())

    # data block: every non-blank line after the last dashed line
    data = [ln for ln in lines[i_last_dash + 1 :] if ln.strip()]
    if not data:
        raise ValueError("No data rows found after the header")

    out = {}
    for c in cols:
        field = [ln[c["start"] - 1 : c["end"]].strip() for ln in data]

        if c["fmt"].startswith("A"):
            out[c["name"]] = field
        elif c["fmt"].startswith("I"):
            out[c["name"]] = np.array(field, dtype="int64")
        else:
            out[c["name"]] = np.array([float(x) for x in field], dtype="float64")

    # Create the dataframe
    df = pd.DataFrame(out)

    # Keep the order of first appearence for the strings identifiers
    for c in cols:
        if c["fmt"].startswith("A"):
            df[c["name"]] = pd.Categorical(
                df[c["name"]], categories=list(dict.fromkeys(df[c["name"]]))
            )

    meta = dict(
        title=title,
        notes=notes,
        columns={
            c["name"]: {k: c[k] for k in ("unit", "description", "range", "fmt")}
            for c in cols
        },
    )

    return df, meta


def validate(df, meta):
    """
    Compare the parsed data with the ranged advertised in the table header, return list of warnings.
    """
    warns = []
    for name, info in meta["columns"].items():
        rng = info["range"]
        if rng is None or name not in df or df[name].dtype.kind != "f":
            continue
        lo, hi = float(df[name].min()), float(df[name].max())

        # header ranges are rounded so allow for some tolerance
        tol = 0.02 * max(abs(rng[0]), abs(rng[1]), 1e-3)
        if lo < rng[0] - tol or hi > rng[1] > tol:
            warns.append(f"{name}: data range [{lo:4g}, {hi:4g}] vs header {list(rng)}")
    if df.isna().any().any():
        warns.append("NaNs present after parsing")
    return warns


# %%
# -----------------------------------------------
# Wrap the different downloads in one function
# -----------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Download SN Refsdal data for a reanalysis."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Directory to save the downloaded data.",
    )
    parser.add_argument(
        "--path_photometry",
        type=str,
        default=PATH_PHOTOMETRY,
        help="URL of the photometry table to download.",
    )

    args = parser.parse_args()
    print("Downloading SN Refsdal data...")

    print("Downloading photometry table...")
    download_photometry_table(
        path=args.path_photometry,
        output_dir=os.path.join(args.output_dir, "lightcurves"),
    )


# %%
if __name__ == "__main__":
    main()
