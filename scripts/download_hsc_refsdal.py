"""
Script to download HST data given some program IDs.

Help:
    python download_hsc_refsdal.py --help
Usage:
    python download_hsc_refsdal.py \
        --output_dir <output_dir> \
        --program_ids <program_ids> \
        --data-type <data_type> \
        --instrument_name <instrument_name>

Default saves the results in the `data` directory and downloads the FLT (calibrated, non drizzled) data for the specified program IDs and instrument name of Kelly et al. 2023.
"""

# %%
import IPython

ipython = IPython.get_ipython()

if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")

import argparse as argp

from astroquery.mast import Observations


# %%
def download_hst(program_ids, data_type, instrument_name, output_dir):
    """
    Download HST data for given program IDs.

    :param program_ids: List of HST program IDs to download data for.
    :param data_type: Type of HST data to download: FLT (calibrated, non drizzled) or DRZ (drizzled combined images).
    :param instrument_name: Instrument name to filter the observations.
    """
    obs = Observations.query_criteria(
        obs_collection="HST", proposal_id=program_ids, instrument_name=instrument_name
    )
    print(len(obs), "observations found for program IDs", program_ids)

    products = Observations.get_product_list(obs)

    if data_type == "FLT":
        filtered_products = Observations.filter_products(
            products, productType="SCIENCE", productSubGroupDescription="FLT"
        )
    elif data_type == "DRZ":
        filtered_products = Observations.filter_products(
            products, productType="SCIENCE", productSubGroupDescription="DRZ"
        )
    else:
        raise ValueError("Invalid data type. Choose 'FLT' or 'DRZ'.")

    print(f"{data_type} data size:", filtered_products["size"].sum() / 1e9, "Gb")

    Observations.download_products(
        filtered_products, download_dir=output_dir, mrp_only=False
    )

    print(
        f"Downloaded {len(filtered_products)} {data_type} files for program IDs {program_ids}."
    )
    print("Files saved in ")


def main():
    parser = argp.ArgumentParser(description="Download HST data for given program IDs.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Directory to save the downloaded data.",
    )
    parser.add_argument(
        "--program_ids",
        type=str,
        nargs="+",
        default=[
            "12068",
            "13504",
            "13459",
            "13790",
            "14041",
            "14199",
            "14528",
            "14872",
        ],
        help="List of HST program IDs to download data for.",
    )
    parser.add_argument(
        "--data-type",
        type=str,
        default="FLT",
        choices=["FLT", "DRZ"],
        help="Type of HST data to download: FLT (calibrated, non drizzled) or DRZ (drizzled combined images).",
    )
    parser.add_argument(
        "--instrument_name",
        type=str,
        default="WFC3/IR",
        help="Instrument name to filter the observations.",
    )

    args = parser.parse_args()
    print("Downloading HST data for program IDs:", args.program_ids)
    print("Data type:", args.data_type)
    print("Instrument name:", args.instrument_name)

    download_hst(
        args.program_ids, args.data_type, args.instrument_name, args.output_dir
    )


if __name__ == "__main__":
    main()
