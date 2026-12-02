# %%
import IPython

ipython = IPython.get_ipython()

if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")


from astroquery.mast import Observations

# %%
# Program IDs reported in Kelly et al 2023
prop_ids = ["12068", "13504", "13459", "13790", "14041", "14199", "14528", "14872"]

obs = Observations.query_criteria(
    obs_collection="HST", proposal_id=prop_ids, instrument_name="WFC3/IR"
)
print(len(obs), "observations found for program IDs", prop_ids)

# %%
products = Observations.get_product_list(obs)

# %%
# Calibrated, non-drizzled exposures
flt = Observations.filter_products(
    products, productType="SCIENCE", productSubGroupDescription="FLT"
)

# Drizzled combined images
drz = Observations.filter_products(
    products, productType="SCIENCE", productSubGroupDescription="DRZ"
)

# %%
# Check the size of files
# Non-drizzled
print("Non-drizzled data", flt["size"].sum() / 1e9, "Gb")

# Drizzled
print("Drizzled data", drz["size"].sum() / 1e9, "Gb")

# %%
Observations.download_products(flt, download_dir="data", mrp_only=False)
# %%
