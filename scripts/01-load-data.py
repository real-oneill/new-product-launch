"""
Script 01 – Load base data into Databricks.

Run once to populate samaya_madhavan.new_product_schema with:
  - product_catalog          (50 existing products with embeddings)
  - monthly_actuals          (6-month sales history per product)
  - scale_modeling_features  (launch metadata + 6-month unit targets)

Usage:
    uv run python scripts/01-load-data.py
    # or: python scripts/01-load-data.py  (with databricks-connect in env)
"""
# %%
import pandas as pd
from databricks.connect import DatabricksSession
from pathlib import Path

# %%
spark = (
    DatabricksSession.builder.profile("DEFAULT").remote(serverless=True).getOrCreate()
)

CATALOG = "samaya_madhavan"
SCHEMA  = "new_product_schema"
data_path = Path(__file__).parent / "npf-data"

# %%
# 1. Product catalog
products_df = pd.read_csv(data_path / "Synthetic_Apparel___Footwear_Products__50_.csv")
(
    spark.createDataFrame(products_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.product_catalog")
)
print(f"✅ Loaded {len(products_df)} products → {CATALOG}.{SCHEMA}.product_catalog")

# %%
# 2. Monthly actuals (6-month sales history)
actuals_df = pd.read_csv(data_path / "actuals_monthly_6m_hist.csv")
(
    spark.createDataFrame(actuals_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.monthly_actuals")
)
print(f"✅ Loaded {len(actuals_df)} monthly actuals → {CATALOG}.{SCHEMA}.monthly_actuals")

# %%
# 3. Scale modeling features (launch week + 6m unit targets)
scale_df = pd.read_csv(data_path / "scale_modeling_from_monthlies.csv")
(
    spark.createDataFrame(scale_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.scale_modeling_features")
)
print(f"✅ Loaded {len(scale_df)} scale modeling records → {CATALOG}.{SCHEMA}.scale_modeling_features")

# %%
# Enable Change Data Feed on the product catalog for vector search sync
spark.sql(
    f"ALTER TABLE {CATALOG}.{SCHEMA}.product_catalog "
    f"SET TBLPROPERTIES (delta.enableChangeDataFeed = true)"
)
print(f"✅ Change Data Feed enabled on {CATALOG}.{SCHEMA}.product_catalog")

print("\n✅ Data ingestion complete. Proceed to 02-create-blend-ratios.py")
# %%
