"""
Script 01 – Load base data into Databricks.

Run once to populate evan_aws_01_catalog.new_product_schema with:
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
    DatabricksSession.builder.profile("fevm-evan-aws-01").remote(serverless=True).getOrCreate()
)

CATALOG = "evan_aws_01_catalog"
SCHEMA  = "new_product_schema"
data_path = Path(__file__).parent / "npf-data"

# %%
# 0. Ensure the schema exists
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
print(f"✅ Schema ready: {CATALOG}.{SCHEMA}")

# %%
# 1. Product catalog
products_df = pd.read_csv(data_path / "el_beauty_products_50.csv")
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
actuals_df = pd.read_csv(data_path / "el_actuals_monthly_6m_hist.csv")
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
scale_df = pd.read_csv(data_path / "el_scale_modeling_from_monthlies.csv")
(
    spark.createDataFrame(scale_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.scale_modeling_features")
)
print(f"✅ Loaded {len(scale_df)} scale modeling records → {CATALOG}.{SCHEMA}.scale_modeling_features")

# %%
# 4. Stores (10 luxury retail locations)
stores_df = pd.read_csv(data_path / "el_stores_10.csv")
(
    spark.createDataFrame(stores_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.stores")
)
print(f"✅ Loaded {len(stores_df)} stores → {CATALOG}.{SCHEMA}.stores")

# %%
# 5. Store product sales (historical store-level sales for allocation)
store_sales_df = pd.read_csv(data_path / "el_store_product_sales.csv")
(
    spark.createDataFrame(store_sales_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.store_product_sales")
)
print(f"✅ Loaded {len(store_sales_df)} store product sales → {CATALOG}.{SCHEMA}.store_product_sales")

# %%
# 6. New products (5 EL launch products)
new_products_df = pd.read_csv(data_path / "el_new_products_5.csv")
new_products_df = new_products_df.rename(columns={"product_id": "new_product_id"})
(
    spark.createDataFrame(new_products_df)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.{SCHEMA}.new_products")
)
print(f"✅ Loaded {len(new_products_df)} new products → {CATALOG}.{SCHEMA}.new_products")

# %%
# Enable Change Data Feed on the product catalog for vector search sync
spark.sql(
    f"ALTER TABLE {CATALOG}.{SCHEMA}.product_catalog "
    f"SET TBLPROPERTIES (delta.enableChangeDataFeed = true)"
)
print(f"✅ Change Data Feed enabled on {CATALOG}.{SCHEMA}.product_catalog")

print("\n✅ Data ingestion complete. Proceed to 02-create-blend-ratios.py")
# %%
