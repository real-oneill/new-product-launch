"""
Script 02 – Compute blend ratios for new products using ai_similarity().

For each new product, this script:
  1. Uses Databricks ai_similarity() SQL to find the top-3 most semantically
     similar existing products within the same category and subcategory.
  2. Normalizes similarity scores per new product to produce blend_ratio (%).
  3. Writes results to samaya_madhavan.new_product_schema.lookup_blend_ratios
     and samaya_madhavan.new_product_schema.new_products.

Prerequisites:
  - Script 01 must have been run (product_catalog, monthly_actuals,
    scale_modeling_features loaded).

Usage:
    python scripts/02-create-blend-ratios.py
"""
# %%
import os
import time
import sys
from pathlib import Path

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

CATALOG      = "samaya_madhavan"
SCHEMA       = "new_product_schema"
PROFILE      = os.environ.get("DATABRICKS_PROFILE", "DEFAULT")
WAREHOUSE_ID = os.environ.get("SQL_WAREHOUSE_ID", "4b9b953939869799")

data_path = Path(__file__).parent / "npf-data"

# %%
w = WorkspaceClient(profile=PROFILE)


def sql(statement: str) -> list[dict]:
    """Execute SQL via Statement Execution API and return rows as dicts."""
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=WAREHOUSE_ID,
        wait_timeout="50s",
    )
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(2)
        resp = w.statement_execution.get_statement(resp.statement_id)

    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"SQL failed: {resp.status.error}\n{statement[:400]}")

    if not resp.manifest or not resp.manifest.schema:
        return []
    cols = [c.name for c in resp.manifest.schema.columns]
    return [dict(zip(cols, row)) for row in (resp.result.data_array or [])]


# %%
# Load new products from the local CSV
new_products_df = pd.read_csv(data_path / "new_apparel_footwear_products_5.csv")
new_products_df = new_products_df.rename(columns={"product_id": "new_product_id"})
print(f"New products to process: {len(new_products_df)}")
for _, row in new_products_df.iterrows():
    print(f"  {row['new_product_id']} – {row['title']}")

# %%
# Write new products to Databricks (overwrite so schema is always fresh)
print(f"\nWriting new_products to {CATALOG}.{SCHEMA}.new_products …")
sql(f"DROP TABLE IF EXISTS {CATALOG}.{SCHEMA}.new_products")
sql(f"""
    CREATE TABLE {CATALOG}.{SCHEMA}.new_products
    USING DELTA AS
    SELECT * FROM read_files(
        '/Volumes/{CATALOG}/{SCHEMA}/raw_data/new_products.csv',
        format => 'csv', header => true, inferSchema => true
    )
""")
count = sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.new_products")[0]["n"]
print(f"  ✅ new_products: {count} rows")

# %%
# Compute blend ratios using ai_similarity() – category/subcategory filtered cross-join
print("\nComputing ai_similarity() blend ratios …")
print("  (filtering by category + subcategory before scoring – this takes 2-5 min)")

blend_ratio_sql = f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.lookup_blend_ratios AS
WITH similarity_scores AS (
    SELECT
        np.new_product_id                                              AS query_product_id,
        pc.product_id                                                  AS matched_product_id,
        pc.title,
        pc.description,
        ai_similarity(np.description, pc.description)                 AS ai_similarity,
        np.description                                                 AS query_description
    FROM {CATALOG}.{SCHEMA}.new_products    np
    JOIN {CATALOG}.{SCHEMA}.product_catalog pc
        ON  np.category    = pc.category
        AND np.subcategory = pc.subcategory
),
ranked AS (
    SELECT *,
        ROW_NUMBER() OVER (PARTITION BY query_product_id ORDER BY ai_similarity DESC) AS rnk
    FROM similarity_scores
),
top3 AS (
    SELECT * FROM ranked WHERE rnk <= 3
)
SELECT
    query_product_id,
    matched_product_id,
    title,
    description,
    CAST(ai_similarity AS DOUBLE)                                      AS ai_similarity,
    query_description,
    CAST(
        ai_similarity
        / SUM(ai_similarity) OVER (PARTITION BY query_product_id)
        * 100
    AS DOUBLE)                                                         AS blend_ratio
FROM top3
ORDER BY query_product_id, ai_similarity DESC
"""

sql(blend_ratio_sql)

# %%
# Display results
rows = sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.lookup_blend_ratios ORDER BY query_product_id, ai_similarity DESC")
print(f"\n  ✅ Wrote {len(rows)} blend ratio rows → {CATALOG}.{SCHEMA}.lookup_blend_ratios\n")

current_qpid = None
for r in rows:
    if r["query_product_id"] != current_qpid:
        current_qpid = r["query_product_id"]
        print(f"\n  {current_qpid}:")
    print(
        f"    → {r['matched_product_id']:<8}  "
        f"ai_sim={float(r['ai_similarity']):.4f}  "
        f"blend={float(r['blend_ratio']):.1f}%  "
        f"title={r['title'][:55]}"
    )

print("\n✅ Blend ratios complete. Proceed to 03-generate-ts-signature.py")
# %%
