"""
End-to-end Databricks setup script for SportCast – New Product Launch Forecaster.

This script:
1. Creates the schema and volume in evan_aws_01_catalog.new_product_schema
2. Uploads CSV data files to a Unity Catalog Volume
3. Creates Delta tables and loads data from the volume
4. Computes blend ratios using ai_similarity() SQL (no Vector Search required)
5. Computes time-series shape signatures in Python
6. Writes all results back to Databricks

Usage:
    python setup_databricks.py
    # or specify a warehouse:
    SQL_WAREHOUSE_ID=<id> python setup_databricks.py
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

# ── Config ─────────────────────────────────────────────────────────────────────
PROFILE      = "fevm-evan-aws-01"
CATALOG      = "evan_aws_01_catalog"
SCHEMA       = "new_product_schema"
VOLUME       = "raw_data"
# Shared Unity Catalog Serverless warehouse (RUNNING)
WAREHOUSE_ID = os.environ.get("SQL_WAREHOUSE_ID", "4a29d0ae256f1d92")

DATA_PATH = Path(__file__).parent / "scripts" / "npf-data"

w = WorkspaceClient(profile=PROFILE)

# ── SQL helper ─────────────────────────────────────────────────────────────────

def sql(statement: str) -> list[dict]:
    """Execute SQL and return rows as dicts. Raises on failure."""
    # SDK requires wait_timeout between 5s and 50s; we poll after that
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=WAREHOUSE_ID,
        wait_timeout="50s",
    )
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(3)
        resp = w.statement_execution.get_statement(resp.statement_id)

    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(
            f"SQL FAILED: {resp.status.error}\n"
            f"SQL statement:\n{statement[:500]}"
        )

    if not resp.manifest or not resp.manifest.schema:
        return []
    cols = [c.name for c in resp.manifest.schema.columns]
    return [dict(zip(cols, row)) for row in (resp.result.data_array or [])]


def step(msg: str):
    print(f"\n{'='*60}\n▶ {msg}\n{'='*60}")


# ── Step 1: Schema & Volume ────────────────────────────────────────────────────
step("Step 1: Creating schema and volume")

sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
print(f"  ✅ Schema: {CATALOG}.{SCHEMA}")

sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
print(f"  ✅ Volume: {CATALOG}.{SCHEMA}.{VOLUME}")

# ── Step 2: Upload CSVs ────────────────────────────────────────────────────────
step("Step 2: Uploading CSV files to Unity Catalog Volume")

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
uploads = {
    "Synthetic_Apparel___Footwear_Products__50_.csv": "product_catalog.csv",
    "actuals_monthly_6m_hist.csv":                    "monthly_actuals.csv",
    "scale_modeling_from_monthlies.csv":              "scale_modeling_features.csv",
    "new_apparel_footwear_products_5.csv":            "new_products.csv",
    "match_product_actuals.csv":                      "monthly_actuals_from_launch.csv",
}

for src_name, dst_name in uploads.items():
    src_path = DATA_PATH / src_name
    if not src_path.exists():
        print(f"  ⚠️  Skipping {src_name} (not found locally)")
        continue
    dest_path = f"{VOLUME_PATH}/{dst_name}"
    with open(src_path, "rb") as f:
        w.files.upload(dest_path, f, overwrite=True)
    print(f"  ✅ {src_name} → {dest_path}")

# ── Step 3: Create & load Delta tables ────────────────────────────────────────
step("Step 3: Creating Delta tables and loading from Volume")

def create_and_load(table: str, csv_name: str, cdf: bool = False):
    full_table = f"{CATALOG}.{SCHEMA}.{table}"
    src = f"'{VOLUME_PATH}/{csv_name}'"
    sql(f"DROP TABLE IF EXISTS {full_table}")
    sql(f"""
        CREATE TABLE {full_table}
        USING DELTA
        {("TBLPROPERTIES (delta.enableChangeDataFeed = true)" if cdf else "")}
        AS SELECT * FROM read_files({src}, format => 'csv', header => true, inferSchema => true)
    """)
    rows = sql(f"SELECT COUNT(*) AS n FROM {full_table}")
    print(f"  ✅ {full_table}: {rows[0]['n']} rows")


create_and_load("product_catalog",         "product_catalog.csv",         cdf=True)
create_and_load("monthly_actuals",         "monthly_actuals.csv")
create_and_load("scale_modeling_features", "scale_modeling_features.csv")
create_and_load("new_products",            "new_products.csv")

_cols = {r["col_name"] for r in sql(f"DESCRIBE {CATALOG}.{SCHEMA}.new_products")}
if "image_path" not in _cols:
    sql(f"ALTER TABLE {CATALOG}.{SCHEMA}.new_products ADD COLUMN image_path STRING")
    print(f"  ✅ {CATALOG}.{SCHEMA}.new_products: image_path column added")
else:
    print(f"  ✅ {CATALOG}.{SCHEMA}.new_products: image_path column already present")

# Load pre-computed monthly_actuals_from_launch (match_product_actuals CSV)
if (DATA_PATH / "monthly_actuals_from_launch.csv").exists() or \
   (DATA_PATH / "match_product_actuals.csv").exists():
    create_and_load("monthly_actuals_from_launch", "monthly_actuals_from_launch.csv")
else:
    # Derive from existing tables
    print("  ℹ️  Creating monthly_actuals_from_launch as a view from joined tables")
    sql(f"""
        CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.monthly_actuals_from_launch AS
        SELECT
            ma.item_id,
            MONTH(DATE(ma.month_start))           AS launch_month,
            ma.units_actual_month,
            ma.promo_weeks,
            sf.launch_abs_week,
            sf.units_actual_6m_target
        FROM {CATALOG}.{SCHEMA}.monthly_actuals ma
        JOIN {CATALOG}.{SCHEMA}.scale_modeling_features sf ON ma.item_id = sf.item_id
    """)
    print(f"  ✅ View {CATALOG}.{SCHEMA}.monthly_actuals_from_launch created")

# ── Step 4: Blend ratios via ai_similarity() ──────────────────────────────────
step("Step 4: Computing blend ratios with ai_similarity() SQL function")
print("  (This may take 3-8 minutes while the warehouse runs similarity computation...)")

blend_ratio_sql = f"""
CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.lookup_blend_ratios AS
WITH similarity_scores AS (
    SELECT
        np.new_product_id                                                         AS query_product_id,
        pc.product_id                                                             AS matched_product_id,
        pc.title,
        pc.description,
        ai_similarity(np.description, pc.description)                            AS ai_similarity,
        np.description                                                            AS query_description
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
    CAST(ai_similarity AS DOUBLE)                                                AS ai_similarity,
    query_description,
    CAST(
        ai_similarity / SUM(ai_similarity) OVER (PARTITION BY query_product_id) * 100
    AS DOUBLE)                                                                   AS blend_ratio
FROM top3
"""

sql(blend_ratio_sql)
blend_rows = sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.lookup_blend_ratios ORDER BY query_product_id, ai_similarity DESC")
print(f"  ✅ lookup_blend_ratios: {len(blend_rows)} rows")
for r in blend_rows:
    print(f"     {r['query_product_id']} → {r['matched_product_id']}  (ai_sim={float(r['ai_similarity']):.4f}, blend={float(r['blend_ratio']):.1f}%)")

# ── Step 5: Time-series shape signatures ──────────────────────────────────────
step("Step 5: Computing time-series shape signatures")

# Import local forecast_engine for computation
sys.path.insert(0, str(Path(__file__).parent))
from forecast_engine import (
    abs_week_to_month,
    normalize_month_with_year_transition,
    compute_blended_signature,
)

# Fetch all reference product monthly actuals
ref_product_ids = list({r["matched_product_id"] for r in blend_rows})
ids_sql = "', '".join(ref_product_ids)

monthly_rows = sql(f"""
    SELECT
        ma.item_id,
        MONTH(DATE(ma.month_start)) AS launch_month,
        CAST(ma.units_actual_month  AS DOUBLE) AS units_actual_month,
        CAST(sf.launch_abs_week     AS INT)    AS launch_abs_week,
        CAST(sf.units_actual_6m_target AS DOUBLE) AS units_actual_6m_target
    FROM {CATALOG}.{SCHEMA}.monthly_actuals ma
    JOIN {CATALOG}.{SCHEMA}.scale_modeling_features sf ON ma.item_id = sf.item_id
    WHERE ma.item_id IN ('{ids_sql}')
    ORDER BY ma.item_id, ma.month_start
""")
print(f"  Fetched {len(monthly_rows)} monthly actuals rows for {len(ref_product_ids)} reference products")

# Compute signature for each new product
all_signatures = []
new_product_ids = list({r["query_product_id"] for r in blend_rows})

for qpid in new_product_ids:
    weights = {
        r["matched_product_id"]: float(r["blend_ratio"])
        for r in blend_rows if r["query_product_id"] == qpid
    }
    shape = compute_blended_signature(monthly_rows, weights)
    for entry in shape:
        all_signatures.append({
            "query_product_id":            qpid,
            "normalized_month":            int(entry["normalized_month"]),
            "blended_pct_of_6m_normalized": float(entry["pct"]),
        })
    print(f"  ✅ Signature for {qpid}: {shape}")

sig_df = pd.DataFrame(all_signatures)
print(f"\n  Signature rows to write: {len(sig_df)}")
print(sig_df.to_string(index=False))

# Write signatures back to Databricks via SQL INSERT
sql(f"""
    CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.product_shape_signatures (
        query_product_id             STRING,
        normalized_month             INT,
        blended_pct_of_6m_normalized DOUBLE
    ) USING DELTA
""")

for _, row in sig_df.iterrows():
    sql(f"""
        INSERT INTO {CATALOG}.{SCHEMA}.product_shape_signatures VALUES (
            '{row['query_product_id']}',
            {int(row['normalized_month'])},
            {float(row['blended_pct_of_6m_normalized'])}
        )
    """)

sig_count = sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.product_shape_signatures")
print(f"\n  ✅ product_shape_signatures: {sig_count[0]['n']} rows written")

# ── Done ──────────────────────────────────────────────────────────────────────
step("✅ ALL SETUP COMPLETE")
print(f"""
Tables created in {CATALOG}.{SCHEMA}:
  • product_catalog             ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.product_catalog")[0]['n']} rows)
  • monthly_actuals             ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.monthly_actuals")[0]['n']} rows)
  • scale_modeling_features     ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.scale_modeling_features")[0]['n']} rows)
  • new_products                ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.new_products")[0]['n']} rows)
  • lookup_blend_ratios         ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.lookup_blend_ratios")[0]['n']} rows)
  • product_shape_signatures    ({sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.product_shape_signatures")[0]['n']} rows)

Next: run deploy_app.py to deploy the Databricks App.
""")
