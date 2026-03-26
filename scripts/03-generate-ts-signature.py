"""
Script 03 – Generate time-series shape signatures for new products.

For each new product this script:
  1. Creates (or replaces) the monthly_actuals_from_launch view.
  2. Validates category/subcategory alignment between new and reference products.
  3. Fetches monthly actuals for each reference product matched in script 02.
  4. Normalizes actuals relative to each product's launch month, handles
     year-boundary transitions, and blends by the computed blend_ratio.
  5. Writes the per-new-product shape signatures to
     samaya_madhavan.new_product_schema.product_shape_signatures.

Prerequisites:
  - Scripts 01 and 02 must have been run.

Usage:
    python scripts/03-generate-ts-signature.py
"""
# %%
import os
import sys
import time
from pathlib import Path

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

CATALOG      = "evan_aws_01_catalog"
SCHEMA       = "new_product_schema"
PROFILE      = os.environ.get("DATABRICKS_PROFILE", "DEFAULT")
WAREHOUSE_ID = os.environ.get("SQL_WAREHOUSE_ID", "4a29d0ae256f1d92")

# Import shared forecast computation logic
sys.path.insert(0, str(Path(__file__).parent.parent))
from forecast_engine import abs_week_to_month, normalize_month_with_year_transition

w = WorkspaceClient(profile=PROFILE)


# ── SQL helper ─────────────────────────────────────────────────────────────────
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


# ── Step 1: Create / refresh the monthly_actuals_from_launch view ──────────────
print("Creating monthly_actuals_from_launch view …")
sql(f"DROP VIEW IF EXISTS {CATALOG}.{SCHEMA}.monthly_actuals_from_launch")
sql(f"DROP TABLE IF EXISTS {CATALOG}.{SCHEMA}.monthly_actuals_from_launch")
sql(f"""
CREATE OR REPLACE VIEW {CATALOG}.{SCHEMA}.monthly_actuals_from_launch AS
SELECT
    ma.item_id,
    MONTH(DATE(ma.month_start))           AS launch_month,
    CAST(ma.units_actual_month AS DOUBLE) AS units_actual_month,
    ma.promo_weeks,
    CAST(sf.launch_abs_week    AS INT)    AS launch_abs_week,
    CAST(sf.units_actual_6m_target AS DOUBLE) AS units_actual_6m_target
FROM {CATALOG}.{SCHEMA}.monthly_actuals ma
JOIN {CATALOG}.{SCHEMA}.scale_modeling_features sf
    ON ma.item_id = sf.item_id
""")
print(f"  ✅ View ready: {CATALOG}.{SCHEMA}.monthly_actuals_from_launch")

# ── Step 2: Validate category/subcategory alignment ────────────────────────────
print("\nValidating category/subcategory alignment …")
blend_rows = sql(f"""
    SELECT query_product_id, matched_product_id,
           CAST(blend_ratio AS DOUBLE) AS blend_ratio
    FROM {CATALOG}.{SCHEMA}.lookup_blend_ratios
    ORDER BY query_product_id, blend_ratio DESC
""")

new_product_ids = list(dict.fromkeys(r["query_product_id"] for r in blend_rows))

for qpid in new_product_ids:
    check = sql(f"""
        WITH np AS (
            SELECT category, subcategory
            FROM {CATALOG}.{SCHEMA}.new_products
            WHERE new_product_id = '{qpid}'
        ),
        rp AS (
            SELECT DISTINCT pc.category, pc.subcategory
            FROM {CATALOG}.{SCHEMA}.product_catalog pc
            JOIN {CATALOG}.{SCHEMA}.lookup_blend_ratios blr
                ON pc.product_id = blr.matched_product_id
            WHERE blr.query_product_id = '{qpid}'
        )
        SELECT
            (np.category = rp.category)       AS category_match,
            (np.subcategory = rp.subcategory) AS subcategory_match
        FROM np JOIN rp
            ON np.category = rp.category AND np.subcategory = rp.subcategory
        LIMIT 1
    """)
    passed = bool(check) and all(v is True or str(v).lower() == "true" for v in check[0].values())
    print(f"  {'✅' if passed else '⚠️ '} {qpid}: {'passed' if passed else 'category mismatch'}")

# ── Step 3: Fetch monthly actuals for all reference products ───────────────────
print("\nFetching monthly actuals for reference products …")
ref_ids = list(dict.fromkeys(r["matched_product_id"] for r in blend_rows))
ids_sql  = "', '".join(ref_ids)

monthly_rows = sql(f"""
    SELECT
        item_id,
        CAST(launch_month           AS INT)    AS launch_month,
        CAST(units_actual_month     AS DOUBLE) AS units_actual_month,
        CAST(launch_abs_week        AS INT)    AS launch_abs_week,
        CAST(units_actual_6m_target AS DOUBLE) AS units_actual_6m_target
    FROM {CATALOG}.{SCHEMA}.monthly_actuals_from_launch
    WHERE item_id IN ('{ids_sql}')
    ORDER BY item_id, launch_month
""")
print(f"  ✅ {len(monthly_rows)} rows for {len(ref_ids)} reference products")

# ── Step 4: Compute blended signatures in Python ───────────────────────────────
print("\nComputing blended shape signatures …")

def calculate_blended_signature(qpid: str) -> pd.DataFrame:
    """
    Compute the normalized 6-month demand shape for a new product.

    Returns DataFrame with columns:
        normalized_month (0 = launch month), blended_pct_of_6m, blended_pct_of_6m_normalized
    """
    weights = {
        r["matched_product_id"]: float(r["blend_ratio"])
        for r in blend_rows if r["query_product_id"] == qpid
    }
    ref_monthly = [r for r in monthly_rows if r["item_id"] in weights]

    df = pd.DataFrame(ref_monthly)
    if df.empty:
        return pd.DataFrame()

    # Coerce numeric columns (SDK returns everything as str)
    for col in ("launch_month", "launch_abs_week"):
        df[col] = df[col].astype(int)
    for col in ("units_actual_month", "units_actual_6m_target"):
        df[col] = df[col].astype(float)

    # Derive minimum launch month per reference product from its abs_week
    df["min_launch_month"] = df.groupby("item_id")["launch_abs_week"].transform(
        lambda s: abs_week_to_month(int(s.iloc[0]))
    )

    # Normalize each row's month relative to that product's launch month
    df["normalized_month"] = df.apply(
        lambda r: normalize_month_with_year_transition(
            int(r["launch_month"]), int(r["min_launch_month"])
        ),
        axis=1,
    )

    # Fraction of 6-month total sold in this month
    df["pct_of_6m"] = df["units_actual_month"] / df["units_actual_6m_target"]

    # Normalize weights to sum to 1
    total_w = sum(weights.values()) or 1
    df["w"] = df["item_id"].map({k: v / total_w for k, v in weights.items()}).fillna(0)
    df["weighted_pct"] = df["pct_of_6m"] * df["w"]

    blended = df.groupby("normalized_month")["weighted_pct"].sum().reset_index()
    blended.columns = ["normalized_month", "blended_pct_of_6m"]
    total = blended["blended_pct_of_6m"].sum()
    blended["blended_pct_of_6m_normalized"] = (
        blended["blended_pct_of_6m"] / total if total > 0 else 0.0
    )
    blended["query_product_id"] = qpid
    return blended[["query_product_id", "normalized_month",
                     "blended_pct_of_6m", "blended_pct_of_6m_normalized"]]


all_signatures = []
for qpid in new_product_ids:
    sig = calculate_blended_signature(qpid)
    if not sig.empty:
        all_signatures.append(sig)
        print(f"\n  ✅ {qpid} signature:")
        for _, row in sig.iterrows():
            bar = "█" * int(row["blended_pct_of_6m_normalized"] * 40)
            print(
                f"     Month {int(row['normalized_month'])}: "
                f"{row['blended_pct_of_6m_normalized']*100:5.1f}%  {bar}"
            )
    else:
        print(f"  ⚠️  No data for {qpid} – skipping")

# ── Step 5: Write signatures to Databricks ────────────────────────────────────
if not all_signatures:
    print("\n⚠️  No signatures to write.")
    raise SystemExit(1)

print("\nWriting product_shape_signatures to Databricks …")
signatures_df = pd.concat(all_signatures, ignore_index=True)

sql(f"""
    CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.product_shape_signatures (
        query_product_id             STRING,
        normalized_month             INT,
        blended_pct_of_6m            DOUBLE,
        blended_pct_of_6m_normalized DOUBLE
    ) USING DELTA
""")

# Batch insert all rows
values = ", ".join(
    f"('{r.query_product_id}', {int(r.normalized_month)}, "
    f"{float(r.blended_pct_of_6m)}, {float(r.blended_pct_of_6m_normalized)})"
    for _, r in signatures_df.iterrows()
)
sql(f"INSERT INTO {CATALOG}.{SCHEMA}.product_shape_signatures VALUES {values}")

count = sql(f"SELECT COUNT(*) AS n FROM {CATALOG}.{SCHEMA}.product_shape_signatures")[0]["n"]
print(f"  ✅ Wrote {count} rows → {CATALOG}.{SCHEMA}.product_shape_signatures")

print("\n✅ Setup complete. You can now start the web app.")
# %%
