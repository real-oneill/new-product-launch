"""
Forecast computation logic for new product demand forecasting.

Adapted from new-product-forecasting/utils/funcs.py to work with the
Databricks SDK (statement execution API) rather than Databricks Connect.
"""
from datetime import datetime, timedelta
import pandas as pd


CATALOG = "evan_aws_01_catalog"
SCHEMA = "new_product_schema"


# ── Time-series helpers ────────────────────────────────────────────────────────

def abs_week_to_month(abs_week: int, year: int = 2024) -> int:
    """Convert absolute week number (1-53) to calendar month (1-12)."""
    jan_1 = datetime(year, 1, 1)
    target = jan_1 + timedelta(days=(int(abs_week) - 1) * 7)
    return target.month


def normalize_month_with_year_transition(launch_month: int, min_launch_month: int) -> int:
    """
    Normalize a month value relative to the launch month, handling year boundaries.

    Returns a 0-based index where 0 = the launch month. Handles cases like a
    product launching in November whose actuals extend into January of the next year.
    """
    if launch_month < min_launch_month and (min_launch_month - launch_month) > 6:
        return launch_month + 12 - min_launch_month
    return launch_month - min_launch_month


# ── Signature computation ──────────────────────────────────────────────────────

def compute_blended_signature(monthly_rows: list[dict], weights: dict[str, float]) -> list[dict]:
    """
    Compute the blended monthly demand shape from reference-product actuals.

    Parameters
    ----------
    monthly_rows : list of dicts
        Rows from monthly_actuals joined with scale_modeling_features.
        Required keys: item_id, launch_month, units_actual_month,
                       launch_abs_week, units_actual_6m_target.
    weights : dict
        {item_id: weight} – weights do NOT need to sum to 1; they are normalized
        internally.

    Returns
    -------
    list of dicts with keys: normalized_month (int), pct (float 0-1)
        sorted ascending by normalized_month, representing the fraction of the
        6-month total expected in each month post-launch.
    """
    df = pd.DataFrame(monthly_rows)
    if df.empty:
        return [{"normalized_month": i, "pct": round(1 / 6, 4)} for i in range(6)]

    df["launch_month"] = df["launch_month"].astype(int)
    df["units_actual_month"] = df["units_actual_month"].astype(float)
    df["launch_abs_week"] = df["launch_abs_week"].astype(int)
    df["units_actual_6m_target"] = df["units_actual_6m_target"].astype(float)

    # Derive minimum launch month per item from abs_week
    df["min_launch_month"] = df.groupby("item_id")["launch_abs_week"].transform(
        lambda s: abs_week_to_month(int(s.iloc[0]))
    )

    # Normalize each row's month relative to that item's launch month
    df["normalized_month"] = df.apply(
        lambda r: normalize_month_with_year_transition(
            r["launch_month"], r["min_launch_month"]
        ),
        axis=1,
    )

    # Percent of 6-month actual for this month
    df["pct_of_6m"] = df["units_actual_month"] / df["units_actual_6m_target"]

    # Normalize weights to sum to 1
    total_w = sum(weights.values()) or 1
    norm_weights = {pid: w / total_w for pid, w in weights.items()}

    df["w"] = df["item_id"].map(norm_weights).fillna(0)
    df["weighted_pct"] = df["pct_of_6m"] * df["w"]

    blended = df.groupby("normalized_month")["weighted_pct"].sum().reset_index()
    total = blended["weighted_pct"].sum()
    blended["pct"] = (blended["weighted_pct"] / total).round(4) if total > 0 else 1 / len(blended)

    return (
        blended[["normalized_month", "pct"]]
        .sort_values("normalized_month")
        .to_dict("records")
    )


def compute_blended_6m_target(scale_rows: list[dict], weights: dict[str, float]) -> float:
    """
    Compute the blended 6-month unit target as a weighted average of reference
    products' historical 6-month actuals.

    Parameters
    ----------
    scale_rows : list of dicts with keys item_id, units_actual_6m_target
    weights : dict {item_id: weight}
    """
    total_w = sum(weights.values()) or 1
    return sum(
        (weights.get(r["item_id"], 0) / total_w) * float(r["units_actual_6m_target"])
        for r in scale_rows
    )


# ── SQL helpers ────────────────────────────────────────────────────────────────

def monthly_actuals_sql(item_ids: list[str], catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    ids = "', '".join(item_ids)
    return f"""
    SELECT
        ma.item_id,
        MONTH(DATE(ma.month_start)) AS launch_month,
        CAST(ma.units_actual_month AS DOUBLE) AS units_actual_month,
        CAST(sf.launch_abs_week    AS INT)    AS launch_abs_week,
        CAST(sf.units_actual_6m_target AS DOUBLE) AS units_actual_6m_target
    FROM {catalog}.{schema}.monthly_actuals ma
    JOIN {catalog}.{schema}.scale_modeling_features sf
        ON ma.item_id = sf.item_id
    WHERE ma.item_id IN ('{ids}')
    ORDER BY ma.item_id, ma.month_start
    """


def scale_features_sql(item_ids: list[str], catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    ids = "', '".join(item_ids)
    return f"""
    SELECT item_id, CAST(units_actual_6m_target AS DOUBLE) AS units_actual_6m_target
    FROM {catalog}.{schema}.scale_modeling_features
    WHERE item_id IN ('{ids}')
    """


def full_scale_features_sql(item_ids: list[str], catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    """Return all scale modeling feature columns for the given reference product IDs."""
    ids = "', '".join(item_ids)
    return f"""
    SELECT
        item_id, brand, category, subcategory, gender, season, fit, price_tier,
        CAST(msrp                             AS DOUBLE) AS msrp,
        CAST(launch_abs_week                  AS INT)    AS launch_abs_week,
        CAST(brand_strength                   AS DOUBLE) AS brand_strength,
        CAST(door_count                       AS DOUBLE) AS door_count,
        CAST(ecom_share                       AS DOUBLE) AS ecom_share,
        CAST(shelf_share                      AS DOUBLE) AS shelf_share,
        CAST(planned_markdown_depth           AS DOUBLE) AS planned_markdown_depth,
        CAST(expected_degree_days             AS DOUBLE) AS expected_degree_days,
        CAST(category_congestion              AS DOUBLE) AS category_congestion,
        CAST(planned_marketing_impressions_k  AS DOUBLE) AS planned_marketing_impressions_k,
        CAST(collab_flag                      AS INT)    AS collab_flag,
        CAST(influencer_flag                  AS INT)    AS influencer_flag,
        CAST(eco_materials_flag               AS INT)    AS eco_materials_flag,
        CAST(color_intensity                  AS DOUBLE) AS color_intensity,
        CAST(units_actual_6m_target           AS DOUBLE) AS units_actual_6m_target
    FROM {catalog}.{schema}.scale_modeling_features
    WHERE item_id IN ('{ids}')
    """


def new_product_info_sql(product_id: str, catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    """Return feature columns available for a new product from new_products table."""
    return f"""
    SELECT
        new_product_id, brand, category, subcategory, gender, season, fit, price_tier,
        CAST(price_usd AS DOUBLE) AS price_usd
    FROM {catalog}.{schema}.new_products
    WHERE new_product_id = '{product_id}'
    LIMIT 1
    """


def reference_products_sql(product_id: str, catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    return f"""
    SELECT
        blr.matched_product_id                                              AS product_id,
        pc.title                                                            AS name,
        pc.description,
        CAST(ROUND(blr.ai_similarity * 100) AS INT)                        AS match_score,
        ROUND(
            blr.ai_similarity
            / SUM(blr.ai_similarity) OVER (PARTITION BY blr.query_product_id)
            * 100,
            1
        )                                                                   AS blend_ratio
    FROM {catalog}.{schema}.lookup_blend_ratios blr
    JOIN {catalog}.{schema}.product_catalog pc
        ON blr.matched_product_id = pc.product_id
    WHERE blr.query_product_id = '{product_id}'
    ORDER BY blr.ai_similarity DESC
    """


def confidence_sql(product_id: str, catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    return f"""
    SELECT AVG(ai_similarity) AS avg_sim
    FROM {catalog}.{schema}.lookup_blend_ratios
    WHERE query_product_id = '{product_id}'
    """


def blend_ratios_for_product_sql(product_id: str, catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    """Fetch blend ratios for a new product from the lookup_blend_ratios table."""
    return f"""
    SELECT matched_product_id, CAST(blend_ratio AS DOUBLE) AS blend_ratio
    FROM {catalog}.{schema}.lookup_blend_ratios
    WHERE query_product_id = '{product_id}'
    ORDER BY blend_ratio DESC
    """


def store_sales_sql(item_ids: list[str], catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    """Fetch total store-level sales for a list of reference product IDs."""
    ids = "', '".join(item_ids)
    return f"""
    SELECT
        sps.store_id,
        sps.item_id,
        SUM(CAST(sps.units_actual_month AS DOUBLE)) AS total_units
    FROM {catalog}.{schema}.store_product_sales sps
    WHERE sps.item_id IN ('{ids}')
    GROUP BY sps.store_id, sps.item_id
    """


def stores_sql(catalog: str = CATALOG, schema: str = SCHEMA) -> str:
    """Fetch all store metadata including location and capacity features."""
    return f"""
    SELECT
        store_id, store_name, city, state,
        CAST(lat AS DOUBLE) AS lat,
        CAST(lng AS DOUBLE) AS lng,
        CAST(sq_footage AS DOUBLE) AS sq_footage,
        CAST(foot_traffic_monthly_k AS DOUBLE) AS foot_traffic_monthly_k,
        demographic_tier,
        CAST(inventory_capacity_pct AS DOUBLE) AS inventory_capacity_pct
    FROM {catalog}.{schema}.stores
    ORDER BY store_id
    """
