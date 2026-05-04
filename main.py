import base64
import io
import json
import os
import time
import uuid
from typing import Optional

import requests
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from forecast_engine import (
    CATALOG,
    SCHEMA,
    blend_ratios_for_product_sql,
    compute_blended_6m_target,
    compute_blended_signature,
    confidence_sql,
    full_scale_features_sql,
    monthly_actuals_sql,
    new_product_info_sql,
    reference_products_sql,
    scale_features_sql,
    store_sales_sql,
    stores_sql,
)

import re as _re

def _validate_product_id(pid: str, prefix: str = "") -> str:
    """
    Validate that a product ID contains only safe alphanumeric/hyphen characters
    to prevent SQL injection. Raises HTTPException 400 if invalid.
    """
    if not _re.match(r'^[A-Za-z0-9_\-]{1,30}$', pid):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid product ID format: {repr(pid)}",
        )
    return pid

app = FastAPI(title="EL LaunchCast – Launch Demand Forecaster")

GENIE_SPACE_ID = "01f113f61c4e12a3b76f027ac8d9df45"

# ── Image upload + AI extraction config ────────────────────────────────────────
PRODUCT_IMAGES_VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw_data/product_images"
VISION_ENDPOINT = "databricks-claude-sonnet-4-6"
ALLOWED_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp"}
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB

EXTRACTION_PROMPT_TEMPLATE = """You are a product catalog assistant. Look at this product image and extract attributes as STRICT JSON ONLY (no markdown fences, no commentary). Schema:
{{
  "title":       string,        // full product name as printed on packaging
  "brand":       string,        // pick ONE from: {brand_list}
  "category":    string,        // pick ONE from: {category_list}
  "subcategory": string,
  "color":       string|null,
  "material":    string|null,   // form factor: Serum, Cream, Oil, Lotion, etc.
  "description": string,        // 2-3 sentences for similarity search; cover formula, key benefits, target skin/hair type
  "ingredients":        string[],  // OCR full ingredient list if visible
  "active_ingredients": string[]   // featured/marketed actives only
}}
If a field is not visible or inferable, use null (or [] for arrays). Do not invent."""

_allowed_lists_cache: Optional[dict] = None


def _load_allowed_lists() -> dict:
    """Cache distinct brand/category/subcategory values from product_catalog."""
    global _allowed_lists_cache
    if _allowed_lists_cache is not None:
        return _allowed_lists_cache
    rows = execute_sql(
        f"SELECT DISTINCT brand FROM {CATALOG}.{SCHEMA}.product_catalog WHERE brand IS NOT NULL"
    )
    brands = sorted({r["brand"] for r in rows if r.get("brand")})
    rows = execute_sql(
        f"SELECT DISTINCT category, subcategory FROM {CATALOG}.{SCHEMA}.product_catalog "
        f"WHERE category IS NOT NULL"
    )
    cats: dict[str, set[str]] = {}
    for r in rows:
        c = r.get("category")
        s = r.get("subcategory")
        if c:
            cats.setdefault(c, set())
            if s:
                cats[c].add(s)
    _allowed_lists_cache = {
        "brands": brands,
        "categories": sorted(cats.keys()),
        "subcategories": {c: sorted(v) for c, v in cats.items()},
    }
    return _allowed_lists_cache


def _snap_to_allowed(extracted: dict, allowed: dict) -> dict:
    """Case-insensitive match of brand/category/subcategory to allowed lists; drop unmatched."""
    def match(value, options):
        if not value or not isinstance(value, str):
            return None
        v = value.strip().lower()
        for opt in options:
            if opt.lower() == v:
                return opt
        return None

    snapped = dict(extracted)
    snapped["brand"] = match(extracted.get("brand"), allowed["brands"])
    cat = match(extracted.get("category"), allowed["categories"])
    snapped["category"] = cat
    if cat:
        snapped["subcategory"] = match(
            extracted.get("subcategory"), allowed["subcategories"].get(cat, [])
        )
    else:
        snapped["subcategory"] = None
    return snapped

if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

# ── Databricks client (lazy) ───────────────────────────────────────────────────

_ws_client = None
_warehouse_id = None


def get_client():
    global _ws_client
    if _ws_client is None:
        from databricks.sdk import WorkspaceClient
        _ws_client = WorkspaceClient()
    return _ws_client


def get_warehouse_id() -> str:
    global _warehouse_id
    if _warehouse_id is None:
        env_id = os.environ.get("SQL_WAREHOUSE_ID")
        if env_id:
            _warehouse_id = env_id
        else:
            w = get_client()
            warehouses = list(w.warehouses.list())
            for wh in warehouses:
                state_val = str(wh.state.value).upper() if wh.state else ""
                if state_val == "RUNNING":
                    _warehouse_id = wh.id
                    break
            if not _warehouse_id and warehouses:
                _warehouse_id = warehouses[0].id
            if not _warehouse_id:
                raise RuntimeError("No SQL warehouse found in workspace.")
    return _warehouse_id


def execute_sql(sql: str) -> list[dict]:
    """Execute SQL via Databricks Statement Execution API and return rows as dicts."""
    from databricks.sdk.service.sql import StatementState

    w = get_client()
    wh_id = get_warehouse_id()

    resp = w.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=wh_id,
        wait_timeout="50s",
    )

    # Poll if still running after wait_timeout
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(0.5)
        resp = w.statement_execution.get_statement(resp.statement_id)

    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"SQL execution failed: {resp.status.error}")

    if not resp.manifest or not resp.manifest.schema:
        return []

    cols = [c.name for c in resp.manifest.schema.columns]
    data = resp.result.data_array or []
    return [dict(zip(cols, row)) for row in data]


# ── Request / Response models ──────────────────────────────────────────────────

class WeightItem(BaseModel):
    product_id: str
    weight: float


class RunDemandRequest(BaseModel):
    product_id: str
    weights: list[WeightItem]
    units_target: Optional[float] = None


class GenieChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class RunAllocationRequest(BaseModel):
    new_product_id: str
    total_units: int


class NewProductCreate(BaseModel):
    title: str
    brand: str
    category: str
    subcategory: str
    gender: str
    season: str
    fit: str
    price_tier: str
    price_usd: float
    color: Optional[str] = None
    material: Optional[str] = None
    description: Optional[str] = None
    image_path: Optional[str] = None


# Numeric features blended from reference products when not available on new product
_BLENDED_NUMERIC_FEATURES = [
    "launch_abs_week",
    "brand_strength",
    "door_count",
    "ecom_share",
    "shelf_share",
    "planned_markdown_depth",
    "expected_degree_days",
    "category_congestion",
    "planned_marketing_impressions_k",
    "collab_flag",
    "influencer_flag",
    "eco_materials_flag",
    "color_intensity",
]


def predict_units_target(
    product_id: str,
    weights: dict[str, float],
    full_scale_rows: list[dict],
    new_product_row: dict,
) -> float:
    """
    Call the new_product_forecasting serving endpoint to predict the 6-month
    unit target for a new product.

    Features are assembled by:
    - Taking categorical/price attributes directly from the new product row.
    - Blending numeric launch/retail features from matched reference products
      using the provided weights, since new products don't have actuals yet.

    Falls back to compute_blended_6m_target if the endpoint call fails.
    """
    # Normalize weights
    total_w = sum(weights.values()) or 1
    norm_weights = {pid: wt / total_w for pid, wt in weights.items()}

    # Blend numeric features from reference products weighted by blend ratio
    blended: dict[str, float] = {f: 0.0 for f in _BLENDED_NUMERIC_FEATURES}
    for row in full_scale_rows:
        pid = row["item_id"]
        w_norm = norm_weights.get(pid, 0.0)
        for feat in _BLENDED_NUMERIC_FEATURES:
            if row.get(feat) is not None:
                blended[feat] += w_norm * float(row[feat])

    # Combine new-product categorical attributes with blended numeric features
    features = {
        "brand":        new_product_row.get("brand"),
        "category":     new_product_row.get("category"),
        "subcategory":  new_product_row.get("subcategory"),
        "gender":       new_product_row.get("gender"),
        "season":       new_product_row.get("season"),
        "fit":          new_product_row.get("fit"),
        "price_tier":   new_product_row.get("price_tier"),
        "msrp":         float(new_product_row.get("price_usd") or 0),
        **blended,
    }

    w = get_client()

    try:
        # Use the SDK's authenticated serving endpoint query so OAuth / PAT
        # credentials are resolved automatically from the configured profile.
        result = w.serving_endpoints.query(
            name="new_product_forecasting",
            dataframe_records=[features],
        )
        predictions = result.predictions or []
        if predictions:
            return float(predictions[0])
    except Exception as exc:
        print(f"  ⚠️  Endpoint call failed ({exc}); falling back to blended target")

    # Fallback: weighted average of reference product 6m actuals
    return compute_blended_6m_target(full_scale_rows, weights)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.get("/api/new-products")
def get_new_products():
    """Return all new products from the new_products table."""
    try:
        rows = execute_sql(f"""
            SELECT new_product_id, title, description, category, subcategory,
                   gender, season, CAST(price_usd AS DOUBLE) AS price_usd, brand
            FROM {CATALOG}.{SCHEMA}.new_products
            ORDER BY new_product_id
        """)
        return [
            {
                "id": r["new_product_id"],
                "name": r["title"],
                "description": r["description"],
                "category": r.get("category"),
                "subcategory": r.get("subcategory"),
                "price_usd": float(r["price_usd"]) if r.get("price_usd") else None,
                "brand": r.get("brand"),
            }
            for r in rows
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


def _compute_and_save_blend_ratios(product_id: str) -> None:
    """
    Run ai_similarity() against the product catalog to find the top-3 most
    similar reference products for the given new product ID, then persist
    the results into lookup_blend_ratios so the reference products panel
    can display them immediately.
    """
    # Remove any stale entries first (idempotent re-run support)
    execute_sql(
        f"DELETE FROM {CATALOG}.{SCHEMA}.lookup_blend_ratios "
        f"WHERE query_product_id = '{product_id}'"
    )

    execute_sql(f"""
        INSERT INTO {CATALOG}.{SCHEMA}.lookup_blend_ratios
            (query_product_id, matched_product_id, title, description,
             ai_similarity, query_description, blend_ratio)
        WITH similarity_scores AS (
            SELECT
                np.new_product_id                                           AS query_product_id,
                pc.product_id                                               AS matched_product_id,
                pc.title,
                pc.description,
                CAST(ai_similarity(np.description, pc.description) AS DOUBLE) AS ai_similarity,
                np.description                                              AS query_description
            FROM {CATALOG}.{SCHEMA}.new_products    np
            JOIN {CATALOG}.{SCHEMA}.product_catalog pc
                ON  np.category    = pc.category
                AND np.subcategory = pc.subcategory
            WHERE np.new_product_id = '{product_id}'
        ),
        ranked AS (
            SELECT *,
                ROW_NUMBER() OVER (ORDER BY ai_similarity DESC) AS rnk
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
            ai_similarity,
            query_description,
            CAST(
                ai_similarity / SUM(ai_similarity) OVER () * 100
            AS DOUBLE) AS blend_ratio
        FROM top3
        ORDER BY ai_similarity DESC
    """)


@app.post("/api/new-products/extract")
async def extract_product_attrs(file: UploadFile = File(...)):
    """
    Upload a product image to a UC volume and run a vision model to extract
    structured attributes for pre-filling the Add New Product form.
    """
    # Validate
    name = (file.filename or "").lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '.{ext}'. Use one of: {sorted(ALLOWED_IMAGE_EXTS)}",
        )
    image_bytes = await file.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image is {len(image_bytes) / 1024 / 1024:.1f} MB; max is "
                   f"{MAX_IMAGE_BYTES // 1024 // 1024} MB.",
        )
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file.")

    # Upload to volume
    filename = f"{uuid.uuid4().hex}.{ext}"
    image_path = f"{PRODUCT_IMAGES_VOLUME_PATH}/{filename}"
    try:
        w = get_client()
        w.files.upload(image_path, io.BytesIO(image_bytes), overwrite=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Volume upload failed: {exc}")

    # Vision extraction
    extracted: dict = {}
    try:
        allowed = _load_allowed_lists()
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            brand_list=", ".join(allowed["brands"]) or "(any)",
            category_list=", ".join(allowed["categories"]) or "(any)",
        )
        mime = "jpeg" if ext == "jpg" else ext
        data_uri = f"data:image/{mime};base64,{base64.b64encode(image_bytes).decode()}"

        # Vision content blocks aren't supported by SDK's serving_endpoints.query
        # (ChatMessage.content is str-only), so POST directly to the invocations URL
        # using the SDK's auth headers.
        headers = w.config.authenticate()
        invocations_url = (
            f"{w.config.host.rstrip('/')}/serving-endpoints/{VISION_ENDPOINT}/invocations"
        )
        body = {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }],
            "max_tokens": 1500,
            "temperature": 0.1,
        }
        http_resp = requests.post(invocations_url, headers=headers, json=body, timeout=120)
        http_resp.raise_for_status()
        resp = http_resp.json()

        content = resp.get("choices", [{}])[0].get("message", {}).get("content")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )

        if isinstance(content, str) and content.strip():
            text = content.strip()
            # Strip markdown fences if the model added them despite instructions
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
                text = text.strip()
            try:
                extracted = json.loads(text)
            except json.JSONDecodeError:
                extracted = {}
            if extracted:
                extracted = _snap_to_allowed(extracted, allowed)
    except Exception as exc:
        # Image is already uploaded; surface a soft failure so user can fill manually
        return {
            "image_path": image_path,
            "extracted": {},
            "error": f"Extraction failed: {exc}",
        }

    return {"image_path": image_path, "extracted": extracted}


@app.post("/api/new-products", status_code=201)
def create_new_product(payload: NewProductCreate):
    """Insert a new product into the new_products table and return it."""
    try:
        # Derive next ID from max existing ID (NP101 → NP102)
        id_rows = execute_sql(
            f"SELECT MAX(CAST(REGEXP_REPLACE(new_product_id, '[^0-9]', '') AS INT)) AS max_num "
            f"FROM {CATALOG}.{SCHEMA}.new_products"
        )
        max_num = int(id_rows[0]["max_num"]) if id_rows and id_rows[0].get("max_num") else 100
        new_id = f"NP{max_num + 1}"

        # Auto-build description if not provided
        desc = payload.description or (
            f"{payload.title} is a "
            f"{payload.material.lower() if payload.material else 'luxurious'} "
            f"{payload.subcategory.lower()} designed for "
            f"{payload.fit.lower()} skin types. "
            f"Formulated for {payload.season.lower()} use, this "
            f"{payload.category.lower()} product from {payload.brand} "
            f"delivers targeted beauty benefits for {payload.gender.lower()} consumers."
        )

        def esc(v: str) -> str:
            return v.replace("'", "''")

        color_sql      = f"'{esc(payload.color)}'"      if payload.color      else "NULL"
        material_sql   = f"'{esc(payload.material)}'"   if payload.material   else "NULL"
        image_path_sql = f"'{esc(payload.image_path)}'" if payload.image_path else "NULL"

        execute_sql(f"""
            INSERT INTO {CATALOG}.{SCHEMA}.new_products
                (new_product_id, brand, title, category, subcategory,
                 gender, season, fit, price_tier, price_usd,
                 color, material, description, image_path)
            VALUES
                ('{new_id}', '{esc(payload.brand)}', '{esc(payload.title)}',
                 '{payload.category}', '{payload.subcategory}',
                 '{payload.gender}', '{payload.season}', '{payload.fit}',
                 '{payload.price_tier}', {payload.price_usd},
                 {color_sql}, {material_sql}, '{esc(desc)}', {image_path_sql})
        """)

        # Find top-3 similar reference products and save blend ratios
        _compute_and_save_blend_ratios(new_id)

        return {
            "id":          new_id,
            "name":        payload.title,
            "description": desc,
            "category":    payload.category,
            "subcategory": payload.subcategory,
            "price_usd":   payload.price_usd,
            "brand":       payload.brand,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/reference-products/{product_id}")
def get_reference_products(product_id: str):
    """
    Return matched reference products for a given new product, including
    similarity scores and blend ratios (normalized per query product to sum to 100%).

    If no blend ratios exist for this product yet, automatically runs
    ai_similarity() against the product catalog to find the top-3 matches,
    saves them to lookup_blend_ratios, then returns the results.
    """
    badge_colors = ["#2563EB", "#3B82F6", "#60A5FA", "#93C5FD", "#BFDBFE"]
    try:
        _validate_product_id(product_id)
        rows = execute_sql(reference_products_sql(product_id))

        if not rows:
            print(f"  No blend ratios for {product_id} — running ai_similarity() …")
            _compute_and_save_blend_ratios(product_id)
            rows = execute_sql(reference_products_sql(product_id))

        return [
            {
                "product_id": r["product_id"],
                "name": r["name"],
                "description": r["description"],
                "match_score": int(r["match_score"]) if r.get("match_score") else 0,
                "blend_ratio": float(r["blend_ratio"]) if r.get("blend_ratio") else 0.0,
                "badge_color": badge_colors[i % len(badge_colors)],
                "slider_color": badge_colors[i % len(badge_colors)],
            }
            for i, r in enumerate(rows)
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/run-demand")
def run_demand(payload: RunDemandRequest):
    """
    Compute a 6-month demand forecast for the selected new product.

    Uses reference product monthly actuals weighted by the provided blend ratios
    to compute a blended temporal shape, then scales by a blended 6-month unit target.
    """
    product_id = payload.product_id
    weights = {w.product_id: w.weight for w in payload.weights}

    if not weights:
        raise HTTPException(status_code=400, detail="At least one reference product weight is required.")

    try:
        _validate_product_id(product_id)
        for pid in weights:
            _validate_product_id(pid)
        ref_ids = list(weights.keys())

        # Monthly actuals + full scale features for reference products
        monthly_rows = execute_sql(monthly_actuals_sql(ref_ids))
        full_scale_rows = execute_sql(full_scale_features_sql(ref_ids))

        # New product attributes for feature assembly
        np_rows = execute_sql(new_product_info_sql(product_id))
        new_product_row = np_rows[0] if np_rows else {}

        # 6-month unit target from the serving endpoint model
        units_target = payload.units_target
        if units_target is None:
            units_target = predict_units_target(
                product_id, weights, full_scale_rows, new_product_row
            )

        # Blended temporal shape
        shape = compute_blended_signature(monthly_rows, weights)

        # Average ai_similarity as confidence metric
        sim_rows = execute_sql(confidence_sql(product_id))
        confidence = float(sim_rows[0]["avg_sim"]) if sim_rows and sim_rows[0].get("avg_sim") else 0.75

        # Monthly forecast
        monthly_forecast = [
            {
                "month": int(row["normalized_month"]) + 1,
                "units": max(0, round(units_target * row["pct"])),
                "pct": round(float(row["pct"]) * 100, 1),
            }
            for row in shape
        ]

        peak = max(monthly_forecast, key=lambda x: x["units"], default={"month": 1, "units": 0})
        total_units = sum(r["units"] for r in monthly_forecast)

        return {
            "status": "success",
            "product_id": product_id,
            "monthly_forecast": monthly_forecast,
            "total_6m_units": total_units,
            "blended_6m_target": round(units_target),
            "confidence": round(confidence, 4),
            "peak_month": peak["month"],
            "peak_units": peak["units"],
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/run-allocation")
def run_allocation(payload: RunAllocationRequest):
    """
    Compute store-level inventory allocation for a new product.

    Algorithm:
    1. Fetch blend ratios for the new product (reuses lookup_blend_ratios).
    2. Fetch per-store historical sales for the top-3 reference products.
    3. Compute weighted affinity per store using the same blend ratios.
    4. Adjust by store foot traffic and inventory capacity.
    5. Normalize to allocation weights summing to 1.
    6. Multiply by total_units, round, resolve remainder to largest-fraction stores.
    """
    from collections import defaultdict

    product_id  = payload.new_product_id
    total_units = payload.total_units

    if total_units <= 0:
        raise HTTPException(status_code=400, detail="total_units must be > 0")
    _validate_product_id(product_id)

    try:
        # Step 1: Get blend ratios
        blend_rows = execute_sql(blend_ratios_for_product_sql(product_id))
        if not blend_rows:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No reference products found for {product_id}. "
                    f"Run scripts/02-create-blend-ratios.py first."
                ),
            )

        weights = {r["matched_product_id"]: float(r["blend_ratio"]) for r in blend_rows}
        total_w = sum(weights.values()) or 1.0
        norm_w  = {pid: w / total_w for pid, w in weights.items()}

        # Step 2: Fetch store sales for reference products
        ref_ids     = list(weights.keys())
        sales_rows  = execute_sql(store_sales_sql(ref_ids))
        stores_rows = execute_sql(stores_sql())

        # Step 3: Compute weighted affinity per store
        affinity: dict = defaultdict(float)
        for row in sales_rows:
            sid   = row["store_id"]
            pid   = row["item_id"]
            units = float(row["total_units"])
            affinity[sid] += norm_w.get(pid, 0.0) * units

        # Step 4: Adjust by foot traffic and inventory capacity
        avg_ft = (
            sum(float(s["foot_traffic_monthly_k"]) for s in stores_rows) / len(stores_rows)
            if stores_rows else 1.0
        )
        store_meta = {s["store_id"]: s for s in stores_rows}
        adjusted: dict = {}
        for sid, aff in affinity.items():
            meta = store_meta.get(sid)
            if not meta:
                adjusted[sid] = aff
                continue
            ft_factor  = float(meta["foot_traffic_monthly_k"]) / avg_ft
            cap_factor = float(meta["inventory_capacity_pct"])
            adjusted[sid] = aff * ft_factor * cap_factor

        # Ensure all stores are represented (zero if no sales history)
        for s in stores_rows:
            if s["store_id"] not in adjusted:
                adjusted[s["store_id"]] = 0.0

        # Step 5: Normalize weights
        total_adj = sum(adjusted.values()) or 1.0
        alloc_w   = {sid: v / total_adj for sid, v in adjusted.items()}

        # Step 6: Allocate units and resolve rounding remainder (Hamilton method)
        raw_alloc = {sid: alloc_w[sid] * total_units for sid in alloc_w}
        floored   = {sid: int(v) for sid, v in raw_alloc.items()}
        remainder = total_units - sum(floored.values())
        fractions = sorted(
            [(sid, raw_alloc[sid] - floored[sid]) for sid in floored],
            key=lambda x: x[1],
            reverse=True,
        )
        for i in range(int(remainder)):
            floored[fractions[i][0]] += 1

        # Step 7: Build response
        result = []
        for s in stores_rows:
            sid = s["store_id"]
            result.append({
                "store_id":          sid,
                "store_name":        s["store_name"],
                "city":              s["city"],
                "state":             s["state"],
                "lat":               float(s["lat"]),
                "lng":               float(s["lng"]),
                "allocated_units":   floored.get(sid, 0),
                "affinity_score":    round(affinity.get(sid, 0.0), 4),
                "allocation_weight": round(alloc_w.get(sid, 0.0) * 100, 2),
            })

        result.sort(key=lambda x: x["allocated_units"], reverse=True)

        return {
            "status":         "success",
            "new_product_id": product_id,
            "total_units":    total_units,
            "allocations":    result,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/genie/chat")
def genie_chat(payload: GenieChatRequest):
    """
    Proxy a message to the Databricks Genie 'New Product Forecasting Analysis' room.
    Starts a new conversation if no conversation_id is provided, otherwise continues it.
    Polls until the Genie response is complete and returns the answer text.
    """
    import time as _time

    w = get_client()

    try:
        if payload.conversation_id:
            resp = w.api_client.do(
                "POST",
                f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{payload.conversation_id}/messages",
                body={"content": payload.message},
            )
        else:
            resp = w.api_client.do(
                "POST",
                f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/start-conversation",
                body={"content": payload.message},
            )

        conversation_id = (
            resp.get("conversation_id")
            or (resp.get("conversation") or {}).get("id", "")
        )
        message_id = (
            resp.get("message_id")
            or (resp.get("message") or {}).get("id", "")
        )

        # Poll until the message reaches a terminal state (max 90 s)
        terminal = {"COMPLETED", "FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED"}
        msg_resp = resp.get("message") or {}
        deadline = _time.time() + 90
        while _time.time() < deadline and msg_resp.get("status") not in terminal:
            _time.sleep(2)
            msg_resp = w.api_client.do(
                "GET",
                f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{conversation_id}/messages/{message_id}",
            )

        status = msg_resp.get("status", "UNKNOWN")
        attachments = msg_resp.get("attachments") or []

        answer_text = ""
        sql_query = None
        for att in attachments:
            if att.get("text"):
                answer_text = att["text"].get("content", "")
            if att.get("query"):
                q = att["query"]
                sql_query = q.get("query")
                if not answer_text:
                    answer_text = q.get("description", "")

        if status == "FAILED":
            answer_text = "Genie was unable to answer that question. Please try rephrasing."
        elif not answer_text:
            answer_text = "No answer returned. The query may have timed out — please try again."

        return {
            "answer": answer_text,
            "conversation_id": conversation_id,
            "sql_query": sql_query,
            "status": status,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
