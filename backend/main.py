"""
Urban Heat AI — Phase 3: FastAPI Backend
Endpoints:
  POST /analyze  → takes bbox, returns heatmap + causes + interventions
  GET  /health   → health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import ee
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Urban Heat AI", version="1.0.0")

# ─────────────────────────────────────────────
# CORS — allow React frontend to call this API
# ─────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# LOAD MODELS ON STARTUP
# ─────────────────────────────────────────────
MODELS_DIR = "models/saved"

print("🔄 Loading models...")
heat_predictor          = joblib.load(f"{MODELS_DIR}/heat_predictor.pkl")
cause_classifier        = joblib.load(f"{MODELS_DIR}/cause_classifier.pkl")
cause_le                = joblib.load(f"{MODELS_DIR}/cause_label_encoder.pkl")
intervention_recommender= joblib.load(f"{MODELS_DIR}/intervention_recommender.pkl")
intervention_le         = joblib.load(f"{MODELS_DIR}/intervention_label_encoder.pkl")
delta_t_map             = joblib.load(f"{MODELS_DIR}/delta_t_map.pkl")
print("✅ All models loaded")

# ─────────────────────────────────────────────
# INITIALIZE GEE
# ─────────────────────────────────────────────
def init_gee():
    try:
        ee.Initialize(project='urban-heat-ai-500417')
    except Exception:
        ee.Authenticate()
        ee.Initialize(project='urban-heat-ai-500417')

init_gee()
print("✅ GEE initialized")

# ─────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    bbox: list           # [west, south, east, north]
    date_start: str = "2023-03-01"
    date_end:   str = "2023-06-30"

class HotspotPoint(BaseModel):
    latitude:     float
    longitude:    float
    lst:          float
    ndvi:         float
    ndbi:         float
    albedo:       float
    lulc:         int
    ndmi:         float
    heat_cause:   str
    intervention: str
    delta_t:      float
    severity:     str    # low / medium / high / critical

class AnalyzeResponse(BaseModel):
    total_points:     int
    hotspot_count:    int
    avg_lst:          float
    max_lst:          float
    hotspots:         list
    summary:          dict
    top_intervention: str
    top_delta_t:      float

# ─────────────────────────────────────────────
# GEE DATA FETCH
# ─────────────────────────────────────────────
def fetch_gee_data(bbox: list, date_start: str, date_end: str) -> pd.DataFrame:
    region = ee.Geometry.Rectangle(bbox)

    # LST
    def compute_lst(image):
        thermal = image.select('ST_B10').multiply(0.00341802).add(149.0)
        return image.addBands(thermal.subtract(273.15).rename('LST'))

    lst_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
               .filterBounds(region)
               .filterDate(date_start, date_end)
               .filter(ee.Filter.lt('CLOUD_COVER', 10))
               .map(compute_lst)
               .select('LST')
               .median())

    # NDVI
    def add_ndvi(img):
        return img.addBands(img.normalizedDifference(['SR_B5','SR_B4']).rename('NDVI'))

    ndvi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(date_start, date_end)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndvi).select('NDVI').median())

    # NDBI
    def add_ndbi(img):
        return img.addBands(img.normalizedDifference(['SR_B6','SR_B5']).rename('NDBI'))

    ndbi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(date_start, date_end)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndbi).select('NDBI').median())

    # ALBEDO
    def add_albedo(img):
        albedo = (img.select('SR_B2').multiply(0.356)
                  .add(img.select('SR_B4').multiply(0.130))
                  .add(img.select('SR_B5').multiply(0.373))
                  .add(img.select('SR_B6').multiply(0.085))
                  .add(img.select('SR_B7').multiply(0.072))
                  .subtract(0.0018)
                  .multiply(0.0000275).add(-0.2)
                  .rename('ALBEDO'))
        return img.addBands(albedo)

    albedo_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                  .filterBounds(region)
                  .filterDate(date_start, date_end)
                  .filter(ee.Filter.lt('CLOUD_COVER', 10))
                  .map(add_albedo).select('ALBEDO').median())

    # LULC
    lulc_img = (ee.ImageCollection('ESA/WorldCover/v200')
                .first().clip(region).rename('LULC'))

    # NDMI
    def add_ndmi(img):
        return img.addBands(img.normalizedDifference(['SR_B5','SR_B6']).rename('NDMI'))

    ndmi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(date_start, date_end)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndmi).select('NDMI').median())

    # Stack
    stacked = (lst_img
               .addBands(ndvi_img)
               .addBands(ndbi_img)
               .addBands(albedo_img)
               .addBands(lulc_img)
               .addBands(ndmi_img))

    # Sample
    samples = stacked.sample(
        region=region,
        scale=30,
        numPixels=1000,
        seed=42,
        geometries=True
    )

    # Convert to DataFrame
    features = samples.getInfo()['features']
    rows = []
    for f in features:
        props = f['properties']
        if f.get('geometry') and f['geometry'].get('coordinates'):
            coords = f['geometry']['coordinates']
            props['longitude'] = coords[0]
            props['latitude']  = coords[1]
        rows.append(props)

    df = pd.DataFrame(rows)
    df.dropna(inplace=True)
    return df


# ─────────────────────────────────────────────
# SEVERITY LABEL
# ─────────────────────────────────────────────
def get_severity(lst: float) -> str:
    if lst < 30:   return "normal"
    if lst < 35:   return "low"
    if lst < 40:   return "medium"
    if lst < 45:   return "high"
    return "critical"


# ─────────────────────────────────────────────
# MAIN ANALYZE ENDPOINT
# ─────────────────────────────────────────────
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    try:
        # 1. Fetch live satellite data
        df = fetch_gee_data(req.bbox, req.date_start, req.date_end)

        if df.empty:
            raise HTTPException(status_code=404,
                                detail="No satellite data found for this region/date range")

        FEATURES = ['NDVI', 'NDBI', 'ALBEDO', 'NDMI', 'LULC']

        # Check all features present
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            raise HTTPException(status_code=422,
                                detail=f"Missing features in GEE data: {missing}")

        X = df[FEATURES]

        # 2. Predict LST
        df['lst_predicted'] = heat_predictor.predict(X)

        # Use actual LST if available, else predicted
        lst_col = 'LST' if 'LST' in df.columns else 'lst_predicted'

        # 3. Classify cause (only for hot pixels)
        hot_mask = df[lst_col] >= 35
        df['heat_cause']   = 'normal'
        df['intervention'] = 'none'
        df['delta_t']      = 0.0

        if hot_mask.sum() > 0:
            hot_X = df.loc[hot_mask, FEATURES]

            cause_encoded = cause_classifier.predict(hot_X)
            df.loc[hot_mask, 'heat_cause'] = cause_le.inverse_transform(cause_encoded)

            hot_X_with_lst = df.loc[hot_mask, FEATURES + [lst_col]]
            hot_X_with_lst = hot_X_with_lst.rename(columns={lst_col: 'LST'})
            interv_encoded = intervention_recommender.predict(hot_X_with_lst)
            df.loc[hot_mask, 'intervention'] = intervention_le.inverse_transform(interv_encoded)
            df.loc[hot_mask, 'delta_t'] = df.loc[hot_mask, 'intervention'].map(
                lambda x: delta_t_map.get(x, 0.0))

        # 4. Add severity
        df['severity'] = df[lst_col].apply(get_severity)

        # 5. Build response
        hotspot_df = df[df[lst_col] >= 35].copy()

        hotspots = []
        for _, row in hotspot_df.iterrows():
            hotspots.append({
                "latitude":     round(float(row.get('latitude', 0)), 6),
                "longitude":    round(float(row.get('longitude', 0)), 6),
                "lst":          round(float(row[lst_col]), 2),
                "ndvi":         round(float(row['NDVI']), 4),
                "ndbi":         round(float(row['NDBI']), 4),
                "albedo":       round(float(row['ALBEDO']), 4),
                "lulc":         int(row['LULC']),
                "ndmi":         round(float(row['NDMI']), 4),
                "heat_cause":   str(row['heat_cause']),
                "intervention": str(row['intervention']),
                "delta_t":      round(float(row['delta_t']), 2),
                "severity":     str(row['severity']),
            })

        # Summary stats
        cause_counts = df[df['heat_cause'] != 'normal']['heat_cause'].value_counts().to_dict()
        interv_counts = df[df['intervention'] != 'none']['intervention'].value_counts().to_dict()

        top_intervention = max(interv_counts, key=interv_counts.get) if interv_counts else "none"
        top_delta_t = delta_t_map.get(top_intervention, 0.0)

        return AnalyzeResponse(
            total_points=len(df),
            hotspot_count=len(hotspot_df),
            avg_lst=round(float(df[lst_col].mean()), 2),
            max_lst=round(float(df[lst_col].max()), 2),
            hotspots=hotspots,
            summary={
                "causes":        cause_counts,
                "interventions": interv_counts,
            },
            top_intervention=top_intervention,
            top_delta_t=top_delta_t,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
from backend.agent import analyze_hotspot

@app.post("/agent")
async def agent_analyze(hotspot: dict):
    try:
        result = analyze_hotspot(hotspot)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
