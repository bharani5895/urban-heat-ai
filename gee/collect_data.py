"""
Urban Heat AI — Phase 1: Data Collection via Google Earth Engine
Fetches LST, NDVI, NDBI, Albedo, LULC for any bounding box
Usage: python collect_data.py --city coimbatore
"""

import ee
import pandas as pd
import numpy as np
import argparse
import os
import json

# ─────────────────────────────────────────────
# CITY PRESETS (for training data collection)
# ─────────────────────────────────────────────
CITY_PRESETS = {
    "coimbatore": [76.89, 10.95, 77.10, 11.10],
    "chennai":    [80.18, 12.95, 80.32, 13.15],
    "delhi":      [76.84, 28.40, 77.35, 28.88],
    "ahmedabad":  [72.47, 22.95, 72.68, 23.12],
    "bengaluru":  [77.49, 12.85, 77.72, 13.08],
}

DATE_START = "2023-03-01"
DATE_END   = "2023-06-30"

# ─────────────────────────────────────────────
# INITIALIZE GEE
# ─────────────────────────────────────────────
def init_gee():
    try:
        ee.Initialize(project='urban-heat-ai-500417')
        print("✅ GEE initialized successfully")
    except Exception:
        ee.Authenticate()
        ee.Initialize(project='urban-heat-ai-500417')
        print("✅ GEE authenticated and initialized")


# ─────────────────────────────────────────────
# COMPUTE LST
# ─────────────────────────────────────────────
def compute_lst(image):
    thermal = image.select('ST_B10').multiply(0.00341802).add(149.0)
    lst_celsius = thermal.subtract(273.15).rename('LST')
    return image.addBands(lst_celsius)


# ─────────────────────────────────────────────
# DOWNLOAD ee.FeatureCollection → pandas DataFrame
# (bypasses buggy geemap.ee_to_df)
# ─────────────────────────────────────────────
def fc_to_df(fc):
    """Convert Earth Engine FeatureCollection to pandas DataFrame"""
    # Get all features as a list of dicts
    features = fc.getInfo()['features']
    rows = []
    for f in features:
        props = f['properties']
        # Also extract lat/lon from geometry
        if f.get('geometry') and f['geometry'].get('coordinates'):
            coords = f['geometry']['coordinates']
            props['longitude'] = coords[0]
            props['latitude']  = coords[1]
        rows.append(props)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# COLLECT DATA FOR ONE CITY
# ─────────────────────────────────────────────
def collect_training_data(city_name, bbox, output_dir="data/raw"):
    print(f"\n🛰️  Collecting data for: {city_name.upper()}")
    print(f"   BBox: {bbox}")

    region = ee.Geometry.Rectangle(bbox)

    # ── LST ──────────────────────────────────
    lst_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
               .filterBounds(region)
               .filterDate(DATE_START, DATE_END)
               .filter(ee.Filter.lt('CLOUD_COVER', 10))
               .map(compute_lst)
               .select('LST')
               .median())

    # ── NDVI ─────────────────────────────────
    def add_ndvi(image):
        return image.addBands(
            image.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI'))

    ndvi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(DATE_START, DATE_END)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndvi)
                .select('NDVI')
                .median())

    # ── NDBI ─────────────────────────────────
    def add_ndbi(image):
        return image.addBands(
            image.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI'))

    ndbi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(DATE_START, DATE_END)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndbi)
                .select('NDBI')
                .median())

    # ── ALBEDO ───────────────────────────────
    def add_albedo(image):
        albedo = (image.select('SR_B2').multiply(0.356)
                  .add(image.select('SR_B4').multiply(0.130))
                  .add(image.select('SR_B5').multiply(0.373))
                  .add(image.select('SR_B6').multiply(0.085))
                  .add(image.select('SR_B7').multiply(0.072))
                  .subtract(0.0018)
                  .multiply(0.0000275).add(-0.2)
                  .rename('ALBEDO'))
        return image.addBands(albedo)

    albedo_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                  .filterBounds(region)
                  .filterDate(DATE_START, DATE_END)
                  .filter(ee.Filter.lt('CLOUD_COVER', 10))
                  .map(add_albedo)
                  .select('ALBEDO')
                  .median())

    # ── LULC ─────────────────────────────────
    lulc_img = (ee.ImageCollection('ESA/WorldCover/v200')
                .first()
                .clip(region)
                .rename('LULC'))

    # ── NDMI ─────────────────────────────────
    def add_ndmi(image):
        return image.addBands(
            image.normalizedDifference(['SR_B5', 'SR_B6']).rename('NDMI'))

    ndmi_img = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                .filterBounds(region)
                .filterDate(DATE_START, DATE_END)
                .filter(ee.Filter.lt('CLOUD_COVER', 10))
                .map(add_ndmi)
                .select('NDMI')
                .median())

    # ── STACK ALL BANDS ──────────────────────
    stacked = (lst_img
               .addBands(ndvi_img)
               .addBands(ndbi_img)
               .addBands(albedo_img)
               .addBands(lulc_img)
               .addBands(ndmi_img))

    # ── SAMPLE POINTS ────────────────────────
    print("   📍 Sampling 2000 points...")
    samples = stacked.sample(
        region=region,
        scale=30,
        numPixels=2000,
        seed=42,
        geometries=True
    )

    # ── DOWNLOAD ─────────────────────────────
    print("   📥 Downloading to local CSV...")
    df = fc_to_df(samples)
    df['city'] = city_name
    df.dropna(inplace=True)

    os.makedirs(output_dir, exist_ok=True)
    out_path = f"{output_dir}/{city_name}_features.csv"
    df.to_csv(out_path, index=False)
    print(f"   ✅ Saved: {out_path} ({len(df)} rows)")

    return df


# ─────────────────────────────────────────────
# COLLECT ALL CITIES
# ─────────────────────────────────────────────
def collect_all_cities():
    all_dfs = []
    for city, bbox in CITY_PRESETS.items():
        try:
            df = collect_training_data(city, bbox)
            all_dfs.append(df)
        except Exception as e:
            print(f"   ⚠️  Failed for {city}: {e}")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.dropna(inplace=True)

    os.makedirs("data/processed", exist_ok=True)
    combined.to_csv("data/processed/training_data.csv", index=False)

    print(f"\n✅ Combined dataset: {len(combined)} rows")
    print(f"   Columns: {list(combined.columns)}")
    print(f"   Saved to: data/processed/training_data.csv")

    return combined


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default="coimbatore",
                        help="City name or 'all' to collect all training cities")
    args = parser.parse_args()

    init_gee()

    if args.city == "all":
        collect_all_cities()
    elif args.city in CITY_PRESETS:
        collect_training_data(args.city, CITY_PRESETS[args.city])
    else:
        print(f"❌ Unknown city: {args.city}")
        print(f"   Available: {list(CITY_PRESETS.keys())}")
