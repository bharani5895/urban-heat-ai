"""
Urban Heat AI — Phase 2: ML Model Training
Trains 3 models:
  1. Heat Intensity Predictor   → XGBoost Regression (predicts LST)
  2. Cause Classifier           → Random Forest (why is it hot?)
  3. Intervention Recommender   → Random Forest (what to do?)
Usage: python models/train_models.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (mean_squared_error, r2_score,
                             classification_report, accuracy_score)
from xgboost import XGBRegressor

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH   = "data/processed/training_data.csv"
MODELS_DIR  = "models/saved"
PLOTS_DIR   = "models/plots"

FEATURES = ['NDVI', 'NDBI', 'ALBEDO', 'NDMI', 'LULC']
TARGET   = 'LST'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)


# ─────────────────────────────────────────────
# STEP 1: LOAD & CLEAN DATA
# ─────────────────────────────────────────────
def load_data():
    print(" Loading training data...")
    df = pd.read_csv(DATA_PATH)
    print(f"   Raw rows: {len(df)}")

    # Drop nulls
    df.dropna(subset=FEATURES + [TARGET], inplace=True)

    # Remove outliers (LST between 10°C and 60°C is realistic)
    df = df[(df['LST'] >= 10) & (df['LST'] <= 60)]

    # Remove extreme NDVI outliers
    df = df[(df['NDVI'] >= -1) & (df['NDVI'] <= 1)]

    print(f"   Clean rows: {len(df)}")
    print(f"   LST range: {df['LST'].min():.1f}°C — {df['LST'].max():.1f}°C")
    print(f"   Cities: {df['city'].unique().tolist()}")

    return df


# ─────────────────────────────────────────────
# STEP 2: ENGINEER CAUSE LABELS
# Physics-informed rules to label WHY a pixel is hot
# ─────────────────────────────────────────────
def engineer_cause_labels(df):
    """
    Assigns a heat cause category to each pixel based on feature thresholds.
    These thresholds are grounded in urban heat island literature.
    """
    conditions = []

    for _, row in df.iterrows():
        ndvi   = row['NDVI']
        ndbi   = row['NDBI']
        albedo = row['ALBEDO']
        ndmi   = row['NDMI']
        lulc   = row['LULC']
        lst    = row['LST']

        # Only label pixels that are actually hot (above median)
        cause = 'normal'

        if lst >= 35:
            if ndbi > 0.1 and ndvi < 0.1:
                cause = 'high_built_up'        # Dense concrete, no greenery
            elif ndvi < 0.05:
                cause = 'no_vegetation'         # Bare land, no trees
            elif albedo < 0.15:
                cause = 'low_albedo'            # Dark roofs absorbing heat
            elif lulc == 50 and ndmi < -0.1:
                cause = 'urban_dry'             # Urban + dry conditions
            elif ndbi > 0.05:
                cause = 'moderate_built_up'     # Moderate urban density
            else:
                cause = 'atmospheric'           # General heat

        conditions.append(cause)

    df['heat_cause'] = conditions
    print(f"\n   Heat cause distribution:")
    print(df['heat_cause'].value_counts().to_string())
    return df


# ─────────────────────────────────────────────
# STEP 3: ENGINEER INTERVENTION LABELS
# What intervention is best for each cause?
# ─────────────────────────────────────────────
def engineer_intervention_labels(df):
    """
    Maps heat cause → best cooling intervention.
    Also estimates delta_T (temperature reduction in °C).
    Based on published urban cooling studies.
    """
    intervention_map = {
        'high_built_up':    ('green_roofs',    2.5),
        'no_vegetation':    ('urban_greening', 2.8),
        'low_albedo':       ('cool_roofs',     1.8),
        'urban_dry':        ('water_bodies',   3.2),
        'moderate_built_up':('tree_canopy',    2.0),
        'atmospheric':      ('urban_greening', 1.5),
        'normal':           ('none',           0.0),
    }

    df['intervention']  = df['heat_cause'].map(lambda x: intervention_map[x][0])
    df['delta_T']       = df['heat_cause'].map(lambda x: intervention_map[x][1])

    print(f"\n   Intervention distribution:")
    print(df['intervention'].value_counts().to_string())
    return df


# ─────────────────────────────────────────────
# MODEL 1: HEAT INTENSITY PREDICTOR (XGBoost)
# Predicts LST from satellite features
# ─────────────────────────────────────────────
def train_heat_predictor(df):
    print("\n" + "="*50)
    print(" MODEL 1: Heat Intensity Predictor (XGBoost)")
    print("="*50)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )

    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"    RMSE : {rmse:.2f}°C")
    print(f"    R²   : {r2:.4f}")

    # Feature importance plot
    plt.figure(figsize=(8, 5))
    feat_imp = pd.Series(model.feature_importances_, index=FEATURES)
    feat_imp.sort_values().plot(kind='barh', color='tomato')
    plt.title('Heat Predictor — Feature Importance')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/heat_predictor_importance.png', dpi=150)
    plt.close()

    # Actual vs Predicted plot
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual LST (°C)')
    plt.ylabel('Predicted LST (°C)')
    plt.title(f'Heat Predictor — Actual vs Predicted (R²={r2:.3f})')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/heat_predictor_actual_vs_pred.png', dpi=150)
    plt.close()

    # Save model
    joblib.dump(model, f'{MODELS_DIR}/heat_predictor.pkl')
    print(f"    Saved: {MODELS_DIR}/heat_predictor.pkl")

    return model


# ─────────────────────────────────────────────
# MODEL 2: CAUSE CLASSIFIER (Random Forest)
# Classifies WHY a hotspot is hot
# ─────────────────────────────────────────────
def train_cause_classifier(df):
    print("\n" + "="*50)
    print(" MODEL 2: Cause Classifier (Random Forest)")
    print("="*50)

    # Only train on hot pixels
    hot_df = df[df['heat_cause'] != 'normal'].copy()
    print(f"   Training on {len(hot_df)} hot pixels")

    le = LabelEncoder()
    hot_df['cause_encoded'] = le.fit_transform(hot_df['heat_cause'])

    X = hot_df[FEATURES]
    y = hot_df['cause_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"    Accuracy: {acc:.4f}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Save model + label encoder
    joblib.dump(model, f'{MODELS_DIR}/cause_classifier.pkl')
    joblib.dump(le,    f'{MODELS_DIR}/cause_label_encoder.pkl')
    print(f"    Saved: {MODELS_DIR}/cause_classifier.pkl")

    return model, le


# ─────────────────────────────────────────────
# MODEL 3: INTERVENTION RECOMMENDER (Random Forest)
# Recommends best cooling intervention + delta_T
# ─────────────────────────────────────────────
def train_intervention_recommender(df):
    print("\n" + "="*50)
    print(" MODEL 3: Intervention Recommender (Random Forest)")
    print("="*50)

    hot_df = df[df['intervention'] != 'none'].copy()
    print(f"   Training on {len(hot_df)} hot pixels")

    le = LabelEncoder()
    hot_df['intervention_encoded'] = le.fit_transform(hot_df['intervention'])

    X = hot_df[FEATURES + ['LST']]
    y = hot_df['intervention_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"    Accuracy: {acc:.4f}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Save
    joblib.dump(model, f'{MODELS_DIR}/intervention_recommender.pkl')
    joblib.dump(le,    f'{MODELS_DIR}/intervention_label_encoder.pkl')
    print(f"    Saved: {MODELS_DIR}/intervention_recommender.pkl")

    # Also save delta_T lookup table
    delta_t_map = {
        'green_roofs':    2.5,
        'urban_greening': 2.8,
        'cool_roofs':     1.8,
        'water_bodies':   3.2,
        'tree_canopy':    2.0,
    }
    joblib.dump(delta_t_map, f'{MODELS_DIR}/delta_t_map.pkl')
    print(f"    Saved: {MODELS_DIR}/delta_t_map.pkl")

    return model, le


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
def print_summary():
    print("\n" + "="*50)
    print(" ALL MODELS TRAINED SUCCESSFULLY")
    print("="*50)
    print(f"""
Saved models:
   models/saved/heat_predictor.pkl
   models/saved/cause_classifier.pkl
   models/saved/cause_label_encoder.pkl
   models/saved/intervention_recommender.pkl
   models/saved/intervention_label_encoder.pkl
   models/saved/delta_t_map.pkl

Saved plots:
   models/plots/heat_predictor_importance.png
   models/plots/heat_predictor_actual_vs_pred.png

Next step → Phase 3: Backend API (FastAPI)
    """)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    df = engineer_cause_labels(df)
    df = engineer_intervention_labels(df)

    train_heat_predictor(df)
    train_cause_classifier(df)
    train_intervention_recommender(df)

    print_summary()
