\# 🌡️ Urban Heat AI

\### Bharatiya Antariksh Hackathon 2026 — Problem Statement 1



An AI/ML-powered geospatial system to identify urban heat stress hotspots, 

quantify key drivers of urban heating, and generate optimized cooling interventions.



\## 🚀 Features

\- Select any region on the map → live satellite analysis

\- Real Google Earth Engine data (LST, NDVI, NDBI, Albedo, LULC)

\- 3 trained ML models (XGBoost + Random Forest)

\- AI Agent explains WHY each hotspot is hot

\- Ranked cooling interventions with estimated ΔT (°C)



\## 🛠️ Tech Stack

\- \*\*Frontend\*\*: React + Leaflet

\- \*\*Backend\*\*: FastAPI (Python)

\- \*\*ML Models\*\*: XGBoost, Scikit-learn

\- \*\*Satellite Data\*\*: Google Earth Engine

\- \*\*AI Agent\*\*: Google Gemini



\## ⚙️ Setup

```bash

\# Backend

pip install -r requirements.txt

uvicorn backend.main:app --reload --port 8000



\# Frontend

cd frontend

npm install

npm start

```



\## 📊 ML Models

| Model | Algorithm | Purpose |

|---|---|---|

| Heat Predictor | XGBoost | Predicts LST for any pixel |

| Cause Classifier | Random Forest | Classifies why hotspot is hot |

| Intervention Recommender | Random Forest | Recommends best cooling action |

