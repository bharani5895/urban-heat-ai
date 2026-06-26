"""
Urban Heat AI — Phase 5: AI Agent
Uses Gemini to explain WHY a hotspot is hot and WHAT to do about it
"""

import google.generativeai as genai
import os

# ─────────────────────────────────────────────
# CONFIGURE GEMINI
# ─────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # Replace with your key

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")


# ─────────────────────────────────────────────
# LULC CLASS NAMES
# ─────────────────────────────────────────────
LULC_NAMES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up / Urban",
    60: "Bare / Sparse vegetation",
    70: "Snow and Ice",
    80: "Water body",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}

CAUSE_DESCRIPTIONS = {
    "high_built_up":     "extremely high building density with minimal green space",
    "no_vegetation":     "complete absence of vegetation cover",
    "low_albedo":        "dark surfaces absorbing maximum solar radiation",
    "urban_dry":         "dry urban conditions with no moisture retention",
    "moderate_built_up": "moderate urban density with insufficient cooling",
    "atmospheric":       "combined atmospheric and surface heat accumulation",
}

INTERVENTION_DESCRIPTIONS = {
    "urban_greening": "planting trees and creating green corridors",
    "cool_roofs":     "applying reflective cool roof coatings",
    "green_roofs":    "installing vegetation on rooftops",
    "water_bodies":   "creating ponds or water features for evaporative cooling",
    "tree_canopy":    "expanding tree canopy cover along streets and open areas",
}


# ─────────────────────────────────────────────
# MAIN AGENT FUNCTION
# ─────────────────────────────────────────────
def analyze_hotspot(hotspot: dict) -> dict:
    """
    Takes a hotspot dict and returns AI explanation + ranked suggestions.
    hotspot keys: lst, ndvi, ndbi, albedo, lulc, ndmi, heat_cause, 
                  intervention, delta_t, severity, latitude, longitude
    """

    lulc_name    = LULC_NAMES.get(int(hotspot.get('lulc', 50)), 'Unknown')
    cause_desc   = CAUSE_DESCRIPTIONS.get(hotspot.get('heat_cause', ''), hotspot.get('heat_cause', ''))
    interv_desc  = INTERVENTION_DESCRIPTIONS.get(hotspot.get('intervention', ''), '')

    prompt = f"""
You are an expert urban climate scientist and city planner analyzing a heat stress hotspot 
detected by satellite imagery and AI models.

HOTSPOT DATA:
- Location: {hotspot.get('latitude', 0):.4f}°N, {hotspot.get('longitude', 0):.4f}°E
- Land Surface Temperature: {hotspot.get('lst', 0):.1f}°C (Severity: {hotspot.get('severity', 'high')})
- Land Use: {lulc_name}
- Vegetation Index (NDVI): {hotspot.get('ndvi', 0):.3f} (range: -1 to 1, higher = more green)
- Built-up Index (NDBI): {hotspot.get('ndbi', 0):.3f} (range: -1 to 1, higher = more concrete)
- Surface Albedo: {hotspot.get('albedo', 0):.3f} (range: 0 to 1, higher = more reflective)
- Moisture Index (NDMI): {hotspot.get('ndmi', 0):.3f} (range: -1 to 1, higher = more moisture)
- AI Detected Cause: {cause_desc}
- Recommended Intervention: {interv_desc}
- Estimated Temperature Reduction: {hotspot.get('delta_t', 0):.1f}°C

Please provide a response in this EXACT format:

WHY_HOT:
[2-3 sentences explaining why this specific location is a heat hotspot, referencing the actual data values above. Be specific and scientific but easy to understand.]

TOP_INTERVENTIONS:
1. [Intervention name] | [Estimated ΔT: X.X°C] | [One sentence explanation]
2. [Intervention name] | [Estimated ΔT: X.X°C] | [One sentence explanation]  
3. [Intervention name] | [Estimated ΔT: X.X°C] | [One sentence explanation]

URGENT_ACTION:
[One clear, specific action city planners should take immediately for this location]

IMPACT_SCORE:
[A score from 1-10 indicating how critical this hotspot is, with one sentence justification]
"""

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        return parse_agent_response(text, hotspot)

    except Exception as e:
        # Fallback to rule-based if Gemini fails
        return rule_based_fallback(hotspot)


# ─────────────────────────────────────────────
# PARSE GEMINI RESPONSE
# ─────────────────────────────────────────────
def parse_agent_response(text: str, hotspot: dict) -> dict:
    result = {
        "why_hot":          "",
        "interventions":    [],
        "urgent_action":    "",
        "impact_score":     0,
        "raw_response":     text,
    }

    lines = text.split('\n')
    current_section = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith('WHY_HOT:'):
            current_section = 'why_hot'
            content = line.replace('WHY_HOT:', '').strip()
            if content:
                result['why_hot'] = content
        elif line.startswith('TOP_INTERVENTIONS:'):
            current_section = 'interventions'
        elif line.startswith('URGENT_ACTION:'):
            current_section = 'urgent_action'
            content = line.replace('URGENT_ACTION:', '').strip()
            if content:
                result['urgent_action'] = content
        elif line.startswith('IMPACT_SCORE:'):
            current_section = 'impact_score'
            content = line.replace('IMPACT_SCORE:', '').strip()
            try:
                score = int(''.join(filter(str.isdigit, content.split('/')[0])))
                result['impact_score'] = min(max(score, 1), 10)
            except:
                result['impact_score'] = 7
        else:
            if current_section == 'why_hot' and not result['why_hot']:
                result['why_hot'] = line
            elif current_section == 'why_hot' and result['why_hot']:
                result['why_hot'] += ' ' + line
            elif current_section == 'interventions' and line[0].isdigit():
                parts = line.split('|')
                if len(parts) >= 3:
                    name   = parts[0].split('.', 1)[-1].strip()
                    delta  = parts[1].strip()
                    reason = parts[2].strip()
                    result['interventions'].append({
                        "name":   name,
                        "delta":  delta,
                        "reason": reason,
                    })
            elif current_section == 'urgent_action' and not result['urgent_action']:
                result['urgent_action'] = line
            elif current_section == 'impact_score' and result['impact_score'] == 0:
                try:
                    score = int(''.join(filter(str.isdigit, line.split('/')[0])))
                    result['impact_score'] = min(max(score, 1), 10)
                except:
                    result['impact_score'] = 7

    return result


# ─────────────────────────────────────────────
# RULE-BASED FALLBACK (if Gemini fails)
# ─────────────────────────────────────────────
def rule_based_fallback(hotspot: dict) -> dict:
    lst    = hotspot.get('lst', 40)
    ndvi   = hotspot.get('ndvi', 0)
    ndbi   = hotspot.get('ndbi', 0)
    albedo = hotspot.get('albedo', 0.2)
    cause  = hotspot.get('heat_cause', 'atmospheric')

    why_map = {
        "high_built_up":     f"This hotspot reaches {lst:.1f}°C due to extremely dense urban infrastructure. The NDBI of {ndbi:.2f} indicates heavy concrete coverage, while NDVI of {ndvi:.2f} confirms near-zero vegetation. Heat is trapped between buildings with no natural cooling mechanism.",
        "no_vegetation":     f"Surface temperature of {lst:.1f}°C is driven by complete lack of vegetation (NDVI: {ndvi:.2f}). Bare surfaces absorb and re-emit solar radiation directly, with no evapotranspiration cooling effect present in this area.",
        "low_albedo":        f"The {lst:.1f}°C temperature is primarily caused by low surface albedo ({albedo:.2f}), meaning dark roofs and pavements are absorbing over 80% of incoming solar radiation instead of reflecting it.",
        "urban_dry":         f"This urban area shows {lst:.1f}°C due to a combination of built-up surfaces (NDBI: {ndbi:.2f}) and critically dry conditions (NDMI: {hotspot.get('ndmi', 0):.2f}), eliminating any moisture-based cooling.",
        "moderate_built_up": f"Moderate urban density (NDBI: {ndbi:.2f}) combined with low vegetation cover (NDVI: {ndvi:.2f}) creates sustained heat retention reaching {lst:.1f}°C.",
        "atmospheric":       f"This {lst:.1f}°C hotspot results from accumulated surface and atmospheric heat, amplified by urban materials with limited reflectivity and moisture.",
    }

    interventions_map = {
        "high_built_up":     [
            {"name": "Green Roofs",     "delta": "−2.5°C", "reason": "Vegetation on rooftops directly reduces surface temperature."},
            {"name": "Urban Greening",  "delta": "−2.8°C", "reason": "Street trees and parks create cooling corridors."},
            {"name": "Cool Roofs",      "delta": "−1.8°C", "reason": "Reflective coatings reduce heat absorption."},
        ],
        "no_vegetation":     [
            {"name": "Urban Greening",  "delta": "−2.8°C", "reason": "Immediate tree planting restores evapotranspiration cooling."},
            {"name": "Tree Canopy",     "delta": "−2.0°C", "reason": "Shade trees reduce ground-level temperatures."},
            {"name": "Green Roofs",     "delta": "−2.5°C", "reason": "Adds vegetation where ground space is limited."},
        ],
        "low_albedo":        [
            {"name": "Cool Roofs",      "delta": "−1.8°C", "reason": "White/reflective coatings can reduce roof temp by 30°C."},
            {"name": "Cool Pavements",  "delta": "−1.5°C", "reason": "Reflective road surfaces reduce urban heat absorption."},
            {"name": "Urban Greening",  "delta": "−2.8°C", "reason": "Vegetation provides shade and evaporative cooling."},
        ],
        "urban_dry":         [
            {"name": "Water Bodies",    "delta": "−3.2°C", "reason": "Ponds and fountains provide strong evaporative cooling."},
            {"name": "Urban Greening",  "delta": "−2.8°C", "reason": "Trees restore moisture cycle through transpiration."},
            {"name": "Green Roofs",     "delta": "−2.5°C", "reason": "Retains moisture and cools through evapotranspiration."},
        ],
    }

    default_interventions = [
        {"name": "Urban Greening",  "delta": "−2.8°C", "reason": "Most versatile cooling intervention for any urban hotspot."},
        {"name": "Cool Roofs",      "delta": "−1.8°C", "reason": "Cost-effective albedo improvement for built-up areas."},
        {"name": "Water Bodies",    "delta": "−3.2°C", "reason": "Highest cooling potential through evaporative effect."},
    ]

    severity = hotspot.get('severity', 'high')
    score_map = {'critical': 10, 'high': 8, 'medium': 6, 'low': 4, 'normal': 2}

    return {
        "why_hot":       why_map.get(cause, why_map['atmospheric']),
        "interventions": interventions_map.get(cause, default_interventions),
        "urgent_action": f"Prioritize immediate {INTERVENTION_DESCRIPTIONS.get(hotspot.get('intervention','urban_greening'), 'urban greening')} in this {severity}-severity zone to achieve up to {hotspot.get('delta_t', 2.0):.1f}°C reduction.",
        "impact_score":  score_map.get(severity, 7),
        "raw_response":  "rule_based_fallback",
    }
