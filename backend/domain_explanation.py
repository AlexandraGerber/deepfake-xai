
"""
Domain Explanation Agent — generates forensic reports using signal interpretation + Gemini VLM.
"""

import os
import yaml
import time
from PIL import Image

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from config import (
    GEMINI_API_KEY, GEMINI_DOMAIN_MODEL, GEMINI_TEMPERATURE,
    SCORE_THRESHOLD_HIGH, SCORE_THRESHOLD_LOW,
    EYE_ASYM_THRESHOLD, JITTER_THRESHOLD, FFT_HIGH_FREQ_THRESHOLD,
    TEMPORAL_STD_THRESHOLD, WINDOW_AVG_THRESHOLD,
)


# load mental models 
TAXONOMY_PATH = os.path.join(os.path.dirname(__file__), "mental_models.yaml")
try:
    with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
        TAXONOMY = yaml.safe_load(f)
except Exception as e:
    print(f"FEHLER: MIND-X-Framework nicht geladen: {e}")
    TAXONOMY = {}


#

def interpret_score(avg_score: float, window_avg: float) -> dict:
    """
    Classifies video based on avg score and window avg
    """
    # p95 of baseline ~0.68 
    if avg_score >= SCORE_THRESHOLD_HIGH:  
        return {
            "label": "high",
            "verdict_de": "hohe Fälschungswahrscheinlichkeit",
            "is_fake": True,
            "caveat": False,
        }
    elif avg_score >= SCORE_THRESHOLD_LOW:  # lower than 0.45
        if window_avg >= WINDOW_AVG_THRESHOLD:  # p95 ~ 0.76
            return {
                "label": "medium_leaning_fake",
                "verdict_de": "unklares Gesamtergebnis mit anhaltend verdächtigem Zeitfenster",
                "is_fake": True,
                "caveat": False,
            }
        return {
            "label": "medium",
            "verdict_de": "unklares Ergebnis",
            "is_fake": False,
            "caveat": False,
        }
    else: 
        if window_avg >= WINDOW_AVG_THRESHOLD:
            return {
                "label": "low_with_spikes",
                "verdict_de": "überwiegend unauffällig, aber ein zeitlich lokalisiertes verdächtiges Segment",
                "is_fake": False,
                "caveat": True,
            }
        return {
            "label": "low",
            "verdict_de": "geringe Fälschungswahrscheinlichkeit",
            "is_fake": False,
            "caveat": False,
        }


def interpret_geometry(eye_asym: float, jitter: float) -> dict:
    return {
        "high_eye_asymmetry": eye_asym > EYE_ASYM_THRESHOLD,
        "high_jitter": jitter > JITTER_THRESHOLD,
        "eye_asym_label": "auffällig" if eye_asym > EYE_ASYM_THRESHOLD else "unauffällig",
        "jitter_label": "stark" if jitter > JITTER_THRESHOLD else "gering",
    }


def interpret_temporal_consistency(temporal_std: float) -> dict:
    is_unstable = temporal_std > TEMPORAL_STD_THRESHOLD
    return {
        "high_fluctuation": is_unstable,
        "stability_label": "unbeständig" if is_unstable else "zeitlich stabil/konsistent",
    }


def interpret_fft(fft_result: dict) -> dict:
    if not fft_result or not fft_result.get("success", False):
        return {"high_frequency_anomaly": False, "label": "nicht verfügbar", "ratio": 0.0}
    ratio = fft_result.get("high_frequency_ratio", 0.0)
    is_anomalous = ratio > FFT_HIGH_FREQ_THRESHOLD
    return {
        "high_frequency_anomaly": is_anomalous,
        "label": "auffällig (erhöhte hochfrequente Gitterfehler)" if is_anomalous else "unauffällig",
        "ratio": ratio,
    }


def dominant_region(dist: dict) -> str:
    if not dist:
        return "general_face"
    return max(dist.items(), key=lambda x: x[1])[0]


def dominant_region_suspicious_frames(frame_results: list, threshold: float = 0.5) -> str:
    suspicious = [f for f in frame_results if f.get("score", 0) >= threshold]
    if not suspicious:
        return None
    merged = {}
    for frame in suspicious:
        for region, val in (frame.get("activation_distribution") or {}).items():
            merged[region] = merged.get(region, 0.0) + val
    if not merged:
        return None
    n = len(suspicious)
    averaged = {k: v / n for k, v in merged.items()}
    return dominant_region(averaged)


def region_to_label_de(region: str) -> str:
    mapping = {
        "forehead": "Stirnbereich",
        "eyes": "Augenbereich",
        "nose_cheeks": "Nasen- und Wangenbereich",
        "mouth": "Mundbereich",
        "chin_jaw": "Kinn- und Kieferbereich",
        "general_face": "Gesicht allgemein",
    }
    return mapping.get(region, "Gesicht allgemein")


def compute_temporal_activation_pattern(frame_results: list) -> dict:
    if not frame_results:
        return {
            "dominant_region": "general_face",
            "consistency_ratio": 0.0,
            "description_de": "Keine ausreichenden zeitlichen Aktivierungsdaten vorhanden.",
        }

    region_counts = {}
    total_frames = len(frame_results)

    for frame in frame_results:
        dist = frame.get("activation_distribution") or {}
        if dist:
            dom_reg = max(dist.items(), key=lambda x: x[1])[0]
            region_counts[dom_reg] = region_counts.get(dom_reg, 0) + 1

    if not region_counts:
        return {"dominant_region": "general_face", "consistency_ratio": 0.0, "description_de": "Keine klare Zuordnung möglich."}

    dominant_reg = max(region_counts.items(), key=lambda x: x[1])[0]
    count = region_counts[dominant_reg]
    ratio = count / total_frames
    reg_label = region_to_label_de(dominant_reg)

    if ratio >= 0.75:
        desc = f"hochgradig konsistent auf den {reg_label} fokussiert ({count}/{total_frames} Frames)"
    elif ratio >= 0.50:
        desc = f"überwiegend stabil auf den {reg_label} gerichtet ({count}/{total_frames} Frames)"
    else:
        desc = f"zeitlich instabil und wechselnd ({reg_label} am häufigsten: {count}/{total_frames} Frames)"

    return {"dominant_region": dominant_reg, "consistency_ratio": round(ratio, 4), "description_de": desc}




def select_cues(score_interp: dict, geo_interp: dict, fft_interp: dict, dominant_region: str) -> list[dict]:
    taxonomy = TAXONOMY
    if not taxonomy:
        return []

    is_fake = score_interp["is_fake"]
    selected = []

    region_cue_map = {
        "eyes": {
            "fake": [("temporal_consistency", 1), ("behavioural_and_emotional_coherence", 2)],
            "real": [("temporal_consistency", 0), ("temporal_consistency", 1)],
        },
        "mouth": {
            "fake": [("temporal_consistency", 5), ("texture_and_surface_realism", 2)],
            "real": [("temporal_consistency", 3), ("texture_and_surface_realism", 1)],
        },
        "nose_cheeks": {
            "fake": [("texture_and_surface_realism", 0), ("spatial_integrity", 3)],
            "real": [("texture_and_surface_realism", 0), ("texture_and_surface_realism", 2)],
        },
        "forehead": {
            "fake": [("texture_and_surface_realism", 0), ("spatial_integrity", 3)],
            "real": [("texture_and_surface_realism", 0), ("texture_and_surface_realism", 2)],
        },
        "chin_jaw": {
            "fake": [("spatial_integrity", 1), ("spatial_integrity", 0)],
            "real": [("spatial_integrity", 1)],
        },
    }

    key = "fake" if is_fake else "real"
    region_cues = region_cue_map.get(dominant_region, {}).get(key, [])

    for category, idx in region_cues:
        try:
            cue = taxonomy[key][category]["indicators"][idx]
            if cue not in selected:
                selected.append(cue)
        except (KeyError, IndexError):
            continue

    # geometry-based
    if geo_interp["high_eye_asymmetry"] and is_fake:
        try:
            cue = taxonomy["fake"]["spatial_integrity"]["indicators"][1]
            if cue not in selected:
                selected.append(cue)
        except (KeyError, IndexError):
            pass

    if geo_interp["high_jitter"] and is_fake:
        try:
            cue = taxonomy["fake"]["temporal_consistency"]["indicators"][0]
            if cue not in selected:
                selected.append(cue)
        except (KeyError, IndexError):
            pass

    # FFT-based
    if fft_interp["high_frequency_anomaly"] and is_fake:
        try:
            cue = taxonomy["fake"]["texture_and_surface_realism"]["indicators"][3]
            if cue not in selected:
                selected.append(cue)
        except (KeyError, IndexError):
            pass

    # fallback
    if not selected:
        try:
            selected.append(taxonomy[key]["global_perceptual_impression"]["indicators"][0])
        except (KeyError, IndexError):
            pass

    return selected[:3]


# contradiction detection
def build_contradiction_instruction(score_interp: dict, geo_interp: dict) -> str:
    lines = []
    if not score_interp["is_fake"] and geo_interp["high_eye_asymmetry"]:
        lines.append(
            "Wichtig: Widerspruch: Auffällige Augenasymmetrie trotz Gesamturteil 'Echt'. "
            "Analysiere diesen Widerspruch im Abschlusssatz."
        )
    if score_interp.get("caveat"):
        lines.append(
            "Wichtig: Verdächtige Einzelframes: Überwiegend unauffällig, aber einzelne "
            "Frames mit sehr hoher Fälschungswahrscheinlichkeit. "
            "Dies kann auf selektive, kurzzeitige Manipulation hindeuten."
        )
    if score_interp["is_fake"] and geo_interp["high_jitter"]:
        lines.append(
            "Hinweis - Jitter: Starke Bewegungsunschärfe. Diskutiere, ob dies auf "
            "Kamerabewegungen oder generative Artefakte zurückzuführen sein könnte."
        )
    return "\n\n".join(lines)



def build_prompt(
    score_interp: dict,
    geo_interp: dict,
    fft_interp: dict,
    temp_interp: dict,
    activation_pattern_desc: str,
    suspicious_window_str: str,
    dominant_region: str,
    selected_cues: list[dict],
) -> str:
    region_label = region_to_label_de(dominant_region)
    verdict = score_interp["verdict_de"]
    eye_label = geo_interp["eye_asym_label"]
    jitter_label = geo_interp["jitter_label"]
    stability_label = temp_interp["stability_label"]
    fft_label = fft_interp["label"]
    is_fake = score_interp["is_fake"]

    if score_interp["label"] == "medium_leaning_fake":
        classification_word = "Unklar (Verdacht auf Fälschung)"
    elif score_interp["label"] == "medium":
        classification_word = "Unklar"
    elif is_fake:
        classification_word = "Gefälscht"
    else:
        classification_word = "Echt"

    cue_lines = "\n".join(
        f'  - Cue: "{c["cue"]}" — Beschreibung: {c["description"]}'
        for c in selected_cues
    )

    contradiction_block = build_contradiction_instruction(score_interp, geo_interp)
    contradiction_section = f"\n{contradiction_block}\n" if contradiction_block else "Keine Widersprüche erkannt."

    # =========================================================================
    # FIX: Dies ist jetzt ein f-String! Vorher waren die {placeholders} literal.
    # =========================================================================
    prompt = f"""Du bist der "Domain Explanation Agent" eines wissenschaftlichen Deepfake-Analyse-Systems.
    Erstelle einen präzisen, sachlichen forensischen Befundbericht auf Deutsch.
    
    Grundprinzipien:

    - Die Heatmap zeigt Modellaufmerksamkeit, NICHT Kausalität.
    - Nutze statistische/zeitliche Signale als primäre Evidenz.
    - Erfinde keine visuellen Auffälligkeiten.

    Verfügbare Informationen:

    Vorläufiges Urteil: {verdict}
    Stärkster Modellfokus: {region_label}
    Zeitliche Aktivierungskonsistenz: {activation_pattern_desc}
    Zeitlich lokalisiertes Verdachtsfenster: {suspicious_window_str}
    Statistische Augensymmetrie: {eye_label}
    Spektrale Frequenz-Anomalie (FFT): {fft_label}
    Zeitliche Landmarken-Stabilität (Jitter): {jitter_label}
    Zeitliche Score-Konsistenz: {stability_label}

    Ausgewählte Cues:
    {cue_lines}

    Zusätzliche Hinweise / Widersprüche:
    {contradiction_section}

    
    Aufgaben:

    1. Modellaufmerksamkeit beschreiben (deskriptiv, keine Kausalität)
    2. Forensische Evidenz analysieren (statistische + zeitliche Signale als Hauptbegründung)
    3. Konsistenzprüfung (Heatmap ↔ Statistik ↔ zeitliche Evidenz)
    4. Widersprüche und caveats (alternative Erklärungen diskutieren)
    5. Gesamtbewertung (basierend auf allen Evidenzquellen)

    

    Klassifikation: {classification_word}

    Beobachtung der Modellaufmerksamkeit:
    [Beschreibung der Heatmap]

    Forensische Evidenz:
    * **[Cue-Name]**: [Analyse mit Evidenz]

    - Konsistenzbewertung:
    - Caveats:
    - Gesamtbewertung:



    Regeln:

    1. Beginne exakt mit: "Klassifikation: {classification_word}"
    2. Keine Prozentwerte, Scores oder numerischen Wahrscheinlichkeiten.
    3. Keine Spekulationen oder erfundenen visuellen Auffälligkeiten.
    4. Nutze ausschließlich die bereitgestellten Cues.
    5. Gesamtlänge: 900–1200 Zeichen.
    """
    return prompt



def generate_explanation(
    result: dict,
    geometry_result: dict,
    heatmap_folder_path: str,
    fft_result: dict = None,
    model_name: str = None,
) -> str:
    if model_name is None:
        model_name = GEMINI_DOMAIN_MODEL

    if not GEMINI_AVAILABLE:
        return "Explanation not available: Is google-generativeai not installen?"

    if not GEMINI_API_KEY:
        return "Error: GEMINI_API_KEY not configured. Put the key in the .env file."

    heatmap_filename = result.get("heatmap_file")
    if not heatmap_filename:
        return "Heatmap file could not be found in results."

    image_path = os.path.join(heatmap_folder_path, heatmap_filename)
    if not os.path.exists(image_path):
        return f"Heatmap file cound not be found in {image_path}"

    try:
        pil_image = Image.open(image_path)
    except Exception as e:
        return f"Error while loading heatmap image: {e}"

    # interpret signals
    avg_score = result.get("average_score", 0.0)
    max_score = result.get("max_fake_score", 0.0)
    dist = result.get("global_activation_distribution", {})
    temporal_std = result.get("temporal_confidence", {}).get("std", 0.0)

    geo_available = geometry_result.get("success", False)
    eye_asym = geometry_result.get("average_eye_asymmetry", 0.0) if geo_available else 0.0
    jitter = geometry_result.get("average_temporal_jitter", 0.0) if geo_available else 0.0

    frame_results = result.get("frame_results") or []
    activation_pattern = compute_temporal_activation_pattern(frame_results)
    

    # suspicious window
    most_suspicious = result.get("most_suspicious_window", {})
    window_avg = most_suspicious.get('avg_score',0.0)
    if most_suspicious and most_suspicious.get("avg_score", 0.0) > SCORE_THRESHOLD_LOW:
        fps = 30
        start_sec = int(most_suspicious["start_frame"] / fps)
        end_sec = int(most_suspicious["end_frame"] / fps)

        suspicious_window_str = (
            f"Frames {most_suspicious['start_frame']} bis {most_suspicious['end_frame']} "
            f"(ca. Second {start_sec} till {end_sec}) mit higher local suspicion."
        )
    else:
        suspicious_window_str = "No significantly conspicuous time window."
    
    print(f"avg_score  = {avg_score:.4f}")
    print(f"window_avg = {window_avg:.4f}")
        
    score_interp = interpret_score(avg_score, window_avg)
    geo_interp = interpret_geometry(eye_asym, jitter)
    temp_interp = interpret_temporal_consistency(temporal_std)
    fft_interp = interpret_fft(fft_result)


    sus_region = dominant_region_suspicious_frames(frame_results, threshold=0.5)
    dominant_reg = sus_region if sus_region else dominant_region(dist)

    selected_cues = select_cues(score_interp, geo_interp, fft_interp, dominant_reg)

    prompt = build_prompt(
        score_interp, geo_interp, fft_interp, temp_interp,
        activation_pattern["description_de"],
        suspicious_window_str,
        dominant_reg, selected_cues,
    )

    # Query Gemini with retry
    max_retries = 3
    wait_time = 10

    for attempt in range(max_retries):
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(model_name)
            generation_config = genai.GenerationConfig(temperature=GEMINI_TEMPERATURE)
            response = model.generate_content(
                [prompt, pil_image],
                generation_config=generation_config,
            )
            if response and response.text:
                return response.text.strip()
            else:
                return "Error: Gemini gives empty response."
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                print(f"Rate limit. Wait {wait_time}s...")
                time.sleep(wait_time)
                wait_time *= 2
            else:
                return f"Error with Gemini API ('{model_name}'): {e}"

    return "Error: All retries have failed."



def get_interpretation_metadata(result: dict, geometry_result: dict, fft_result: dict = None) -> dict:
    avg_score = result.get("average_score", 0.0)
    
    most_suspicious_window = result.get('most_suspicious_window',{})
    window_avg = most_suspicious_window.get('avg_score',0.0)
    
   
    dist = result.get("global_activation_distribution", {})
    temporal_std = result.get("temporal_confidence", {}).get("std", 0.0)
    
    
    geo_available = geometry_result.get("success", False)
    eye_asym = geometry_result.get("average_eye_asymmetry", 0.0) if geo_available else 0.0
    jitter = geometry_result.get("average_temporal_jitter", 0.0) if geo_available else 0.0

    score_interp = interpret_score(avg_score,window_avg)
    geo_interp = interpret_geometry(eye_asym, jitter)
    temp_interp = interpret_temporal_consistency(temporal_std)
    fft_interp = interpret_fft(fft_result)

    frame_results = result.get("frame_results") or []
    activation_pattern = compute_temporal_activation_pattern(frame_results)

    sus_region = dominant_region_suspicious_frames(frame_results, threshold=0.5)
    dominant_reg = sus_region if sus_region else dominant_region(dist)

    cues = select_cues(score_interp, geo_interp, fft_interp, dominant_reg)

    has_contradiction = (
        (not score_interp["is_fake"] and geo_interp["high_eye_asymmetry"])
        or score_interp.get("caveat", False)
        or (score_interp["is_fake"] and geo_interp["high_jitter"])
    )

    return {
        "verdict": score_interp["verdict_de"],
        "is_fake": score_interp["is_fake"],
        "score_label": score_interp["label"],
        "caveat": score_interp.get("caveat", False),
        "dominant_region": dominant_reg,
        "dominant_region_source": "suspicious_frames" if sus_region else "global_average",
        "eye_asym_flag": geo_interp["high_eye_asymmetry"],
        "jitter_flag": geo_interp["high_jitter"],
        "fft_anomaly_flag": fft_interp["high_frequency_anomaly"],
        "fft_ratio": fft_interp["ratio"],
        "high_fluctuation": temp_interp["high_fluctuation"],
        "stability_label": temp_interp["stability_label"],
        "activation_consistency": activation_pattern["consistency_ratio"],
        "activation_pattern_desc": activation_pattern["description_de"],
        "selected_cues": [c["cue"] for c in cues],
        "has_contradiction": has_contradiction,
    }