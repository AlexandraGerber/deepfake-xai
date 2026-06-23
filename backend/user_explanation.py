"""
User Explanation Agent — transforms forensic domain reports into user understandable explanations.
"""

import time

try:
    import google.generativeai as genai

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from config import GEMINI_API_KEY, GEMINI_USER_MODEL, GEMINI_TEMPERATURE

def build_user_prompt(domain_report: str, metadata: dict) -> str:
    verdict = metadata.get("verdict", "unklares Ergebnis")
    is_fake = metadata.get("is_fake", False)
    cues = metadata.get("selected_cues", [])
    cue_text = ", ".join(cues) if cues else "keine spezifischen Auffälligkeiten erkannt"

    return f"""Du bist der "User Explanation Agent" eines Deepfake-Erkennungssystems.

    Deine Aufgabe ist es, einen forensischen Analysebericht in eine verständliche, 
    laiengerechte Erklärung auf Deutsch umzuformulieren.

    Du erreichst drei Ziele mit dieser Erklärung:

    1. Verständlichkeit:
    Nutze Alltagssprache und Vergleiche, die Social-Media-Nutzende zwischen 
    20 und 40 Jahren sofort verstehen (z.B. verrutschende Gesichtsfilter, 
    Video-Lags, pixelige Kanten). Kein Fachjargon, keine Prozentwerte.

    2. Nachvollziehbarkeit:  
    Erkläre transparent, warum das System misstrauisch wurde. Was ist der 
    konkrete visuelle oder physikalische Hinweis hinter dem Befund? 
    Halte dich dabei ausschließlich an den Domain Report — erfinde keine 
    neuen Ursachen.

    3. Praktischer Nutzen:
    Schließe mit einem kurzen, konkreten Tipp ab, den die Person beim nächsten 
    Anschauen eines verdächtigen Videos anwenden kann.


    Strikte Regel: Keine neuen Informationen:
    Du darfst ausschließlich den Domain Report umformulieren, vereinfachen und 
    strukturieren. Du darfst NICHT:
    - neue forensische Schlussfolgerungen ziehen
    - neue Ursachen oder Artefakte erfinden
    - Metriken oder Heatmap-Bereiche neu interpretieren
    - etwas erklären, das nicht im Domain Report steht

    Wenn keine spezifischen Auffälligkeiten vorliegen, erkläre ehrlich, 
    warum das System unsicher ist — ohne Gründe zu erfinden.

  
    Eingabe:

    Domain Report: {domain_report}

    Erkannte Hinweise: {cue_text}

    Systemeinschätzung: {verdict}


    Aufgabe:

    Schreibe eine Erklärung in Abschnitten. Variiere den Aufbau je nach 
    vorhandenen Hinweisen — nicht jedes Video erfordert dieselbe Struktur.

    Abschnitt 1 - Was hat das System gesehen?
    Beschreibe die konkreten Beobachtungen in einfacher Sprache. Beziehe dich 
    auf die erkannten Hinweise. Falls keine vorhanden sind, sage das ehrlich.

    Abschnitt 2 - Warum ist das auffällig?
    Erkläre, warum diese Beobachtungen auf eine Manipulation hindeuten könnten 
    - oder warum das System trotzdem unsicher ist. Nur aus dem Domain Report ableiten.

    Abschnitt 3 — Was kannst du beim nächsten Mal beachten?
    Ein kurzer, alltagstauglicher Tipp. Maximal zwei Sätze.

    Gesamtlänge: 150-200 Wörter.

    """

   

    


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def generate_user_explanation(
    domain_report: str,
    metadata: dict,
    model_name: str = None,
) -> str:
    if model_name is None:
        model_name = GEMINI_USER_MODEL

    if not GEMINI_AVAILABLE:
        return "Explanation not available: Is google-generativeai installed?"

    if not GEMINI_API_KEY:
        return "Error: GEMINI_API_KEY not configured. Put the key in the .env file."

    prompt = build_user_prompt(domain_report, metadata)

    max_retries = 3
    wait_time = 10

    for attempt in range(max_retries):
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(model_name)
            generation_config = genai.GenerationConfig(temperature=GEMINI_TEMPERATURE)
            response = model.generate_content(
                prompt,
                generation_config=generation_config,
            )
            if response and response.text:
                return response.text.strip()
            else:
                return "Error: Gemini returns empty response."
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                print(f"Rate limit. Wait {wait_time}s...")
                time.sleep(wait_time)
                wait_time *= 2
            else:
                return f"Error with the explanation ('{model_name}'): {e}"

    return "Error: All retries have failed."
