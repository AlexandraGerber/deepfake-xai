# Deepfake Detection & Explanation Pipeline

Bachelor thesis project — Technische Hochschule Nürnberg, 2026, Tatjana Kim.

## Requirements

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) oder Anaconda
- Gemini API key ([hier Key holen: ](https://aistudio.google.com/))
- `xception_best.pth` weights file (separat geteilt)
- Videos zur Analyse (separat geteilt)

## Setup

**1. Repository klonen**
```bash
git clone https://github.com/tomfiddle/deepfake_detection_explanation.git
cd deepfake_detection_explanation
```

**2. Conda-Umgebung ersetellen und aktivieren**
```bash
conda env create -n deepfake_detection_explanation python=3.10
conda activate deepfake_detection_explanation
```

**3. Dependencies installieren**
```bash
pip install -r requirements.txt
```

**4. Weights hinzufügen**

`xception_best.pth` in `backend/` Ordner platzieren.

**4.`.env` File mit Gemini-API-Key erstellen**


**5.Frontend dependencies installieren**
```bash
cd frontend
npm install
```

## Pipeline ausführen. 

**Analyse von Videos:**
Um Videos zu analysieren und Erklärungen zu generieren muss das Haupt-Analyse-Skript `analyse_vidos.py` aus dem backend Ordner ausgeführt werden. 
```bash
cd backend
python analyse_videos.py
```

**Erklärungen generieren:**
Sobald die Pipeline mindestens einmal durchgelaufen ist, bzw. solange die JSON-Datei vorhanden ist, in der die Video Stats aufgelistet sind, kann man auch die Erklärungen allein neu generieren lassen.
```bash
cd backend
python analyse_videos.py --mode explain
```

**Frontend starten:**
Um die Videos, Heatmaps und Erklärungen in der gleichen visuellen Form wie in der User-Studie anzuzeigen, muss das Frontend gestartet werden:
```bash
cd frontend
npm run dev
```
Interface dann im Browser öffnen. 