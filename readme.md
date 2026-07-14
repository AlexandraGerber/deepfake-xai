# Deepfake Detection & Explanation Research Platform

Research platform for explainable deepfake detection developed as part of the Master of Applied Research (MAPR) at Technische Hochschule Nürnberg.

## Background

This repository builds upon the bachelor thesis project by Tatjana Kim (2026) on explainable deepfake detection. The original implementation has been extended towards a reusable research platform for conducting online user studies on explainable AI (XAI) for deepfake detection.

## Project Goals

The long-term objective is to provide an experimental infrastructure for investigating:

visualization techniques for deepfake explanations
combinations of visual and textual explanations
human understanding and trust calibration
comparison of different explanation strategies
evaluation of multiple deepfake detection models

## Requirements
* Python 3.10
* Miniconda or Anaconda
* Node.js
* Gemini API key
* xception_best.pth
* FaceForensics++ dataset (or custom videos)

## Installation
**Clone**
 ```bash
 git clone https://github.com/AlexandraGerber/deepfake-xai.git
 cd deepfake-xai
```

**Create environment**
 ```bash
conda create -n deepfake_detection_explanation python=3.10
conda activate deepfake_detection_explanation
```

**Install dependencies**
 ```bash
pip install -r requirements.txt
```

**Frontend**
```bash
cd frontend
npm install
```

## Configuration

**Place**
 ```bash
backend/xception_best.pth
 ```
**Create**
 ```bash
backend/.env
 ```
**containing**
 ```bash
GEMINI_API_KEY=...
 ```
## Running the pipeline

**Analyse videos**

```bash
cd backend
python analyse_videos.py
```
**Generate explanations only**

```bash
python analyse_videos.py --mode explain
```
**Run frontend**
```bash
cd frontend
npm run dev
```
