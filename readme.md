# Deepfake Detection & Explanation Pipeline

Bachelor thesis project — Technische Hochschule Nürnberg, 2026.

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- A Gemini API key ([get one here](https://aistudio.google.com/))
- The `xception_best.pth` weights file (shared separately)

## Setup

**1. Clone the repository**
```bash
git clone <repo-url>
cd <repo-name>
```

**2. Add the weights file**

Place `xception_best.pth` in the `backend/` folder.

**3. Create your `.env` file**
```bash
cp .env.example .env
```
Then open `.env` and add your Gemini API key.

**4. Add your videos**

Place the videos you want to analyse in `frontend/public/videos/`.

**5. Start the app**
```bash
docker compose up --build
```

The first build takes a few minutes. After that:
- Frontend: http://localhost:5173
- Backend runs automatically on start

## Note on Apple Silicon

The container is built for `linux/amd64`. On Apple Silicon Macs, Docker Desktop 
handles this automatically via Rosetta — no extra steps needed.