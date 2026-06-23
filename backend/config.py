"""
Configuration for deepfake detection pipeline. 
Loads baseline values and computes the thresholds dynamically. 
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FRONTEND_PUBLIC = os.path.join(PROJECT_ROOT, "..", "frontend", "public")


VIDEO_FOLDER = os.getenv("VIDEO_FOLDER", os.path.join(FRONTEND_PUBLIC, "videos"))
HEATMAP_FOLDER = os.getenv("HEATMAP_FOLDER", os.path.join(FRONTEND_PUBLIC, "heatmaps"))
FRAME_FOLDER = os.getenv("FRAME_FOLDER", os.path.join(FRONTEND_PUBLIC, "frames"))
MESH_FOLDER = os.getenv("MESH_FOLDER", os.path.join(FRONTEND_PUBLIC, "mesh"))
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", os.path.join(PROJECT_ROOT, "xception_best.pth"))
JSON_OUTPUT_PATH = os.getenv(
    "JSON_OUTPUT_PATH",
    os.path.join(PROJECT_ROOT, "..", "frontend", "src", "videos.json"),
)

AUTH_VID_BASE = os.getenv("AUHT_VID_BASE", os.path.join(FRONTEND_PUBLIC, "mixed_auth_baseline"))
BASELINE_JSON_PATH = os.getenv(
    "BASELINE_JSON_PATH", os.path.join(PROJECT_ROOT, "baseline_stats.json")
)
TEST_VIDEO_PATH = os.getenv("TEST_VIDEO_PATH", os.path.join(FRONTEND_PUBLIC, "test"))

# load baseline values
baseline = {}
if os.path.exists(BASELINE_JSON_PATH):
    try:
        with open(BASELINE_JSON_PATH, "r") as f:
            baseline = json.load(f)
    except Exception:
        pass


def get_baseline_percentile(metric: str, percentile: str, fallback: float) -> float:
    """Gets number from baseline, or fallback to fixed value."""
    return baseline.get(metric, {}).get(percentile, fallback)

SCORE_THRESHOLD_LOW = 0.45   
SCORE_THRESHOLD_HIGH = 0.68  
WINDOW_AVG_THRESHOLD = 0.76  



print(f"SCORE_THRESHOLD_HIGH = {SCORE_THRESHOLD_HIGH:.4f}")
print(f"SCORE_THRESHOLD_LOW  = {SCORE_THRESHOLD_LOW:.4f}")
print(f"WINDOW_AVG_THRESHOLD = {WINDOW_AVG_THRESHOLD:.4f}")

EYE_ASYM_THRESHOLD = get_baseline_percentile("average_eye_asymmetry", "p95", 0.067)
JITTER_THRESHOLD = get_baseline_percentile("average_temporal_jitter", "p95", 15.0)
FFT_HIGH_FREQ_THRESHOLD = 0.08
TEMPORAL_STD_THRESHOLD = get_baseline_percentile("temporal_std", "p50", 0.26)



# settings for gemini 
GEMINI_DOMAIN_MODEL = os.getenv("GEMINI_DOMAIN_MODEL", "gemini-2.5-pro")
GEMINI_USER_MODEL = os.getenv("GEMINI_USER_MODEL", "gemini-2.5-pro")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))



BASELINE_N_VIDEOS = baseline.get("n_videos", 0)
BASELINE_SCORE_MEAN_STATS = baseline.get("score_mean", {})
BASELINE_WINDOW_STATS = baseline.get("most_suspicious_window_avg", {})

print(f"[Config] Baseline loaded: {BASELINE_N_VIDEOS} videos")
print(f"[Config] Thresholds: score_high={SCORE_THRESHOLD_HIGH:.3f}, "
      f"eye_asym={EYE_ASYM_THRESHOLD:.4f}, jitter={JITTER_THRESHOLD:.1f}")