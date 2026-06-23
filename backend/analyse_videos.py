"""
Main pipeline for deepfake detection and explanation generation. 
Section _compute_activated_region_fft was partly written with ChatGPT-5.2 (OpenAI)
"""

import os
import argparse
import json
import time
import numpy as np
import cv2

from config import (
    VIDEO_FOLDER, HEATMAP_FOLDER, FRAME_FOLDER, WEIGHTS_PATH,
    JSON_OUTPUT_PATH, AUTH_VID_BASE, BASELINE_JSON_PATH,
    TEST_VIDEO_PATH,
)
from deepfake_engine import DeepfakeDetector
from facial_geometry import FacialGeometryAnalyser
import domain_explanation as de
import user_explanation as ue





print("Initialising models ...")
try:
    detection_model = DeepfakeDetector(WEIGHTS_PATH)
    print("XceptionNet loaded successfully.")
    analyser = FacialGeometryAnalyser()
    print("MediaPipe loaded successfully.")
except Exception as e:
    print(f"Error while loading models: {e}")
    raise



# load videos to analyse 
def load_mp4s(base_path: str) -> list[str]:
    seen = set()
    video_list = []
    for subdir, _, files in os.walk(base_path):
        for file in files:
            if file.lower().endswith(".mp4"):
                full_path = os.path.realpath(os.path.join(subdir, file))
                if full_path not in seen:
                    seen.add(full_path)
                    video_list.append(full_path)
    return video_list


def load_videos() -> list[str]:
    return load_mp4s(VIDEO_FOLDER)


def load_baseline_videos() -> list[str]:
    if not AUTH_VID_BASE:
        raise ValueError("AUTH_VID_BASE not configured. Add the path with the authentic videos to config.py. ")
    return load_mp4s(AUTH_VID_BASE)


def load_test_video() -> list[str]:
    if not TEST_VIDEO_PATH or not os.path.exists(TEST_VIDEO_PATH):
        raise FileNotFoundError(f"TEST_VIDEO_PATH not found. Check wether your path in config.py is correct.: {TEST_VIDEO_PATH}")
    return load_mp4s(TEST_VIDEO_PATH)



# calculate confidence 
# mc dropout depends on model and usage mode
def extract_confidence_for_json(result: dict) -> dict:
    mc = result.get("mc_dropout_confidence", {})
    temporal = result.get("temporal_confidence", {})
    return {
        "temporal": {
            "std": round(temporal.get("std", 0.0), 4),
            "confidence": round(temporal.get("confidence", 0.0), 4),
        },
        "mc_dropout": {
            "mean": round(mc["mean"], 4) if mc.get("mean") is not None else None,
            "std": round(mc["std"], 4) if mc.get("std") is not None else None,
            "confidence": round(mc["confidence"], 4) if mc.get("confidence") is not None else None,
            "available": mc.get("mean") is not None,
            "note": mc.get("note", None),
        },
    }



# 2D FFT directly on numpy arrays
def compute_activated_region_fft(
    grayscale_cam: np.ndarray,
    face_img: np.ndarray,
    activation_threshold: float = 0.5,
) -> dict:
 
    if grayscale_cam is None or face_img is None:
        return {"success": False, "error": "Keine Eingabedaten vorhanden."}

   
    # convert to grayscale in case of RGB
    if len(face_img.shape) == 3:
        face_gray = np.mean(face_img, axis=2).astype(np.float32)
    else:
        face_gray = face_img.astype(np.float32)

    # resize in case dimensions are wrong
    if face_gray.shape != grayscale_cam.shape:
        face_gray = cv2.resize(
            face_gray, (grayscale_cam.shape[1], grayscale_cam.shape[0])
        )
    # binary mask directly from grad cam 
    mask = (grayscale_cam >= activation_threshold).astype(np.float32)

    # if no activation by threshold - whole face region 
    if np.sum(mask) == 0:
        mask = np.ones_like(face_gray, dtype=np.float32)

    masked_face = face_gray * mask

    # 2D FFT
    fft = np.fft.fft2(masked_face)
    fft_shift = np.fft.fftshift(fft)
    magnitude_spectrum = np.abs(fft_shift)

    total_energy = np.sum(magnitude_spectrum)
    if total_energy == 0:
        return {"success": False, "error": "Keine spektrale Energie vorhanden."}

    # this section was done with the help of ChatGPT-5.2 (OpenAI)
    cy, cx = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
    y, x = np.ogrid[-cy:magnitude_spectrum.shape[0] - cy, -cx:magnitude_spectrum.shape[1] - cx]
    r = np.sqrt(x * x + y * y)
    max_r = np.max(r)
    r_normalized = r / max_r

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    band_energies = []
    for i in range(len(bins) - 1):
        band_mask = (r_normalized >= bins[i]) & (r_normalized < bins[i + 1])
        band_energy = np.sum(magnitude_spectrum[band_mask])
        band_energies.append(round(float(band_energy / total_energy), 4))

    high_freq_ratio = round(float(sum(band_energies[3:])), 4)

    return {
        "success": True,
        "high_frequency_ratio": high_freq_ratio,
        "average_spectral_energy": round(float(np.mean(magnitude_spectrum)), 4),
        "frequency_bands": band_energies,
        "activation_coverage": round(float(np.sum(mask) / mask.size), 4),
    }



def compute_baseline(video_list: list[str]) -> dict:
    records = []
    total = len(video_list)
    
    import time as _time
    t_start = _time.time()

    for i, video_path in enumerate(video_list):
        t_vid = _time.time()
        print(f"\n[Baseline {i+1}/{total}] {os.path.basename(video_path)}")

        
        result = detection_model.analyse_video_fast(
            video_path,
            frame_step=15,
            window_size=16,
            window_stride=4,
        )

        if not result.get("success"):
            print(f"Skipping: {result.get('error', '')}")
            continue

        geo = analyser.analyse_video(video_path, frame_step=15)

        record = {
            "path": video_path,
            "score_mean": result["average_score"],
            "score_max": result["max_fake_score"],
            "most_suspicious_window_avg": result["most_suspicious_window"]["avg_score"],
            "temporal_std": result["temporal_confidence"]["std"],
            "average_eye_asymmetry": geo.get("average_eye_asymmetry") if geo.get("success") else None,
            "max_eye_asymmetry": geo.get("max_eye_asymmetry") if geo.get("success") else None,
            "mouth_movement_variance": geo.get("mouth_movement_variance") if geo.get("success") else None,
            "average_temporal_jitter": geo.get("average_temporal_jitter") if geo.get("success") else None,
        }
        records.append(record)
        
        elapsed = _time.time() - t_vid
        total_elapsed = _time.time() - t_start
        eta = (total_elapsed / (i + 1)) * (total - i - 1)
        print(f"{elapsed:.1f}s | score_mean={record['score_mean']:.4f} | "
              f"Remaining: {eta/60:.0f}min")

    if not records:
        return {}

    metrics = [
        "score_mean", "score_max", "most_suspicious_window_avg",
        "temporal_std", "average_eye_asymmetry", "max_eye_asymmetry",
        "mouth_movement_variance", "average_temporal_jitter",
    ]

    baseline_stats = {"n_videos": len(records)}

    for metric in metrics:
        values = [r[metric] for r in records if r.get(metric) is not None]
        if not values:
            continue
        arr = np.array(values)
        baseline_stats[metric] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "n": len(values),
        }

    baseline_stats["raw_records"] = records
    
    total_time = _time.time() - t_start
    print(f"\n Baseline finished in {total_time/60:.1f} Minuten ({total_time/len(records):.1f}s/Video)")
    
    return baseline_stats



# main analysis
def analyse(video_list: list[str]) -> list[dict]:
    analysed_videos = []
    total = len(video_list)

    for i, video_path in enumerate(video_list):
        print(f"\n[{i+1}/{total}] Analysing: {video_path}")
        video_filename = os.path.basename(video_path)
        
        # 1. detection with xception + grad cam 
        result = detection_model.analyse_video(
            video_path, HEATMAP_FOLDER, FRAME_FOLDER,
            frame_step=10, window_size=16, window_stride=4,
        )
        if not result.get("success"):
            print(f"Error: {result.get('error', 'Unknown error')}")
            continue

        # 2. facial geometry with mediapipe
        print("     Running facial geometry analysis...")
        geometry_result = analyser.analyse_video(video_path, frame_step=10)

        # 2. 2D FFT on raw arrays
        print("     Calculating 2D FFT on activated region...")
        grayscale_cam = result.get("heatmap_array")  
        face_img = result.get("max_score_face_img")   
        fft_result = compute_activated_region_fft(grayscale_cam, face_img)

        # 4. domain explanation Agent
        print("Domain Explanation Agent: Generating forensic domain report...")
        domain_report = de.generate_explanation(
            result, geometry_result, HEATMAP_FOLDER, fft_result=fft_result
        )

        if not domain_report or domain_report.startswith("Fehler"):
            print(f"An error occured while generating the domain report: {domain_report[:80] if domain_report else 'None'}")
            domain_report = "Forensic report could not be generated."

        interpretation_meta = de.get_interpretation_metadata(
            result, geometry_result, fft_result=fft_result
        )

        # 5. user explanation agent
        print("User Explanation Agent: Generating user-facing explanation...")
        explanation_layperson = ue.generate_user_explanation(
            domain_report, interpretation_meta
        )

        # 6. Build JSON record
        video_dict = {
            "id": i,
            "title": video_filename,
            "video_filename": video_filename,
            "video_url": "/videos/" + video_filename,
            "score": round(result["average_score"], 4),
            "max_fake_score": round(result["max_fake_score"], 4),
            "frames_checked": result["frames_checked"],
            "heatmap_url": "/heatmaps/" + result["heatmap_file"],
            "max_score_frame_url": "/frames/" + result["max_score_frame"],
            "confidence": extract_confidence_for_json(result),
            "most_suspicious_window": result["most_suspicious_window"],
            "windows": result["windows"],
            "explanations": {
                "domain_report": domain_report,
                "layperson": explanation_layperson,
            },
            "interpretation": interpretation_meta,
            "activation_distribution": result.get("global_activation_distribution"),
            "fft_analysis": fft_result,
            "geometry": {
                "success": geometry_result.get("success", False),
                "average_eye_asymmetry": geometry_result.get("average_eye_asymmetry") if geometry_result.get("success") else None,
                "max_eye_asymmetry": geometry_result.get("max_eye_asymmetry") if geometry_result.get("success") else None,
                "mouth_movement_variance": geometry_result.get("mouth_movement_variance") if geometry_result.get("success") else None,
                "average_temporal_jitter": geometry_result.get("average_temporal_jitter") if geometry_result.get("success") else None,
            },
        }

        analysed_videos.append(video_dict)

        worst_w = result["most_suspicious_window"]
        print(f"score={video_dict['score']} | max={video_dict['max_fake_score']} | "
              f"verdict={interpretation_meta['verdict']}")
        print(f"Worst window: frames {worst_w['start_frame']}–{worst_w['end_frame']} "
              f"avg={worst_w['avg_score']}")
        print(f"Cues: {interpretation_meta['selected_cues']}")

    return analysed_videos



# generate explanations only 
def regenerate_explanations(json_path: str) -> list[dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        videos = json.load(f)

    print(f"Regenerating explanations for {len(videos)} videos...")

    for i, video in enumerate(videos):
        print(f"\n[{i+1}/{len(videos)}] {video.get('title', 'unknown')}")

        # Baue ein minimales result-Dict aus den gespeicherten Daten
        result = {
            "average_score": video.get("score", 0.0),
            "max_fake_score": video.get("max_fake_score", 0.0),
            "most_suspicious_window": video.get("most_suspicious_window", {}),
            "temporal_confidence": video.get("confidence", {}).get("temporal", {}),
            "global_activation_distribution": video.get("activation_distribution", {}),
            "frame_results": [],  # Nicht mehr verfügbar, aber OK
            "heatmap_file": video.get("heatmap_url", "").replace("/heatmaps/", ""),
        }

        geometry_result = video.get("geometry", {"success": False})
        fft_result = video.get("fft_analysis", None)

        # Domain Agent
        print("Domain Explanation Agent: Generating forensic domain report...")
        domain_report = de.generate_explanation(
            result, geometry_result, HEATMAP_FOLDER, fft_result=fft_result
        )

        if not domain_report or domain_report.startswith("Fehler") or domain_report.startswith("Error"):
            print(f"{domain_report[:80] if domain_report else 'None'}")
            domain_report = "Forensischer Bericht konnte nicht generiert werden."

        # Metadata
        interpretation_meta = de.get_interpretation_metadata(
            result, geometry_result, fft_result=fft_result
        )

        # User Agent
        print("User Explanation Agent: Generating user-facing explanation...")
        explanation_layperson = ue.generate_user_explanation(
            domain_report, interpretation_meta
        )

        # Update
        video["explanations"] = {
            "domain_report": domain_report,
            "layperson": explanation_layperson,
        }
        video["interpretation"] = interpretation_meta

        print(f"verdict={interpretation_meta['verdict']}")
        print(f"{interpretation_meta['selected_cues']}")

    return videos


def save_to_json(data: object, export_path: str) -> None:
    os.makedirs(os.path.dirname(export_path), exist_ok=True)


    def clean(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(item) for item in obj]
        return obj

    cleaned = clean(data)

    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=4, ensure_ascii=False)

    n = len(data) if isinstance(data, list) else "baseline"
    print(f"\nSaved ({n} items) in {export_path}")



def parse_args():
    parser = argparse.ArgumentParser(description="Deepfake detection pipeline")
    parser.add_argument(
        "--mode",
        choices=["analyse", "baseline", "test", "explain"],
        default="analyse",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    if args.mode == "explain":
        print("- EXPLAIN-ONLY MODE -")
        if not os.path.exists(JSON_OUTPUT_PATH):
            print(f"Error: {JSON_OUTPUT_PATH} not found. Initial analysis has to be made first.")
        else:
            results = regenerate_explanations(JSON_OUTPUT_PATH)
            save_to_json(results, JSON_OUTPUT_PATH)

    elif args.mode == "baseline":
        print("- BASELINE MODE -")
        video_list = load_baseline_videos()
        video_list = video_list[:]  
        print(f"Found {len(video_list)} authentic videos.")
        baseline_stats = compute_baseline(video_list)
        if baseline_stats:
            save_to_json(baseline_stats, BASELINE_JSON_PATH)

    elif args.mode == "test":
        print("- TEST MODE -")
        video_list = load_test_video()
        results = analyse(video_list)
        save_to_json(results, JSON_OUTPUT_PATH)

    else:
        print("- ANALYSE MODE -")
        video_list = load_videos()
        print(f"Found {len(video_list)} videos in {VIDEO_FOLDER}.")
        results = analyse(video_list)
        save_to_json(results, JSON_OUTPUT_PATH)