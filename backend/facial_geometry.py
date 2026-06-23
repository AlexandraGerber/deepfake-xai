
"""
MediaPipe-based facial geometry analyser for deepfake detection.
Computes eye asymmetry, mouth aspect ratio, and temporal landmark jitter.
Functions calculate_metrics and compute_relative_jitter were written with the help ChatGPT-5.2 (OpenAI)
"""

import cv2
import mediapipe as mp
import numpy as np
import os


class FacialGeometryAnalyser:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # landmark indices
        self.LEFT_EYE_TOP = 386
        self.LEFT_EYE_BOTTOM = 374
        self.LEFT_EYE_INNER = 362
        self.LEFT_EYE_OUTER = 263

        self.RIGHT_EYE_TOP = 159
        self.RIGHT_EYE_BOTTOM = 145
        self.RIGHT_EYE_INNER = 133
        self.RIGHT_EYE_OUTER = 33

        self.MOUTH_TOP = 13
        self.MOUTH_BOTTOM = 14
        self.MOUTH_LEFT = 61
        self.MOUTH_RIGHT = 291

    def _euclidean_distance(self, pt1, pt2):
        return np.linalg.norm(pt1 - pt2)

    # written with the help of ChatGPT-5.2 (OpenAI)
    def calculate_metrics(self, landmarks, width, height):
        """Computes geometric ratios from 3D landmark coordinates."""
        pts = np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks])

        # eye Aspect Ratios
        left_val = self._euclidean_distance(pts[self.LEFT_EYE_TOP], pts[self.LEFT_EYE_BOTTOM])
        left_hor = self._euclidean_distance(pts[self.LEFT_EYE_INNER], pts[self.LEFT_EYE_OUTER])
        left_ear = left_val / max(1e-6, left_hor)

        right_val = self._euclidean_distance(pts[self.RIGHT_EYE_TOP], pts[self.RIGHT_EYE_BOTTOM])
        right_hor = self._euclidean_distance(pts[self.RIGHT_EYE_INNER], pts[self.RIGHT_EYE_OUTER])
        right_ear = right_val / max(1e-6, right_hor)

        eye_asymmetry = abs(left_ear - right_ear)

        # mouth Aspect Ratio
        mouth_val = self._euclidean_distance(pts[self.MOUTH_TOP], pts[self.MOUTH_BOTTOM])
        mouth_hor = self._euclidean_distance(pts[self.MOUTH_LEFT], pts[self.MOUTH_RIGHT])
        mouth_mar = mouth_val / max(1e-6, mouth_hor)

        return {
            "left_ear": round(float(left_ear), 4),
            "right_ear": round(float(right_ear), 4),
            "eye_asymmetry": round(float(eye_asymmetry), 4),
            "mouth_mar": round(float(mouth_mar), 4),
            "raw_points": pts,
        }

    # written with the help of ChatGPT-5.2 (OpenAI)
    def _compute_relative_jitter(self, prev_pts, curr_pts):
        """Landmark displacement relative to nose bridge. Removes head motion)."""
        NOSE_ANCHOR = [1, 2, 168]
        nose_delta = np.mean([curr_pts[i] - prev_pts[i] for i in NOSE_ANCHOR], axis=0)
        residual = np.mean([
            np.linalg.norm((curr_pts[j] - prev_pts[j]) - nose_delta)
            for j in range(len(prev_pts))
        ])
        return residual

    def analyse_video(self, video_path: str, frame_step: int = 5) -> dict:
        """Analyses a video for geometric anomalies across frames."""
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            return {"success": False, "error": f"Cannot open video: {video_path}"}

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.basename(video_path)

        metrics_timeline = []

        for count in range(0, total_frames, frame_step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, count)
            success, frame = capture.read()
            if not success:
                continue

            height, width, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                metrics = self.calculate_metrics(landmarks, width, height)
                metrics["frame_index"] = count
                metrics_timeline.append(metrics)

        capture.release()

        if not metrics_timeline:
            return {"success": False, "error": "No face was found in the video."}

        # temporal jitter
        jitter_values = []
        for i in range(1, len(metrics_timeline)):
            prev_pts = metrics_timeline[i - 1]["raw_points"]
            curr_pts = metrics_timeline[i]["raw_points"]
            jitter_values.append(self._compute_relative_jitter(prev_pts, curr_pts))

        asymmetries = [m["eye_asymmetry"] for m in metrics_timeline]
        mouth_ratios = [m["mouth_mar"] for m in metrics_timeline]

        # clean up raw points from output
        for m in metrics_timeline:
            m.pop("raw_points", None)

        return {
            "success": True,
            "total_frames_analyzed": len(metrics_timeline),
            "average_eye_asymmetry": round(float(np.mean(asymmetries)), 4),
            "max_eye_asymmetry": round(float(np.max(asymmetries)), 4),
            "mouth_movement_variance": round(float(np.var(mouth_ratios)), 4),
            "average_temporal_jitter": round(float(np.mean(jitter_values)), 4) if jitter_values else 0.0,
            "timeline": metrics_timeline,
        }