import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import os
from PIL import Image
from facenet_pytorch import MTCNN
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import yaml

with open("xception.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

xception_config = config["backbone_config"]

from xception_arch import Xception  # deepfake bench xception class


class XceptionWrapper(nn.Module):
    """Wrapper so GradCAM gets a tensor, not a tuple."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output, _ = self.model(x)
        return output


class DeepfakeDetector:
    def __init__(self, weights_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initialising XceptionNet detector on: {self.device}")

        # MTCNN needs images size of 256 for deepfake bench 
        # output is compatible with xception weights
        self.mtcnn = MTCNN(image_size=256, select_largest=True, device=self.device)

        # load Xception with config values
        self.model = Xception(xception_config)

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"No weights found at: {weights_path}")

        print(f"Loading XceptionNet weights from: {weights_path}")
        state_dict = torch.load(weights_path, map_location=self.device)

        # Remove backbone. prefix added by deepfake bench checkpoint 
        new_state_dict = {}
        for key, value in state_dict.items():
            clean_key = key.replace("backbone.", "")
            new_state_dict[clean_key] = value

 
        # strict=False so checkpoints don't have to match exactly 
        self.model.load_state_dict(new_state_dict, strict=False)

        self.model = self.model.to(self.device)
        self.model.eval()

        self.grad_cam_model = XceptionWrapper(self.model).to(self.device)
        self.grad_cam_model.eval()

   
   

    def get_temporal_confidence(self, all_scores: list[float]) -> dict:
        """
        Measures score consistency across frames.
        Mean of 0.5 -> confidence = 0 (too scattered to be reliable)
        """
        std = float(np.std(all_scores))
        confidence = float(max(0.0, 1.0 - (2.0 * std)))
        return {"std": std, "confidence": confidence}



    def generate_gradcam(self, tensor_cpu: torch.Tensor) -> tuple:
        """
        Applies Grad-CAM to final BatchNorm layer (bn4), spatial information is still intact here.
        Returns RGB array, grayscale CAM array and normalised face image.
        """
        input_tensor = tensor_cpu.unsqueeze(0).to(self.device)
        target_layers = [self.grad_cam_model.model.bn4]

        cam = GradCAM(model=self.grad_cam_model, target_layers=target_layers)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]


        # change from -1, 1 to 0, 1 for visualisation
        face_img = tensor_cpu.permute(1, 2, 0).numpy()
        face_img = np.clip((face_img * 0.5) + 0.5, 0, 1).astype(np.float32)

        visualisation = show_cam_on_image(face_img, grayscale_cam, use_rgb=True)
        return visualisation, grayscale_cam, face_img

 
 
 
    def get_activation(self, grayscale_cam: np.ndarray) -> dict:
        """
        Divides Grad-CAM activation map into five horizontal facial regions.
        Regions based on typical face proportions in 256x256 MTCNN crop.
        Returns proportion of total activation in each region.
        """
        h, _ = grayscale_cam.shape
        total_val = np.sum(grayscale_cam)

        if total_val == 0:
            return {
                "forehead": 0.0,
                "eyes": 0.0,
                "nose_cheeks": 0.0,
                "mouth": 0.0,
                "chin_jaw": 0.0,
            }

        regions = {
            "forehead":    (0.0,  0.25),
            "eyes":        (0.25, 0.48),
            "nose_cheeks": (0.48, 0.66),
            "mouth":       (0.66, 0.85),
            "chin_jaw":    (0.85, 1.0),
        }

        distribution = {}
        for name, (ymin, ymax) in regions.items():
            y_start, y_end = int(ymin * h), int(ymax * h)
            region_sum = np.sum(grayscale_cam[y_start:y_end, :])
            distribution[name] = round(float(region_sum / total_val), 4)

        return distribution




    def analyse_video_fast(
        self,
        video_path,
        frame_step=15,
        window_size=16,
        window_stride=4,
    ):
        """
        Scores + sliding window only for baseline calibration.
        Same as analyse_video without Grad-CAM.
        """
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            return {"success": False, "error": f"Cannot open video: {video_path}"}

        all_scores = []
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        for count in range(0, total_frames, frame_step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, count)
            success, frame = capture.read()
            if not success:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            face_tensor = self.mtcnn(pil_image)
            if face_tensor is None:
                continue


            # MTCNN output is already in -1, 1, no normalisation needed
            input_tensor = face_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                output, _ = self.model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                fake_probability = probabilities[0][1].item()

            all_scores.append(fake_probability)

        capture.release()

        if not all_scores:
            return {"success": False, "error": "No faces detected."}

        windows = []
        n = len(all_scores)

        if n >= window_size:
            for start in range(0, n - window_size + 1, window_stride):
                end = start + window_size
                w_scores = all_scores[start:end]
                windows.append({
                    "avg_score": round(float(np.mean(w_scores)), 4),
                    "std_score": round(float(np.std(w_scores)), 4),
                })
        else:
            windows.append({
                "avg_score": round(float(np.mean(all_scores)), 4),
                "std_score": round(float(np.std(all_scores)), 4),
            })

        most_suspicious_window = max(windows, key=lambda w: w["avg_score"])
        temporal_confidence = self.get_temporal_confidence(all_scores)

        return {
            "success": True,
            "average_score": float(np.mean(all_scores)),
            "max_fake_score": float(max(all_scores)),
            "frames_checked": len(all_scores),
            "temporal_confidence": temporal_confidence,
            "most_suspicious_window": most_suspicious_window,
        }



    def analyse_video(
        self,
        video_path,
        output_folder,
        frame_folder,
        frame_step=10,
        window_size=16,
        window_stride=4,
    ):
        """
        Full pipeline analysis: scores + sliding window + Grad-CAM.
        """
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            return {"success": False, "error": f"Cannot open video: {video_path}"}

        frame_results = []
        all_scores = []

        max_score = -1.0
        max_score_frame = None
        max_score_tensor = None
        max_heatmap_filename = None

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = os.path.basename(video_path)
        video_stem = os.path.splitext(video_name)[0]

        print(f"  Analysing {video_name} ({total_frames} frames, step={frame_step})...")

        os.makedirs(output_folder, exist_ok=True)
        os.makedirs(frame_folder, exist_ok=True)

        analysed_idx = 0

       
        # pass 1: score all frames, no grad cam 
        for count in range(0, total_frames, frame_step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, count)
            success, frame = capture.read()
            if not success:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            face_tensor = self.mtcnn(pil_image)
            if face_tensor is None:
                continue

            input_tensor = face_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                output, _ = self.model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                fake_probability = probabilities[0][1].item()

            frame_results.append({
                "frame_index": count,
                "analysed_index": analysed_idx,
                "score": round(fake_probability, 4),
                # heatmap fields will be filled after pass 2
                "heatmap_file": None,
                "heatmap_url": None,
                "activation_distribution": None,
            })

            if fake_probability > max_score:
                max_score = fake_probability
                max_score_frame = rgb_frame
                max_score_tensor = face_tensor.cpu()
                max_score_frame_idx = count

            all_scores.append(fake_probability)
            analysed_idx += 1

        capture.release()

        if not frame_results:
            return {"success": False, "error": "No faces detected in video."}

        print(f"  Analysed {len(frame_results)} frames. Max score: {max_score:.4f}")

        # pass 2: grad cam on max score frame
        visualisation, grayscale_cam, face_img = self.generate_gradcam(max_score_tensor)

        max_heatmap_filename = f"heatmap_{video_stem}_frame{max_score_frame_idx:06d}.jpg"
        heatmap_save_path = os.path.join(output_folder, max_heatmap_filename)
        Image.fromarray(visualisation).save(heatmap_save_path)

        activation_distribution = self.get_activation(grayscale_cam)

  
        for entry in frame_results:
            if entry["frame_index"] == max_score_frame_idx:
                entry["heatmap_file"] = max_heatmap_filename
                entry["heatmap_url"] = "/heatmaps/" + max_heatmap_filename
                entry["activation_distribution"] = activation_distribution
                break


        # save max score frame
        frame_filename = f"max_score_frame_{video_name}.jpg"
        Image.fromarray(max_score_frame).save(os.path.join(frame_folder, frame_filename))

        # sliding window
        windows = []
        num_analysed = len(frame_results)

        if num_analysed >= window_size:
            for start in range(0, num_analysed - window_size + 1, window_stride):
                end = start + window_size
                window_subset = frame_results[start:end]
                window_scores = [f["score"] for f in window_subset]
                windows.append({
                    "start_frame": window_subset[0]["frame_index"],
                    "end_frame":   window_subset[-1]["frame_index"],
                    "avg_score":   round(float(np.mean(window_scores)), 4),
                    "std_score":   round(float(np.std(window_scores)), 4),
                    "scores":      window_scores,
                })
        else:
            window_scores = [f["score"] for f in frame_results]
            windows.append({
                "start_frame": frame_results[0]["frame_index"],
                "end_frame":   frame_results[-1]["frame_index"],
                "avg_score":   round(float(np.mean(window_scores)), 4),
                "std_score":   round(float(np.std(window_scores)), 4),
                "scores":      window_scores,
            })

        most_suspicious_window = max(windows, key=lambda w: w["avg_score"])
        temporal_confidence = self.get_temporal_confidence(all_scores)

       
        # activation distribution - only cam data 
        global_distribution = activation_distribution

        return {
            "success": True,
            "average_score":    float(np.mean(all_scores)),
            "max_fake_score":   float(max_score),
            "frames_checked":   len(all_scores),
            "temporal_confidence": {
                "std":        temporal_confidence["std"],
                "confidence": temporal_confidence["confidence"],
                "note":       "Cross-frame score consistency.",
            },
            "global_activation_distribution": global_distribution,
            "windows":                  windows,
            "most_suspicious_window":   most_suspicious_window,
            "heatmap_file":             max_heatmap_filename,
            "max_score_frame":          frame_filename,
            "frame_results":            frame_results,

            "heatmap_array":            grayscale_cam,
            "max_score_face_img":       face_img,
        }