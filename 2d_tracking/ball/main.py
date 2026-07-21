import os
import cv2
import sys
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from networkx import config
import numpy as np
import torch
from PIL import Image
import mobileclip
from ball_tracking import BallTracking, BallTrackingConfig, TrackedBall
from ball_kalman_tracker import BallKalmanTracker
from detection_memory import DetectionMemory
from gating import Gating
from semantic_filter import SemanticFilter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from detection import YoloDetector, RTDETRDetector
from trajectory_manager import TrajectoryManager
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D ball tracking with YOLO/RT-DETR and Kalman")
    parser.add_argument("--view", choices=["frontal", "left", "right"], default="frontal",
                        help="Camera view to process (default: frontal)")
    parser.add_argument("--detector", choices=["yolo", "rt-detr"], default="yolo",
                        help="Object detector to use: 'yolo' or 'rtdetr' (default: yolo)")
    parser.add_argument("--no-display", action="store_true", help="Disable display windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BallTrackingConfig.for_camera(args.view)
    config.show_debug = not args.no_display
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))

    clip_name = "out13"
    if args.view == "frontal":
        clip_name = "out13"
    elif args.view == "left":
        clip_name = "out4"
    elif args.view == "right":
        clip_name = "out2"
    video_path  = os.path.join(_PROJECT_ROOT, "dataset", "tracking_02", clip_name + ".mp4")
    output_path = os.path.join(_PROJECT_ROOT, "tmp_output", f"output_ball_tracking_{args.view}_{args.detector}.mp4")
    
    # Selezione dinamica del percorso del modello in base al detector scelto
    if args.detector == "rtdetr":
        model_path = os.path.join(_PROJECT_ROOT, "models", "rtdetr_ball_detector.pt")
    else:
        model_path = os.path.join(_PROJECT_ROOT, "models", "yolo_ball_detector.pt")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    processor = VideoProcessor(
        video_path=video_path,
        window_name=f"2D Ball Tracking ({args.detector.upper()}) - {args.view}",
        show_window=config.show_debug
    )
    config.fps = processor.cap.get(cv2.CAP_PROP_FPS) or config.fps
    buffer = VideoBuffer(output_path, fps=config.fps)

    # Inizializzazione condizionale del rivelatore
    if args.detector == "rtdetr":
        detector = RTDETRDetector(
            model_path=model_path,
            conf_threshold=config.min_detection_score,
            imgsz=640,  
            class_id=0, 
            device=device
        )
    else:
        detector = YoloDetector(
            model_path=model_path,
            conf_threshold=config.min_detection_score,
            imgsz=1280,
            class_id=0,
            device=device
        )

    ball_tracking = BallTracking(config, device=device)
    trajectory_manager = TrajectoryManager(max_trail_len=100)

    print(f"Avvio tracking per vista: {args.view}")
    
    last_frame = None
    last_frame_idx = None
    last_tracked_ball = None
    last_detections = []
    full_trajectory_image_path = os.path.splitext(output_path)[0] + "_full_trajectory.jpg"

    try:
        frame_idx = 1
        while args.max_frames is None or frame_idx <= args.max_frames:
            ret, frame = processor.cap.read()
            if not ret:
                break

            detections = detector.detect(frame)
            tracked_ball = ball_tracking.track(frame, detections, frame_idx)
            last_frame = frame.copy()
            last_frame_idx = frame_idx
            last_tracked_ball = tracked_ball
            last_detections = detections

            active_tracks = ball_tracking.get_active_track(tracked_ball)
            trails = trajectory_manager.update(active_tracks, frame_idx)

            annotated = frame.copy()
            drawer = FrameDrawer(annotated)
            drawer.draw_ball(tracked_ball, detections, trails, frame_idx, config.min_detection_score)
            drawer.draw_semantic_filtered_detections(detections, ball_tracking, config.min_detection_score, config.reverify_radius_threshold, frame)
            drawer.draw_static_detections(detections, ball_tracking)

            buffer.add_frame(annotated)

            status = (
                f"Src: {tracked_ball.source} | Missed: {tracked_ball.missed_frames}"
                if tracked_ball else "Tracker inactive"
            )
            print(f"[{args.view}] Frame {frame_idx:04d} | Det: {len(detections)} | {status}")

            if config.show_debug:
                cv2.imshow(processor.window_name, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    finally:
        if last_frame is not None and last_frame_idx is not None:
            full_trajectory_frame = last_frame.copy()
            full_trajectory_drawer = FrameDrawer(full_trajectory_frame)
            
            # Ricaviamo i trail offline
            offline_trails = trajectory_manager.post_process_offline()
            
            # Correzione: usiamo 'trails' invece di 'trails_override'
            full_trajectory_drawer.draw_ball(
                tracked_ball=last_tracked_ball,
                detections=last_detections,
                trails=offline_trails,
                frame_idx=last_frame_idx,
                min_detection_score=config.min_detection_score,
                trail_max_points=None,
            )
            cv2.imwrite(full_trajectory_image_path, full_trajectory_drawer.get_frame())
            print(f"[{args.view}] Ultimo frame con traiettoria completa salvato in: {full_trajectory_image_path}")

        processor.close()
        buffer.save()
        print(f"[{args.view}] Output salvato in: {output_path}")

if __name__ == "__main__":
    main()
