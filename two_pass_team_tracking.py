import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm
from ultralytics import YOLO

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
import umap

try:
    import mobileclip
except Exception as exc:  # pragma: no cover - optional dependency guard
    mobileclip = None
    MOBILECLIP_IMPORT_ERROR = exc
else:
    MOBILECLIP_IMPORT_ERROR = None

from team_detection_yolo import build_config


TeamPoint = Tuple[np.ndarray, np.ndarray, int, Optional[int], float]


@dataclass
class TwoPassConfig:
    view: str
    video_path: str
    output_path: str
    yolo_model_path: str
    person_class_id: int
    roi_points: Tuple[Tuple[int, int], ...]
    conf_threshold: float
    iou_threshold: float
    imgsz: int
    tracker: str = "botsort"
    sample_stride: int = 5
    max_embeddings: int = 5000
    random_seed: int = 42
    show_debug: bool = True


class MobileClipEmbedder:
    def __init__(self, model_name: str = "mobileclip_s2", device: Optional[str] = None):
        if mobileclip is None:
            raise ImportError(f"mobileclip non disponibile: {MOBILECLIP_IMPORT_ERROR}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(model_name)
        self.model = self.model.to(self.device).eval()

    def encode(self, crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().astype(np.float32).reshape(-1)


class TwoPassTeamTracker:
    def __init__(self, config: TwoPassConfig):
        self.config = config
        self.embedder = MobileClipEmbedder()
        self.reducer: Optional[umap.UMAP] = None
        self.kmeans: Optional[KMeans] = None
        self.random = random.Random(config.random_seed)

    def pass_1_fit_global_clusters(self) -> None:
        cap = cv2.VideoCapture(self.config.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Impossibile aprire il video: {self.config.video_path}")

        yolo = self._build_yolo_model()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        roi_mask = self._build_roi_mask(height, width)

        embeddings: List[np.ndarray] = []
        seen_embeddings = 0
        frame_idx = 0

        try:
            pbar = tqdm(total=total_frames or None, desc="PASSO 1 - clustering warmup", unit="frame")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % self.config.sample_stride == 0:
                    boxes = self._detect_player_boxes(yolo, frame, roi_mask)
                    for box in boxes:
                        crop = crop_center_for_embedding(frame, box)
                        embedding = self.embedder.encode(crop)
                        if embedding is not None:
                            self._append_with_reservoir(embeddings, embedding, seen_embeddings)
                            seen_embeddings += 1

                frame_idx += 1
                pbar.update(1)
        finally:
            cap.release()
            pbar.close()

        if len(embeddings) < 2:
            raise RuntimeError(
                f"Embedding insufficienti per KMeans: raccolti {len(embeddings)} vettori."
            )

        embedding_matrix = np.asarray(embeddings, dtype=np.float32)
        print(f"[PASSO 1] Embedding raccolti: {embedding_matrix.shape}")

        self.reducer = umap.UMAP(n_components=2, random_state=self.config.random_seed)
        reduced = self.reducer.fit_transform(embedding_matrix)
        self.kmeans = KMeans(n_clusters=2, random_state=self.config.random_seed, n_init="auto")
        self.kmeans.fit(reduced)

        counts = np.bincount(self.kmeans.labels_, minlength=2)
        print(f"[PASSO 1] Cluster globali fittati. Team 0={counts[0]} campioni, Team 1={counts[1]} campioni")

    def pass_2_track_from_start(self) -> None:
        if self.reducer is None or self.kmeans is None:
            raise RuntimeError("Esegui prima pass_1_fit_global_clusters().")

        cap = cv2.VideoCapture(self.config.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Impossibile riaprire il video: {self.config.video_path}")

        yolo = self._build_yolo_model()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        roi_mask = self._build_roi_mask(height, width)
        roi_np = np.array(self.config.roi_points, dtype=np.int32)

        Path(self.config.output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            self.config.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
            True,
        )

        tracker_file = "bytetrack.yaml" if self.config.tracker == "bytetrack" else "botsort.yaml"
        window_name = "Two-Pass Team Tracking"
        if self.config.show_debug:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 900, 520)

        try:
            pbar = tqdm(total=total_frames or None, desc="PASSO 2 - tracking", unit="frame")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                detections = self._track_player_boxes(yolo, frame, roi_mask, tracker_file)
                overlay = self._draw_tracking_overlay(frame, detections, roi_np)
                writer.write(overlay)

                if self.config.show_debug:
                    cv2.imshow(window_name, overlay)
                    if cv2.waitKey(1) == 27:
                        break

                pbar.update(1)
        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()
            pbar.close()

        print(f"[DONE] Output salvato in: {self.config.output_path}")

    def predict_team(self, frame: np.ndarray, box: np.ndarray) -> Optional[int]:
        if self.reducer is None or self.kmeans is None:
            return None

        crop = crop_center_for_embedding(frame, box)
        embedding = self.embedder.encode(crop)
        if embedding is None:
            return None

        reduced = self.reducer.transform(np.atleast_2d(embedding))
        return int(self.kmeans.predict(reduced)[0])

    def _append_with_reservoir(
        self,
        embeddings: List[np.ndarray],
        embedding: np.ndarray,
        seen_embeddings: int,
    ) -> None:
        if len(embeddings) < self.config.max_embeddings:
            embeddings.append(embedding)
            return

        replacement_idx = self.random.randint(0, seen_embeddings)
        if replacement_idx < self.config.max_embeddings:
            embeddings[replacement_idx] = embedding

    def _build_yolo_model(self) -> YOLO:
        return YOLO(self.config.yolo_model_path)

    def _build_roi_mask(self, height: int, width: int) -> np.ndarray:
        roi_np = np.array(self.config.roi_points, dtype=np.int32)
        roi_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [roi_np], 255)
        return roi_mask

    def _detect_player_boxes(
        self,
        yolo: YOLO,
        frame: np.ndarray,
        roi_mask: np.ndarray,
    ) -> List[np.ndarray]:
        results = yolo(
            frame,
            verbose=False,
            conf=self.config.conf_threshold,
            imgsz=self.config.imgsz,
            iou=self.config.iou_threshold,
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        return [
            box
            for cls_id, box in zip(classes, boxes)
            if cls_id == self.config.person_class_id and is_box_in_roi(box, roi_mask)
        ]

    def _track_player_boxes(
        self,
        yolo: YOLO,
        frame: np.ndarray,
        roi_mask: np.ndarray,
        tracker_file: str,
    ) -> List[TeamPoint]:
        results = yolo.track(
            frame,
            persist=True,
            tracker=tracker_file,
            verbose=False,
            conf=self.config.conf_threshold,
            imgsz=self.config.imgsz,
            iou=self.config.iou_threshold,
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy().astype(float) if result.boxes.conf is not None else np.ones(len(boxes))
        track_ids = (
            result.boxes.id.cpu().numpy().astype(int)
            if result.boxes.id is not None
            else np.array([-1] * len(boxes))
        )

        detections: List[TeamPoint] = []
        for cls_id, box, track_id, score in zip(classes, boxes, track_ids, scores):
            if cls_id != self.config.person_class_id or not is_box_in_roi(box, roi_mask):
                continue
            team_id = self.predict_team(frame, box)
            detections.append((box, np.zeros(frame.shape[:2], dtype=np.uint8), int(track_id), team_id, float(score)))
        return detections

    def _draw_tracking_overlay(
        self,
        frame: np.ndarray,
        detections: List[TeamPoint],
        roi_points: np.ndarray,
    ) -> np.ndarray:
        output = frame.copy()
        cv2.polylines(output, [roi_points], True, (0, 255, 0), 2)

        for box, _, track_id, team_id, score in detections:
            x1, y1, x2, y2 = map(int, box)
            color = team_color(team_id)
            label = f"ID {track_id} | Team {team_id if team_id is not None else 'N/D'} | {score:.2f}"

            cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                output,
                label,
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
                lineType=cv2.LINE_AA,
            )

        cv2.putText(
            output,
            f"Tracked players: {len(detections)}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
            lineType=cv2.LINE_AA,
        )
        return output


def crop_center_for_embedding(
    frame: np.ndarray,
    box: np.ndarray,
    zoom_scale: float = 0.6,
) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = map(float, box)
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return None

    center_x = x1 + width / 2.0
    center_y = y1 + height / 2.0
    side = min(width, height) * zoom_scale
    frame_h, frame_w = frame.shape[:2]

    crop_x1 = max(0, int(np.floor(center_x - side / 2.0)))
    crop_y1 = max(0, int(np.floor(center_y - side / 2.0)))
    crop_x2 = min(frame_w, int(np.ceil(center_x + side / 2.0)))
    crop_y2 = min(frame_h, int(np.ceil(center_y + side / 2.0)))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None

    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    return crop if crop.size > 0 else None


def is_box_in_roi(box: np.ndarray, roi_mask: np.ndarray) -> bool:
    x1, y1, x2, y2 = map(int, box)
    height, width = roi_mask.shape[:2]
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    foot_y = y2

    if 0 <= foot_y < height and 0 <= center_x < width and roi_mask[foot_y, center_x] > 0:
        return True
    if 0 <= center_y < height and 0 <= center_x < width and roi_mask[center_y, center_x] > 0:
        return True
    return False


def team_color(team_id: Optional[int]) -> Tuple[int, int, int]:
    if team_id == 0:
        return (40, 40, 230)
    if team_id == 1:
        return (230, 230, 230)
    return (0, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-pass offline team clustering + tracking su video basket."
    )
    parser.add_argument("view", choices=["frontal", "left", "right"])
    parser.add_argument("--video", default=None, help="Override del video locale da processare.")
    parser.add_argument("--output", default=None, help="Path output video.")
    parser.add_argument("--pre-trained", action="store_true", help="Usa yolov8n-seg person class 0.")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="botsort")
    parser.add_argument("--sample-stride", type=int, default=5, help="Passo 1: usa 1 frame ogni N.")
    parser.add_argument("--max-embeddings", type=int, default=5000, help="Cap RAM sul buffer globale.")
    parser.add_argument("--no-windows", action="store_true")
    return parser.parse_args()


def build_two_pass_config(args: argparse.Namespace) -> TwoPassConfig:
    base_config = build_config(args.view)
    if args.pre_trained:
        base_config.yolo_model_path = "yolov8n-seg.pt"
        base_config.person_class_id = 0

    video_path = args.video or base_config.video_path
    output_path = args.output or base_config.output_path.replace("yolo_seg_", "two_pass_team_track_")

    return TwoPassConfig(
        view=args.view,
        video_path=video_path,
        output_path=output_path,
        yolo_model_path=base_config.yolo_model_path,
        person_class_id=base_config.person_class_id,
        roi_points=base_config.roi_points,
        conf_threshold=base_config.yolo_conf_threshold,
        iou_threshold=base_config.yolo_iou_threshold,
        imgsz=base_config.yolo_imgsz,
        tracker=args.tracker,
        sample_stride=max(1, args.sample_stride),
        max_embeddings=max(2, args.max_embeddings),
        show_debug=not args.no_windows,
    )


def main() -> None:
    args = parse_args()
    config = build_two_pass_config(args)
    tracker = TwoPassTeamTracker(config)

    ### PASSO 1: CALCOLO CENTROIDI GLOBALI
    tracker.pass_1_fit_global_clusters()

    ### PASSO 2: TRACKING E INFERENZA DA CAPO
    tracker.pass_2_track_from_start()


if __name__ == "__main__":
    main()
