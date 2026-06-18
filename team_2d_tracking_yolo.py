"""
Tracking multi-oggetto 2D dei giocatori di basket tramite YOLOv8 (yolov8n-seg) e ByteTrack.

Estende la logica di detection di team_detection_yolo_pretrained.py integrando il tracking,
la visualizzazione degli ID dei giocatori e le loro traiettorie (foot-point tracking).
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from team_detection_yolo import (
    build_config,
)
from tracking_engine import (
    TrackerConfig,
    YoloPlayerTracker,
    AppearanceEncoder,
    MobileClipTeamClassifier,
    load_torchreid_feature_extractor,
    _build_similarity_matrix,
)
from tracking_visualization import (
    draw_overlay,
    _save_similarity_matrix_plot,
)


# Struttura Mock per TrackerEvaluator._track_box()
class MockTrack:
    def __init__(self, t_id: int, x: float, y: float, w: float, h: float):
        self.track_id = t_id
        self.state = "Confirmed"
        self.predicted_centroid = (x + w / 2.0, y + h / 2.0)
        
        class MockBBox:
            def __init__(self, mx: float, my: float, mw: float, mh: float):
                self.x, self.y, self.w, self.h = mx, my, mw, mh
        self.current_bbox = MockBBox(x, y, w, h)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tracker 2D multi-oggetto con YOLOv8 e scelta di tracker"
    )
    parser.add_argument(
        "view",
        choices=["frontal", "left", "right"],
        help="Vista da utilizzare (frontal | left | right)",
    )
    parser.add_argument(
        "--pre-trained",
        action="store_true",
        help="Usa il modello YOLOv8n-seg pre-addestrato e mostra le maschere",
    )
    parser.add_argument(
        "--tracker",
        choices=["bytetrack", "botsort"],
        default="botsort",
        help="Scegli il backend di tracking: bytetrack o botsort",
    )
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disattiva la visualizzazione a schermo",
    )
    parser.add_argument(
        "--reid-model",
        default="./models/re_id_special.pth.tar-30",
        help="Percorso al checkpoint OSNet Re-ID da usare per gli embedding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(args.view)

    if args.pre_trained:
        config.yolo_model_path = "yolov8n-seg.pt"
        config.show_masks = True
        config.person_class_id = 0
    else:
        config.yolo_model_path = "best_persons.pt"
        config.show_masks = False
        config.person_class_id = 1

    if args.no_windows:
        config.show_debug = False

    tracker_config = TrackerConfig(use_color_identity_fix=config.show_masks, team_view=args.view)

    appearance_encoder = None
    team_classifier = None
    reid_model_path = Path(args.reid_model)
    if not reid_model_path.is_absolute():
        reid_model_path = Path(__file__).resolve().parent / reid_model_path

    if reid_model_path.exists():
        try:
            print(f"[INFO] Caricamento OSNet Re-ID da: {reid_model_path}")
            appearance_encoder = AppearanceEncoder(
                feature_extractor=load_torchreid_feature_extractor(reid_model_path),
                tracker_config=tracker_config,
            )
        except Exception as exc:
            appearance_encoder = None
            print(f"[WARN] Impossibile caricare il modello OSNet Re-ID: {exc}. Verrà usato l'encoder fallback.")
    else:
        print(f"[WARN] Checkpoint OSNet non trovato: {reid_model_path}. Verrà usato l'encoder fallback.")

    try:
        print(f"[INFO] Caricamento MobileCLIP team classifier per vista: {args.view}")
        team_classifier = MobileClipTeamClassifier(tracker_config=tracker_config)
    except Exception as exc:
        print(f"[WARN] Team classifier MobileCLIP disabilitato: {exc}")

    # Personalizziamo il percorso dell'output per evidenziare il tracking
    config.output_path = config.output_path.replace("yolo_seg_", "yolo_track_")

    # Inizializziamo il tracker esteso
    tracker = YoloPlayerTracker(
        model_path=config.yolo_model_path,
        conf_threshold=config.yolo_conf_threshold,
        imgsz=config.yolo_imgsz,
        iou_threshold=config.yolo_iou_threshold,
        show_masks=config.show_masks,
        person_class_id=config.person_class_id,
        tracker_type=args.tracker,
        tracker_config=tracker_config,
        appearance_encoder=appearance_encoder,
        team_classifier=team_classifier,
    )

    # Determina il prefisso delle etichette corretto in base alla vista
    if args.view == "frontal":
        gt_prefix = "out13"
    elif args.view == "left":
        gt_prefix = "out4"
    elif args.view == "right":
        gt_prefix = "out2"
    else:
        gt_prefix = ""

    # Carica TrackerEvaluator se disponibile
    try:
        from evaluation_utils import TrackerEvaluator
        evaluator = TrackerEvaluator(labels_dir="./dataset/labels/", label_prefix=gt_prefix)
        print("[INFO] Evaluator caricato con successo.")
    except (ImportError, Exception) as exc:
        evaluator = None
        print(f"[WARN] Valutazione tracking disabilitata o errore di caricamento: {exc}")

    # Maschera ROI
    roi_np = np.array(config.roi_points, dtype=np.int32)
    tracker.slot_manager.reset()

    pbar = tqdm(desc="Processing frames", unit="frame")

    # Riuso pipeline video
    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Costruisci la ROI mask una sola volta
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_np], 255)

    # Scrittore video
    Path(config.output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(config.output_path, fourcc, fps, (width, height), True)

    window_name = "Player Tracking"
    if config.show_debug:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 450)

    frame_count = 0
    frame_idx = 1  # L'allineamento del dataset parte da 1

    results_dir = None
    if config.save_frame_similarity_debug:
        results_dir = Path("./tmp_output/results")
        results_dir.mkdir(parents=True, exist_ok=True)
        tracker.debug_similarity_baseline = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Eseguiamo il tracking & estrazione
            boxes, masks, track_ids = tracker.detect(frame, roi_mask=roi_mask)

            # Valutazione
            if evaluator is not None:
                confirmed_tracks = []
                for box, tid in zip(boxes, track_ids):
                    if tid < 0:
                        continue
                    bx1, by1, bx2, by2 = box
                    bw = bx2 - bx1
                    bh = by2 - by1
                    confirmed_tracks.append(MockTrack(tid, bx1, by1, bw, bh))
                evaluator.update_evaluation(frame_idx, width, height, confirmed_tracks)

            # Estensione e composizione dell'overlay sul frame
            overlay = draw_overlay(
                frame=frame,
                boxes=boxes,
                masks=masks,
                track_ids=track_ids,
                track_history=tracker.track_history,
                roi_points=roi_np,
                view_config=config,
                tracker_config=tracker.tracker_config,
                slot_summary=tracker.slot_manager.get_slot_summary(),
            )

            if config.save_frame_similarity_debug and results_dir is not None:
                current_embeddings = tracker.slot_manager.get_slot_embeddings()
                if tracker.debug_similarity_baseline is None:
                    tracker.debug_similarity_baseline = current_embeddings.copy()
                similarity_matrix = _build_similarity_matrix(
                    tracker.debug_similarity_baseline,
                    current_embeddings,
                    tracker.slot_manager.max_slots,
                )
                frame_name = results_dir / f"frame_{frame_idx:05d}.png"
                matrix_name = results_dir / f"similarity_{frame_idx:05d}.png"
                cv2.imwrite(str(frame_name), overlay)
                _save_similarity_matrix_plot(similarity_matrix, matrix_name)

            # Scrittura su file
            writer.write(overlay)

            # Visualizzazione a schermo
            if config.show_debug:
                cv2.imshow(window_name, overlay)
                if cv2.waitKey(1) == 27:  # ESC per uscire
                    break

            frame_count += 1
            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if evaluator is not None:
        evaluator.compute_summary()

    print(f"[DONE] {frame_count} frame elaborati correttamente. Video salvato in: {config.output_path}")


if __name__ == "__main__":
    main()
