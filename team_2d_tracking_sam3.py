import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"] = "1"

import cv2
import numpy as np
import argparse  
from tqdm import tqdm  
from ultralytics.models.sam import SAM3VideoPredictor

from team_detection_yolo import build_config, YoloPlayerDetector

# ------------------------------------------------------------
# PARSER ARGOMENTI DA TERMINALE
# ------------------------------------------------------------
parser = argparse.ArgumentParser(description="Player Tracking con SAM-3")
parser.add_argument(
    "--no-window", 
    action="store_true", 
    help="Disabilita la visualizzazione della finestra video a schermo"
)
args = parser.parse_args()

show_window = not args.no_window

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
VIEW = "frontal"
REINIT_EVERY_N_FRAMES = 40   

SAM_MODEL = "./models/sam3.1_multiplex.pt"

# ------------------------------------------------------------
# INIT YOLO (tuo modello custom)
# ------------------------------------------------------------
config = build_config(VIEW)

detector = YoloPlayerDetector(
    model_path=config.yolo_model_path,
    conf_threshold=config.yolo_conf_threshold,
    imgsz=config.yolo_imgsz,
    iou_threshold=config.yolo_iou_threshold,
    show_masks=False,
    person_class_id=config.person_class_id,
)

# ------------------------------------------------------------
# VIDEO INIZIALIZZAZIONE
# ------------------------------------------------------------
cap = cv2.VideoCapture(config.video_path)

ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read video")

H, W = first_frame.shape[:2]
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# RE-SETTIAMO IL PUNTATORE DEL VIDEO AL FRAME 0
# Così il loop while rileggerà il frame 0 e rimarrà sincronizzato con SAM-3!
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# ------------------------------------------------------------
# ROI MASK
# ------------------------------------------------------------
roi_np = np.array(config.roi_points, dtype=np.int32)
roi_mask = np.zeros((H, W), dtype=np.uint8)
cv2.fillPoly(roi_mask, [roi_np], 255)

# ------------------------------------------------------------
# YOLO INIT DETECTIONS (FRAME 0)
# ------------------------------------------------------------
boxes, _ = detector.detect(first_frame, roi_mask=roi_mask)

if len(boxes) == 0:
    raise RuntimeError("No players detected in first frame")

# Convertiamo esplicitamente in una lista nativa di Python con float puliti (XYXY standard)
init_bboxes = [[float(coord) for coord in box] for box in boxes]

# ------------------------------------------------------------
# SAM-3 INIT
# ------------------------------------------------------------
def create_sam_predictor():
    return SAM3VideoPredictor(
        overrides=dict(
            model=SAM_MODEL,
            task="segment",
            mode="predict",
            verbose=False, 
        )
    )

predictor = create_sam_predictor()

# ------------------------------------------------------------
# OUTPUT VIDEO
# ------------------------------------------------------------
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

out = cv2.VideoWriter(
    config.output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (W, H), 
)

# ------------------------------------------------------------
# TRACKING STATE
# ------------------------------------------------------------
frame_idx = 0
sam_results = None
current_bboxes = init_bboxes

def run_sam(video_source, bboxes):
    """Esegue SAM-3 sul segmento video passando le box pulite"""
    return predictor(
        source=video_source,
        bboxes=bboxes,
        stream=True,
    )

# ------------------------------------------------------------
# INIZIALIZZAZIONE FINESTRA PRE-LOOP (800x450)
# ------------------------------------------------------------
WINDOW_NAME = "Player Tracking SAM-3"
if show_window:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 800, 450)

# ------------------------------------------------------------
# MAIN LOOP WITH TQDM
# ------------------------------------------------------------
sam_results = run_sam(config.video_path, current_bboxes)

pbar = tqdm(total=total_frames, desc="Elaborazione Video", unit="frame")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --------------------------------------------------------
    # REINIT YOLO ogni N frame
    # --------------------------------------------------------
    if frame_idx > 0 and frame_idx % REINIT_EVERY_N_FRAMES == 0:
        boxes, _ = detector.detect(frame, roi_mask=roi_mask)
        if len(boxes) > 0:
            current_bboxes = [[float(coord) for coord in box] for box in boxes]
            predictor = create_sam_predictor()
            sam_results = run_sam(config.video_path, current_bboxes)

    # --------------------------------------------------------
    # READ SAM OUTPUT
    # --------------------------------------------------------
    try:
        r = next(sam_results)
    except StopIteration:
        break

    # --------------------------------------------------------
    # VISUALIZZAZIONE MASCHERE COERENTI
    # --------------------------------------------------------
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy()
        for i, mask in enumerate(masks):
            color = (
                (i * 37) % 255,
                (i * 91) % 255,
                (i * 151) % 255,
            )
            
            # Se la maschera restituita ha dimensioni diverse, la ridimensioniamo al volo
            if mask.shape != (H, W):
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)
                
            mask_bool = mask > 0.5
            frame[mask_bool] = (
                frame[mask_bool] * 0.4
                + np.array(color) * 0.6
            ).astype(np.uint8) # Manteniamo il tipo dati corretto per OpenCV

    cv2.putText(
        frame,
        f"Frame: {frame_idx}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
    )

    # --------------------------------------------------------
    # FINESTRA DI RENDERING (Scaled to 800x450)
    # --------------------------------------------------------
    if show_window:
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nInterruzione richiesta dall'utente.")
            break

    out.write(frame)
    frame_idx += 1
    pbar.update(1) 

# ------------------------------------------------------------
# CLEANUP
# ------------------------------------------------------------
pbar.close() 
cap.release()
out.release()
if show_window:
    cv2.destroyAllWindows() 

print("\nDONE ->", config.output_path)