import cv2
import numpy as np
from ultralytics.models.sam import SAM3VideoPredictor

from team_detection_yolo import build_config, YoloPlayerDetector


# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
VIEW = "frontal"
REINIT_EVERY_N_FRAMES = 40   # IMPORTANTISSIMO su CPU

SAM_MODEL = "sam3.1_multiplex.pt"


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
# VIDEO
# ------------------------------------------------------------
cap = cv2.VideoCapture(config.video_path)

ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read video")

H, W = first_frame.shape[:2]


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

init_bboxes = [box.tolist() for box in boxes]


# ------------------------------------------------------------
# SAM-3 INIT
# ------------------------------------------------------------
def create_sam_predictor():
    return SAM3VideoPredictor(
        overrides=dict(
            model=SAM_MODEL,
            task="segment",
            mode="predict",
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
    """Esegue SAM-3 sul segmento video"""
    return predictor(
        source=video_source,
        bboxes=bboxes,
        stream=True,
    )


# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------
sam_results = run_sam(config.video_path, current_bboxes)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --------------------------------------------------------
    # REINIT YOLO ogni N frame (CRUCIALE su CPU)
    # --------------------------------------------------------
    if frame_idx > 0 and frame_idx % REINIT_EVERY_N_FRAMES == 0:

        boxes, _ = detector.detect(frame, roi_mask=roi_mask)

        if len(boxes) > 0:
            current_bboxes = [b.tolist() for b in boxes]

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
    # VISUALIZZAZIONE
    # --------------------------------------------------------
    if r.masks is not None:

        masks = r.masks.data.cpu().numpy()

        for i, mask in enumerate(masks):

            color = (
                (i * 37) % 255,
                (i * 91) % 255,
                (i * 151) % 255,
            )

            mask_bool = mask > 0.5

            frame[mask_bool] = (
                frame[mask_bool] * 0.4
                + np.array(color) * 0.6
            )

    cv2.putText(
        frame,
        f"Frame: {frame_idx}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
    )

    out.write(frame)

    frame_idx += 1


# ------------------------------------------------------------
# CLEANUP
# ------------------------------------------------------------
cap.release()
out.release()

print("DONE ->", config.output_path)