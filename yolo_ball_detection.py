from ultralytics import YOLO
import cv2
import numpy as np

# =========================
# PATHS
# =========================

MODEL_PATH = "./best.pt"
VIDEO_PATH = "./dataset/videos/frontal_out13.mp4"
OUTPUT_PATH = "./tmp_output/output_mask_ball.mp4"

# =========================
# SETTINGS
# =========================

CONF_THRESHOLD = 0.75

# =========================
# RESIZE WINDOW
# =========================

cv2.namedWindow("YOLOv8 Inference", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLOv8 Inference", 800, 450)

# =========================
# LOAD MODEL
# =========================

model = YOLO(MODEL_PATH)

# =========================
# OPEN VIDEO
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# =========================
# VIDEO WRITER
# =========================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

# =========================
# INFERENCE LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # =========================
    # INFERENCE
    # =========================

    results = model(frame)

    result = results[0]

    # Frame copiato per disegnare
    annotated_frame = frame.copy()

    # =========================
    # DETECTION FILTERING
    # =========================

    if len(result.boxes) > 0:

        # Confidence di tutte le detection
        confidences = result.boxes.conf.cpu().numpy()

        # Indice detection migliore
        best_idx = np.argmax(confidences)

        # Migliore confidence
        best_conf = confidences[best_idx]

        # Considera solo detection >= soglia
        if best_conf >= CONF_THRESHOLD:

            # Bounding box
            box = result.boxes.xyxy[best_idx].cpu().numpy().astype(int)

            x1, y1, x2, y2 = box

            # Disegna rettangolo
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Testo confidence
            label = f"Ball {best_conf:.2f}"

            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # =========================
    # WRITE OUTPUT
    # =========================

    out.write(annotated_frame)

    # =========================
    # SHOW FRAME
    # =========================

    cv2.imshow("YOLOv8 Inference", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# RELEASE
# =========================

cap.release()
out.release()

cv2.destroyAllWindows()

print(f"Output salvato in: {OUTPUT_PATH}")