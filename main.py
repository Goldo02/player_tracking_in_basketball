import cv2
import numpy as np

# =========================
# BOUNDING BOX FUNCTION
# =========================

def draw_bounding_boxes(frame, fg_mask, min_area=800):

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)

    output = frame.copy()

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # filtro area minima
        if area < min_area:
            continue

        # filtro aspect ratio umano
        aspect_ratio = h / (w + 1e-5)

        if aspect_ratio < 1.0:
            continue

        # disegna bbox
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # area debug
        cv2.putText(
            output,
            f"A:{area}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return output


# =========================
# CONFIG
# =========================

VIDEO_PATH = "./dataset/videos/frontal_out13.mp4"
OUTPUT_PATH = "./tmp_output/output_mask.mp4"

# =========================
# VIDEO SETUP
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise Exception(f"Errore apertura video: {VIDEO_PATH}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height),
    False
)

# =========================
# BACKGROUND SUBTRACTOR
# =========================

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=400,
    varThreshold=64,
    detectShadows=True
)

# =========================
# MORPHOLOGY KERNELS
# =========================

kernel_open = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (3, 3)
)

kernel_close = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (11, 11)
)

# =========================
# ROI (CAMPO)
# =========================

pts = np.array([
    [0, 1295],
    [0, 1678],
    [3840, 1678],
    [3840, 1415],
    [3115, 1000],
    [600, 960]
], np.int32)

# =========================
# WINDOWS
# =========================

cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
cv2.namedWindow("Bounding Boxes", cv2.WINDOW_NORMAL)
cv2.namedWindow("Foreground RAW", cv2.WINDOW_NORMAL)
cv2.namedWindow("Foreground FINAL", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Original", 800, 450)
cv2.resizeWindow("Bounding Boxes", 800, 450)
cv2.resizeWindow("Foreground RAW", 800, 450)
cv2.resizeWindow("Foreground FINAL", 800, 450)

# =========================
# LOOP
# =========================

frame_id = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # =========================
    # ROI MASK
    # =========================

    roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.fillPoly(
        roi_mask,
        [pts],
        255
    )

    # =========================
    # ROI OVERLAY VISUALIZATION
    # =========================

    overlay = frame.copy()

    cv2.polylines(
        overlay,
        [pts],
        True,
        (0, 255, 0),
        3
    )

    frame_roi_visual = cv2.addWeighted(
        overlay,
        0.6,
        frame,
        0.4,
        0
    )

    # =========================
    # BACKGROUND SUBTRACTION
    # =========================

    if frame_id < 100:
        lr = -1
    else:
        lr = 0.001

    fg_mask = bg_subtractor.apply(
        frame,
        learningRate=lr
    )

    # rimozione ombre
    _, fg_mask = cv2.threshold(
        fg_mask,
        200,
        255,
        cv2.THRESH_BINARY
    )

    # =========================
    # RAW FOREGROUND DEBUG
    # =========================

    fg_mask_raw = fg_mask.copy()

    # =========================
    # MORPHOLOGY
    # =========================

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    fg_mask = cv2.morphologyEx(
        fg_mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    # =========================
    # CONNECTED COMPONENTS
    # =========================

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)

    clean_mask = np.zeros_like(fg_mask)

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # aspect ratio umano
        aspect_ratio = h / (w + 1e-5)

        # filtri geometrici
        if area < 800:
            continue

        if aspect_ratio < 1.0:
            print(f"Scartato componente {i} - Area: {area}, Aspect Ratio: {aspect_ratio:.2f}")
            continue

        component_mask = (labels == i).astype(np.uint8) * 255

        # mantiene solo componenti che intersecano ROI
        overlap = cv2.bitwise_and(component_mask, roi_mask)

        if cv2.countNonZero(overlap) == 0:
            continue

        clean_mask[labels == i] = 255

    # =========================
    # FINAL FOREGROUND MASK
    # =========================

    fg_mask_final = clean_mask

    # =========================
    # BOUNDING BOXES
    # =========================

    bbox_frame = draw_bounding_boxes(
        frame_roi_visual,
        fg_mask_final
    )

    # =========================
    # VISUALIZATION
    # =========================

    cv2.imshow("Original", frame)

    cv2.imshow(
        "Bounding Boxes",
        bbox_frame
    )

    cv2.imshow(
        "Foreground RAW",
        fg_mask_raw
    )

    cv2.imshow(
        "Foreground FINAL",
        fg_mask_final
    )

    # =========================
    # SAVE OUTPUT
    # =========================

    writer.write(fg_mask_final)

    # ESC per uscire
    if cv2.waitKey(30) == 27:
        break

    frame_id += 1

# =========================
# CLEANUP
# =========================

cap.release()
writer.release()

cv2.destroyAllWindows()

print(f"Output salvato in: {OUTPUT_PATH}")