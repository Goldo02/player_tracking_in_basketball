from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from team_detection_yolo import ViewConfig, draw_overlay as base_draw_overlay
from tracking_engine import (
    SlotState,
    TrackerConfig,
    get_fixed_slot_manager,
    build_cut_silhouette_mask,
)


def _draw_text_block(
    output: np.ndarray,
    origin_x: int,
    origin_y: int,
    lines: List[str],
    line_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.6,
    thickness: int = 2,
) -> None:
    if not lines:
        return

    padding_x = 4
    padding_y = 4
    line_gap = 3
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_width = max(size[0] for size in sizes)
    total_height = sum(size[1] for size in sizes) + line_gap * (len(lines) - 1)

    x = max(0, origin_x)
    baseline_y = max(padding_y + total_height, origin_y)
    bg_top = max(0, baseline_y - total_height - padding_y)
    bg_left = max(0, x - padding_x)
    bg_right = min(output.shape[1] - 1, x + max_width + padding_x)
    bg_bottom = min(output.shape[0] - 1, baseline_y + padding_y)

    cv2.rectangle(output, (bg_left, bg_top), (bg_right, bg_bottom), (0, 0, 0), -1)

    cursor_y = baseline_y - total_height + sizes[0][1]
    for line, size in zip(lines, sizes):
        cv2.putText(
            output,
            line,
            (x, cursor_y),
            font,
            font_scale,
            line_color,
            thickness,
            lineType=cv2.LINE_AA,
        )
        cursor_y += size[1] + line_gap


def _build_cut_silhouette_overlay(
    frame_shape: Tuple[int, int, int],
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
) -> Optional[np.ndarray]:
    if not boxes or not masks:
        return None

    overlay_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    for box, mask in zip(boxes, masks):
        cut_mask = build_cut_silhouette_mask(frame_shape[:2], box, mask)
        if cut_mask is not None:
            overlay_mask = cv2.bitwise_or(overlay_mask, cut_mask)

    if cv2.countNonZero(overlay_mask) == 0:
        return None
    return overlay_mask


def _save_similarity_matrix_plot(matrix: np.ndarray, filename: Path) -> None:
    # Creiamo una copia per evitare di modificare la matrice originale
    working_matrix = matrix.copy()
    masked_matrix = np.ma.masked_invalid(working_matrix)
    
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    
    # Range da -1.0 a 1.0 centrato su 0.0
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    
    cax = ax.imshow(
        masked_matrix,
        cmap="RdYlBu_r",
        norm=norm,
        interpolation="nearest",
        aspect="equal",
    )
    cax.cmap.set_bad("dimgray")
    
    # --- NUOVA LOGICA: Disegna il simbolo sul massimo di ogni riga ---
    num_rows, num_cols = working_matrix.shape
    for row_idx in range(num_rows):
        row_data = working_matrix[row_idx, :]
        
        # Sostituiamo temporaneamente i NaN con -inf per non farli risultare come "massimo"
        valid_row_data = np.where(np.isnan(row_data), -np.inf, row_data)
        
        # Trova l'indice del valore massimo nella riga corrente
        max_col_idx = np.argmax(valid_row_data)
        max_value = valid_row_data[max_col_idx]
        
        # Disegnamo il simbolo solo se la riga non è interamente composta da NaN
        if max_value != -np.inf:
            # NOTA: Matplotlib nei grafici 2D vuole (X, Y) -> quindi (colonna, riga)
            # Usiamo una stella ('*') con bordo nero per farla risaltare su qualsiasi colore (rosso o blu)
            ax.plot(
                max_col_idx, 
                row_idx, 
                marker='*', 
                markersize=10, 
                markerfacecolor='yellow', 
                markeredgecolor='black', 
                markeredgewidth=1.0
            )
    # -----------------------------------------------------------------
    
    ax.set_title("Similarity Matrix (Stars on Row Maxima)")
    ax.set_xlabel("Current slot")
    ax.set_ylabel("Baseline slot")
    
    ax.set_xticks(np.arange(num_cols))
    ax.set_yticks(np.arange(num_rows))
    ax.set_xticklabels([str(i) for i in range(1, num_cols + 1)])
    ax.set_yticklabels([str(i) for i in range(1, num_rows + 1)])
    
    ax.set_xticks(np.arange(-0.5, num_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(axis="x", rotation=45)
    
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(str(filename), dpi=150)
    plt.close(fig)



# Team → (BGR bbox color, BGR text color)
_TEAM_COLORS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "RED":     ((50,  50,  220), (255, 255, 255)),   # rosso scuro, testo bianco
    "WHITE":   ((200, 200, 200), (0,   0,   0  )),   # grigio chiaro, testo nero
    "REFEREE": ((50,  50,  50 ), (255, 255, 255)),   # grigio scuro, testo bianco
}

# Team → BGR fill color for translucent bbox background
_TEAM_FILL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "RED":     (0,   0,   180),   # rosso trasparente
    "WHITE":   (255, 255, 255),   # bianco trasparente
    "REFEREE": (50,  50,  50 ),   # grigio scuro trasparente
}
_DEFAULT_TEAM_COLOR = ((0, 255, 0), (255, 255, 255))


def draw_overlay(
    frame: np.ndarray,
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
    track_ids: List[int],
    track_history: Dict[int, deque],
    roi_points: np.ndarray,
    view_config: ViewConfig,
    tracker_config: TrackerConfig = TrackerConfig(),
    slot_summary: Optional[Dict[int, SlotState]] = None,
    mask_color: Tuple[int, int, int] = (255, 200, 0),   # BGR azzurro trasparente
    mask_alpha: float = 0.45,
    bbox_color: Tuple[int, int, int] = (0, 255, 0),
    bbox_thickness: int = 2,
) -> np.ndarray:
    """Disegna bounding box colorati per team, maschere azzurre, ROI e traiettorie (gialle)."""
    if slot_summary is None:
        slot_summary = get_fixed_slot_manager().get_slot_summary()

    # 1. Riuso del disegno overlay base (maschere, ROI, conteggio), senza ridisegnare i bbox
    output = base_draw_overlay(
        frame,
        boxes,
        masks,
        roi_points,
        mask_color=mask_color,
        mask_alpha=mask_alpha,
        bbox_color=bbox_color,        # sarà ridisegnato sotto per team
        bbox_thickness=bbox_thickness
    )

    if view_config.show_cut_silhouette_debug:
        cut_mask = _build_cut_silhouette_overlay(frame.shape, boxes, masks)
        if cut_mask is not None:
            dark_blue_layer = np.zeros_like(output)
            dark_blue_layer[:] = (110, 55, 0)
            blended = cv2.addWeighted(output, 0.65, dark_blue_layer, 0.35, 0)
            output[cut_mask > 0] = blended[cut_mask > 0]

    # 2. Disegna bbox e label per ciascun giocatore (colore per team)
    for box, track_id in zip(boxes, track_ids):
        if track_id < 0:
            continue
        x1, y1, x2, y2 = box
        slot = slot_summary.get(int(track_id))

        # Determina team label e colori associati
        team_label = slot.team_label if slot is not None else ""
        team_name = slot.team_name if slot is not None and slot.team_name else team_label
        bbox_col, text_col = _TEAM_COLORS.get(team_label, _DEFAULT_TEAM_COLOR)
        fill_col = _TEAM_FILL_COLORS.get(team_label)

        if fill_col is not None:
            box_mask = np.zeros(output.shape[:2], dtype=np.uint8)
            cv2.rectangle(box_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)
            color_layer = np.zeros_like(output)
            color_layer[:] = fill_col
            blended = cv2.addWeighted(output, 0.75, color_layer, 0.25, 0)
            output[box_mask == 255] = blended[box_mask == 255]

        # Ridisegna il bbox con il colore del team (sovrascrive quello base)
        cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)), bbox_col, bbox_thickness + 1)

        debug_lines: List[str] = []

        # Team badge (sempre in cima)
        if team_name:
            debug_lines.append(team_name)

        if view_config.show_color_name_debug:
            color_name = tracker_config.default_color_name
            if slot is not None and slot.last_color_name:
                color_name = slot.last_color_name
            if color_name not in ("", team_label, team_name):
                debug_lines.append(color_name)

        if view_config.show_assignment_cost_debug:
            if slot is not None and slot.last_assignment_cost is not None:
                debug_lines.append(f"Cost: {slot.last_assignment_cost:.3f}")
            else:
                debug_lines.append("Cost: N/D")

        if view_config.show_botsort_id_debug and slot is not None and slot.native_track_id is not None:
            debug_lines.append(f"BOT-SORT: {slot.native_track_id}")

        # Slot ID (es. "ID: 7")
        debug_lines.append(f"ID: {track_id}")

        _draw_text_block(
            output,
            origin_x=int(x1),
            origin_y=max(int(y1) - 10, 24),
            lines=debug_lines,
            line_color=text_col,
        )

    # 3. Disegna trajectories (linee gialle)
    for track_id, points in track_history.items():
        if len(points) < 2:
            continue
        # Colore traiettoria per team
        slot = slot_summary.get(int(track_id))
        team_label = slot.team_label if slot is not None else ""
        if team_label == "RED":
            traj_col = (50, 50, 230)
        elif team_label == "REFEREE":
            traj_col = (0, 210, 210)
        else:
            traj_col = (0, 255, 255)  # giallo default / WHITE

        for i in range(1, len(points)):
            pt1 = tuple(int(round(coord)) for coord in points[i - 1])
            pt2 = tuple(int(round(coord)) for coord in points[i])
            cv2.line(output, pt1, pt2, traj_col, thickness=3, lineType=cv2.LINE_AA)
            cv2.circle(output, pt2, 4, (0, 165, 255), -1)

    return output
