import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple


@dataclass
class BoundingBoxDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 1

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def feet(self) -> Tuple[int, int]:
        """Restituisce il punto centrale inferiore della bounding box (i piedi)."""
        return (int((self.x1 + self.x2) / 2), int(self.y2))


# Estensione richiesta per il tracking
@dataclass
class BoundingBoxTracking(BoundingBoxDetection):
    track_id: int = -1

    @classmethod
    def from_tracker(cls, t, frame_width, frame_height):
        """Crea l'oggetto dagli array grezzi del tracker."""
        return cls(
            x1=float(np.clip(t[0], 0, frame_width)),
            y1=float(np.clip(t[1], 0, frame_height)),
            x2=float(np.clip(t[2], 0, frame_width)),
            y2=float(np.clip(t[3], 0, frame_height)),
            confidence=float(t[5]),
            class_id=int(t[6]),
            track_id=int(t[4])
        )


class FrameDrawer:
    def __init__(self, frame: np.ndarray):
        self.frame = frame

    def draw_boxes(self, boxes: List[BoundingBoxDetection], color=(0, 255, 0), thickness=2,
                   slot_mapping: Optional[Dict[int, int]] = None, show_slot_raw: bool = False,
                   show_reassoc: bool = False, show_confidence: bool = True):
        """Disegna le box e opzionalmente mostra l'ID dello slot, l'ID raw precedente e la confidence."""
        for box in boxes:
            cv2.rectangle(
                self.frame,
                (int(box.x1), int(box.y1)),
                (int(box.x2), int(box.y2)),
                color,
                thickness,
            )

            label_parts = []
            if isinstance(box, BoundingBoxTracking):
                if show_slot_raw and slot_mapping and box.track_id in slot_mapping:
                    raw = slot_mapping[box.track_id]
                    label_parts.append(f"ID: {box.track_id} (raw {raw})")
                else:
                    label_parts.append(f"ID: {box.track_id}")

            if show_confidence:
                label_parts.append(f"conf: {box.confidence:.2f}")

            if label_parts:
                cv2.putText(
                    self.frame, " | ".join(label_parts), (int(box.x1), int(box.y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness
                )

        if show_reassoc:
            h, w = self.frame.shape[:2]
            text = "reassociation by slot manager"
            font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            margin = 10
            overlay = self.frame.copy()
            x1, y1 = w - tw - margin * 2, margin
            cv2.rectangle(overlay, (x1, y1), (w - margin, y1 + th + 8), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, self.frame, 0.4, 0, self.frame)
            cv2.putText(self.frame, text, (x1 + margin, y1 + th), font, scale, (0, 255, 255), thick)

    def draw_clusters(self, boxes: List[np.ndarray], cluster_ids: List[int], cluster_colors: dict, alpha=0.4):
        """Disegna le bounding box con un colore di riempimento trasparente basato sul cluster."""
        overlay = self.frame.copy()
        for box, cluster_id in zip(boxes, cluster_ids):
            x1, y1, x2, y2 = map(int, [box.x1, box.y1, box.x2, box.y2] if hasattr(box, 'x1') else box)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), cluster_colors.get(cluster_id, (0, 255, 0)), -1)
        cv2.addWeighted(overlay, alpha, self.frame, 1 - alpha, 0, self.frame)

    def draw_roi(self, roi_polygon: np.ndarray, color=(255, 0, 0), thickness=2):
        if roi_polygon is None or roi_polygon.size == 0:
            return
        pts = roi_polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(self.frame, [pts], isClosed=True, color=color, thickness=thickness)

    def draw_tracking_trail(self, trails: dict, color=(0, 255, 255), thickness=2, max_points=20):
        for points in trails.values():
            if len(points) < 2:
                continue
            pts = np.array(points[-max_points:], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.frame, [pts], isClosed=False, color=color, thickness=thickness)

    def draw_semantic_filtered_detections(
        self,
        detections: List[BoundingBoxDetection],
        ball_tracking=None,
        min_detection_score: float = 0.25,
        reverify_radius_threshold: float = 150.0,
        frame=None,
    ) -> None:
        """Disegna in modo minimale i detections che superano la soglia minima."""
        if not detections:
            return
        filtered = [d for d in detections if d.confidence >= min_detection_score]
        if not filtered:
            return
        self.draw_boxes(filtered, color=(255, 165, 0), thickness=1, show_confidence=False)

    def draw_static_detections(self, detections: List[BoundingBoxDetection], ball_tracking=None, min_detection_score: float = 0.25) -> None:
        """Disegna i detections statici/secondari in grigio come overlay di supporto."""
        if not detections:
            return
        filtered = [d for d in detections if d.confidence >= min_detection_score]
        if not filtered:
            return
        self.draw_boxes(filtered, color=(128, 128, 128), thickness=1, show_confidence=False)

    def draw_ball(
        self,
        tracked_ball,
        detections: List[BoundingBoxDetection],
        trajectory_manager=None,
        frame_idx: int = 0,
        min_detection_score: float = 0.25,
        trails=None,
        trail_max_points=None,
    ) -> None:
        """Disegna tutte le annotazioni del ball tracking: detections, trail e stato del tracker."""
        
        # 1. Se viene passato un dizionario o una lista di trails pre-calcolato (es. in post-processing offline), usalo direttamente
        if trails is not None:
            # Se trails è una lista piatta, la incaselliamo temporaneamente in un dizionario per draw_tracking_trail
            trails_to_draw = {0: trails} if isinstance(trails, list) else trails
            
            # Se trail_max_points è specificato lo usiamo, altrimenti usiamo il default a 20
            limit = trail_max_points if trail_max_points is not None else 20
            self.draw_tracking_trail(trails_to_draw, color=(0, 255, 255), thickness=2, max_points=limit)
            
        elif trajectory_manager is not None:
            # 2. Altrimenti, logica standard basata sul trajectory_manager attivo
            filtered = [d for d in detections if d.confidence >= min_detection_score]

            non_tracked = [
                d for d in filtered
                if tracked_ball is None or tracked_ball.detection is None or d is not tracked_ball.detection
            ]
            self.draw_boxes(non_tracked, color=(0, 0, 255), show_confidence=True)

            if tracked_ball is not None and tracked_ball.detection is not None:
                self.draw_boxes([tracked_ball.detection], color=(0, 255, 0), show_confidence=True)
                for detection, distance in tracked_ball.candidate_distances:
                    cv2.putText(
                        self.frame, f"dist {distance:.1f}",
                        (int(detection.x1), int(detection.y1) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
                    )

            _TRAIL_SOURCES = {"yolo_corrected"}
            active_tracks = []
            if tracked_ball is not None and tracked_ball.source in _TRAIL_SOURCES:
                cx, cy = tracked_ball.center
                active_tracks.append(BoundingBoxTracking(
                    x1=cx - 5, y1=cy - 5, x2=cx + 5, y2=cy,
                    confidence=1.0, class_id=0, track_id=0
                ))
            computed_trails = trajectory_manager.update(active_tracks, frame_idx)
            
            limit = trail_max_points if trail_max_points is not None else 20
            self.draw_tracking_trail(computed_trails, color=(0, 255, 255), thickness=2, max_points=limit)

        # Overlay stato tracker (se presente)
        if tracked_ball is None:
            cv2.putText(self.frame, "Tracker inactive", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            return

        cx, cy = tracked_ball.center
        color = (255, 255, 0) if tracked_ball.source == "kalman_only" else (0, 255, 255)

        if tracked_ball.predicted_center is not None and tracked_ball.search_radius > 0.0:
            px, py = tracked_ball.predicted_center
            cv2.circle(self.frame, (int(px), int(py)), int(tracked_ball.search_radius), (0, 255, 255), 1)

        cv2.circle(self.frame, (int(cx), int(cy)), 8, color, -1)
        cv2.putText(self.frame, f"{tracked_ball.source} | missed:{tracked_ball.missed_frames}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(self.frame, f"Search Radius: {tracked_ball.search_radius:.1f}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    def draw_court_map(
        self,
        court_template,
        h_mapper,
        view_type,
        slot_manager,
        native_track_states,
        final_tracks,
        point_smoother,
    ):
        """Disegna la vista del campo dall'alto con i punti proiettati e levigati."""
        if court_template is None or view_type not in h_mapper.homographies:
            return None

        court_view = court_template.copy()

        raw_to_display_id = {}
        if slot_manager is not None:
            raw_to_display_id = {
                s.current_track_id: s.slot_id
                for s in slot_manager.slots
                if s.is_active and s.current_track_id is not None
            }

        map_points_data = []
        active_track_ids_for_smoothing = []

        if native_track_states:
            for raw_track_id, state in native_track_states.items():
                if slot_manager is not None and raw_track_id not in raw_to_display_id:
                    continue
                foot_x, foot_y = state["feet"]
                display_id = raw_to_display_id.get(raw_track_id, raw_track_id)
                active_track_ids_for_smoothing.append(display_id)

                map_points_data.append({
                    "track_id": display_id,
                    "feet": [float(foot_x), float(foot_y)],
                    "is_predicted": state["is_kalman_prediction"],
                })
        else:
            map_points_data = [
                {
                    "track_id": t.track_id,
                    "feet": [float(t.feet[0]), float(t.feet[1])],
                    "is_predicted": False,
                }
                for t in final_tracks
            ]
            active_track_ids_for_smoothing = [t.track_id for t in final_tracks]

        # Pulizia dei track non più attivi nello smoother
        point_smoother.clean_stale_tracks(active_track_ids_for_smoothing)

        if map_points_data:
            coords_list = [p["feet"] for p in map_points_data]
            try:
                projected_coords = h_mapper.map_unrectified_points_into_2d_real_world_plane(view_type, coords_list)

                for point_info, proj_pt in zip(map_points_data, projected_coords):
                    smoothed_pt = point_smoother.update(
                        point_info["track_id"], np.array(proj_pt, dtype=np.float32)
                    )

                    cx, cy = int(smoothed_pt[0]), int(smoothed_pt[1])

                    if point_info["is_predicted"]:
                        cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), 1)
                        cv2.circle(court_view, (cx, cy), 2, (0, 0, 255), -1)
                        cv2.putText(
                            court_view,
                            f"{point_info['track_id']}*",
                            (cx + 8, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (200, 200, 200),
                            1,
                        )
                    else:
                        cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), -1)
                        cv2.putText(
                            court_view,
                            str(point_info["track_id"]),
                            (cx + 8, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            2,
                        )
            except Exception as e:
                print(f"Errore durante la proiezione dei punti sulla mappa: {e}")

        return court_view

    def get_combined_view(
        self,
        court_template,
        h_mapper,
        view_type,
        slot_manager,
        native_track_states,
        final_tracks,
        point_smoother,
    ):
        """Genera la vista della mappa omografica, la ridimensiona e la affianca al frame principale."""
        drawn_frame = self.get_frame()
        
        if court_template is None or view_type not in h_mapper.homographies:
            return drawn_frame

        court_view = court_template.copy()

        raw_to_display_id = {}
        if slot_manager is not None:
            raw_to_display_id = {
                s.current_track_id: s.slot_id
                for s in slot_manager.slots
                if s.is_active and s.current_track_id is not None
            }

        map_points_data = []
        active_track_ids_for_smoothing = []

        if native_track_states:
            for raw_track_id, state in native_track_states.items():
                if slot_manager is not None and raw_track_id not in raw_to_display_id:
                    continue
                foot_x, foot_y = state["feet"]
                display_id = raw_to_display_id.get(raw_track_id, raw_track_id)
                active_track_ids_for_smoothing.append(display_id)

                map_points_data.append({
                    "track_id": display_id,
                    "feet": [float(foot_x), float(foot_y)],
                    "is_predicted": state["is_kalman_prediction"],
                })
        else:
            map_points_data = [
                {
                    "track_id": t.track_id,
                    "feet": [float(t.feet[0]), float(t.feet[1])],
                    "is_predicted": False,
                }
                for t in final_tracks
            ]
            active_track_ids_for_smoothing = [t.track_id for t in final_tracks]

        # Pulizia dei track non più attivi nello smoother
        point_smoother.clean_stale_tracks(active_track_ids_for_smoothing)

        if map_points_data:
            coords_list = [p["feet"] for p in map_points_data]
            try:
                projected_coords = h_mapper.map_unrectified_points_into_2d_real_world_plane(view_type, coords_list)

                for point_info, proj_pt in zip(map_points_data, projected_coords):
                    smoothed_pt = point_smoother.update(
                        point_info["track_id"], np.array(proj_pt, dtype=np.float32)
                    )

                    cx, cy = int(smoothed_pt[0]), int(smoothed_pt[1])

                    if point_info["is_predicted"]:
                        cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), 1)
                        cv2.circle(court_view, (cx, cy), 2, (0, 0, 255), -1)
                        cv2.putText(
                            court_view,
                            f"{point_info['track_id']}*",
                            (cx + 8, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (200, 200, 200),
                            1,
                        )
                    else:
                        cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), -1)
                        cv2.putText(
                            court_view,
                            str(point_info["track_id"]),
                            (cx + 8, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            2,
                        )
            except Exception as e:
                print(f"Errore durante la proiezione dei punti sulla mappa: {e}")

        # Ridimensionamento e padding della mappa del campo
        h_f, w_f = drawn_frame.shape[:2]
        h_c, w_c = court_view.shape[:2]
        
        target_height = int(h_f * 0.55)
        scale_factor = target_height / h_c
        target_width = int(w_c * scale_factor)
        
        court_resized = cv2.resize(court_view, (target_width, target_height), interpolation=cv2.INTER_AREA)
        
        padded_court = np.zeros((h_f, target_width, 3), dtype=np.uint8)
        padded_court[0:target_height, 0:target_width] = court_resized
        
        return np.hstack((drawn_frame, padded_court))

    def get_frame(self) -> np.ndarray:
        return self.frame
