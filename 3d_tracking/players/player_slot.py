import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from scipy.optimize import linear_sum_assignment

class KalmanFilter3D:
    """Filtro di Kalman 3D a velocità costante per lo stato [x, y, z, vx, vy, vz] con vincolo sul pavimento (Z >= 0)."""
    def __init__(self, initial_xyz: np.ndarray):
        self.state = np.zeros((6, 1), dtype=np.float32)
        safe_init = initial_xyz.copy()
        safe_init[2] = max(safe_init[2], 0.0)
        self.state[0:3, 0] = safe_init
        
        # Matrice di transizione dello stato (A) - Modello a velocità costante
        self.F = np.eye(6, dtype=np.float32)
        for i in range(3):
            self.F[i, i + 3] = 1.0  # x = x + vx * dt

        # Matrice di misura (H) - osserviamo x, y, z
        self.H = np.zeros((3, 6), dtype=np.float32)
        for i in range(3):
            self.H[i, i] = 1.0

        self.P = np.eye(6, dtype=np.float32) * 10.0
        self.Q = np.eye(6, dtype=np.float32) * 0.1
        self.Q[3:, 3:] *= 0.5
        self.R = np.eye(3, dtype=np.float32) * 1.0

    def _apply_floor_constraint(self):
        """Impedisce alla coordinata Z di andare sotto il pavimento (Z >= 0.0)."""
        if self.state[2, 0] < 0.0:
            self.state[2, 0] = 0.0
            if self.state[5, 0] < 0.0:
                self.state[5, 0] = 0.0

    def predict(self) -> np.ndarray:
        self.state = np.dot(self.F, self.state)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        self._apply_floor_constraint()
        return self.state[0:3, 0].copy()

    def correct(self, measurement: np.ndarray):
        z = np.asarray(measurement, dtype=np.float32).reshape(3, 1)
        z[2, 0] = max(z[2, 0], 0.0)
        
        y = z - np.dot(self.H, self.state)
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        try:
            K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        except np.linalg.LinAlgError:
            K = np.zeros((6, 3), dtype=np.float32)

        self.state = self.state + np.dot(K, y)
        I = np.eye(6, dtype=np.float32)
        self.P = np.dot(np.dot(I - np.dot(K, self.H), self.P), (I - np.dot(K, self.H)).T) + np.dot(np.dot(K, self.R), K.T)
        self._apply_floor_constraint()

    def get_position(self) -> np.ndarray:
        pos = self.state[0:3, 0].copy()
        pos[2] = max(pos[2], 0.0)
        return pos


@dataclass
class PlayerSlot:
    slot_id: int
    current_ref_id: Optional[int] = None
    current_camera: Optional[str] = None
    current_other_id: Optional[int] = None
    xyz: Optional[np.ndarray] = None
    last_distance: Optional[float] = None
    stale_frames: int = 0
    assigned_this_frame: bool = False
    
    kalman: Optional[Any] = None  # Filtro di Kalman 3D (sostituisce l'EMA)

    def update_position(self, new_xyz: np.ndarray, new_ref_id: Optional[int]):
        self.xyz = new_xyz
        if self.current_ref_id != new_ref_id or self.kalman is None or self.stale_frames >= 12:
            self.kalman = KalmanFilter3D(new_xyz)
        else:
            self.kalman.correct(new_xyz)

    def predict_position(self) -> Optional[np.ndarray]:
        if self.kalman is not None:
            return self.kalman.predict()
        return self.xyz

    def get_current_xyz(self) -> Optional[np.ndarray]:
        if self.kalman is not None:
            return self.kalman.get_position()
        return self.xyz

    def reset(self):
        self.current_ref_id = None
        self.current_camera = None
        self.current_other_id = None
        self.xyz = None
        self.kalman = None
        self.last_distance = None
        self.stale_frames = 12
        self.assigned_this_frame = False


class MultiViewHomographyFusion:
    def __init__(self, match_distance: float = 1.5): # Soglia metrica sul campo (es. 1.5 - 2 metri)
        self.match_distance = match_distance

    def fuse_views(self, frame_players: dict, geometry_processor: Any) -> List[Dict[str, Any]]:
        all_detections = []
        
        for cam_name, cam_data in frame_players.items():
            if not cam_data:
                continue
            for tid, info in cam_data.items():
                pos = info.get("court_pos")
                if pos is not None:
                    court_pos = np.asarray(pos, dtype=np.float32)
                    if np.isfinite(court_pos).all():
                        all_detections.append({
                            "camera": cam_name,
                            "track_id": tid,
                            "court_pos": court_pos,
                            "feet_px": info.get("feet_px")
                        })

        if not all_detections:
            return []

        # TRCCO STRATEGICO: Ordiniamo le detection dando priorità alle telecamere più affidabili.
        # Mettiamo prima 'out13' (se esiste) e poi le altre. In questo modo i cluster
        # principali vengono aperti dalla vista di riferimento principale.
        def camera_priority(det):
            cam = det["camera"]
            if cam == "out13":
                return 0
            elif cam == "out2":
                return 1
            elif cam == "out4":
                return 2
            return 3  

        all_detections.sort(key=camera_priority)

        clusters = []
        for det in all_detections:
            merged = False
            for cluster in clusters:
                # Controllo di esclusione: una telecamera non può avere due ID nello stesso cluster
                if any(s["camera"] == det["camera"] for s in cluster["sources"]):
                    continue
                
                rep_pos = cluster["court_pos"]
                dist = float(np.linalg.norm(rep_pos - det["court_pos"]))
                
                if dist <= self.match_distance:
                    cluster["sources"].append({
                        "camera": det["camera"],
                        "track_id": det["track_id"],
                        "feet_px": det["feet_px"],
                        "court_pos": det["court_pos"]
                    })
                    # Ricalcola la posizione centrale del cluster mediando le fonti
                    cluster["court_pos"] = np.mean([s["court_pos"] for s in cluster["sources"]], axis=0)
                    merged = True
                    break
            
            if not merged:
                clusters.append({
                    "court_pos": det["court_pos"],
                    "sources": [{
                        "camera": det["camera"],
                        "track_id": det["track_id"],
                        "feet_px": det["feet_px"],
                        "court_pos": det["court_pos"]
                    }]
                })

        # Secondo livello di ordinamento: a parità di logica, premiamo i cluster 
        # che hanno più viste (multivista confermata) prima di tagliare a 12.
        clusters.sort(key=lambda c: len(c["sources"]), reverse=True)

        fused_entities = []
        for cluster in clusters[:12]:
            sources_map = {s["camera"]: s["track_id"] for s in cluster["sources"]}
            
            xyz = None
            # Triangolazione multi-vista basata sui piedi se ci sono almeno 2 telecamere
            if geometry_processor and hasattr(geometry_processor, "triangulate_direct"):
                cam_list = list(sources_map.keys())
                if len(cam_list) >= 2:
                    cam_a = "out13" if "out13" in cam_list else cam_list[0]
                    cam_b = [c for c in cam_list if c != cam_a][0]
                    
                    p_a = next(s["feet_px"] for s in cluster["sources"] if s["camera"] == cam_a)
                    p_b = next(s["feet_px"] for s in cluster["sources"] if s["camera"] == cam_b)
                    
                    xyz = geometry_processor.triangulate_direct(cam_a, cam_b, p_a, p_b)

            # Fallback su omografia se c'è 1 sola vista o fallisce la triangolazione
            if xyz is None:
                xyz = pixel_homography_to_meters(cluster["court_pos"])
                # print(f"⚠️ Fallback attivato per cluster con {len(cam_list)} viste!")
            else:
                pass
                # print(f"✅ Triangolazione 3D riuscita!")

            primary_ref_id = sources_map.get("out13", list(sources_map.values())[0])

            fused_entities.append({
                "ref_id": primary_ref_id,
                "sources": sources_map,
                "court_pos": cluster["court_pos"],
                "xyz": xyz,
                "view_count": len(cluster["sources"])
            })

        return fused_entities


class PlayerSlotManager:
    def __init__(self, num_slots=12, max_stale_frames=12, match_distance=30.0, max_jump_distance_m=1.5, debug_frame_limit=300):
        self.num_slots = num_slots
        self.max_stale_frames = max_stale_frames
        self.match_distance = match_distance
        self.max_jump_distance_m = max_jump_distance_m  
        self.debug_frame_limit = debug_frame_limit
        self.slots = [PlayerSlot(slot_id=i) for i in range(num_slots)]
        self.fusion_engine = MultiViewHomographyFusion(match_distance=match_distance)

    def assign_frame(self, frame_players, frame_idx=None, geometry_processor=None):
        is_debug = frame_idx is not None and frame_idx <= self.debug_frame_limit
        if is_debug:
            print(f"\n================ [DEBUG FRAME {frame_idx}] ================")

        matches = self.fusion_engine.fuse_views(frame_players, geometry_processor)

        for slot in self.slots:
            slot.assigned_this_frame = False

        if matches:
            slot_list = self.slots
            num_slots = len(slot_list)
            num_matches = len(matches)
            
            slot_cost_matrix = np.full((num_slots, num_matches), fill_value=1e6, dtype=np.float32)

            for i, slot in enumerate(slot_list):
                pred_xyz = slot.predict_position() if slot.kalman is not None else None

                for j, match in enumerate(matches):
                    det_xyz = match["xyz"]

                    if pred_xyz is not None and slot.stale_frames < self.max_stale_frames:
                        # Calcolo della distanza euclidea pura sul piano X-Y
                        dist = float(np.linalg.norm(pred_xyz[:2] - det_xyz[:2]))
                        
                        # Se la distanza supera il limite fisico di movimento tra un frame e l'altro, blocco l'associazione
                        if dist > self.max_jump_distance_m:
                            slot_cost_matrix[i, j] = 1e6
                            continue

                        # Il costo è unicamente la distanza geometrica dallo spazio predetto
                        slot_cost_matrix[i, j] = dist
                    else:
                        # Slot non inizializzati o in stallo profondo hanno un costo di fallback alto
                        slot_cost_matrix[i, j] = 100.0

            slot_indices, match_indices = linear_sum_assignment(slot_cost_matrix)
            assigned_match_indices = set()

            for s_idx, m_idx in zip(slot_indices, match_indices):
                slot = slot_list[s_idx]
                match = matches[m_idx]
                
                cost = slot_cost_matrix[s_idx, m_idx]
                if cost >= 1e5:
                    continue

                slot.update_position(match["xyz"], new_ref_id=match["ref_id"])
                slot.current_ref_id = match["ref_id"]
                slot.current_camera = "multi_view" if match["view_count"] > 1 else list(match["sources"].keys())[0]
                slot.current_other_id = match["sources"]
                slot.last_distance = 0.0
                slot.stale_frames = 0
                slot.assigned_this_frame = True
                assigned_match_indices.add(m_idx)

            unassigned_matches = [m for j, m in enumerate(matches) if j not in assigned_match_indices]
            for match in unassigned_matches:
                det_xyz = match["xyz"]
                
                available_slot = next((s for s in slot_list if s.stale_frames >= self.max_stale_frames and not s.assigned_this_frame), None)
                if available_slot is None:
                    available_slot = next((s for s in slot_list if not s.assigned_this_frame), None)

                if available_slot is not None:
                    pred_xyz = available_slot.predict_position() if available_slot.kalman is not None else None
                    if pred_xyz is not None:
                        jump_dist = float(np.linalg.norm(pred_xyz[:2] - det_xyz[:2]))
                        if jump_dist > self.max_jump_distance_m:
                            continue

                    available_slot.update_position(match["xyz"], new_ref_id=match["ref_id"])
                    available_slot.current_ref_id = match["ref_id"]
                    available_slot.current_camera = "multi_view" if match["view_count"] > 1 else list(match["sources"].keys())[0]
                    available_slot.current_other_id = match["sources"]
                    available_slot.last_distance = 0.0
                    available_slot.stale_frames = 0
                    available_slot.assigned_this_frame = True

        current_boxes = []
        for slot in self.slots:
            if not slot.assigned_this_frame:
                slot.stale_frames += 1
                if slot.stale_frames < self.max_stale_frames and slot.kalman is not None:
                    slot.kalman.predict()  # Avanza l'inerzia del Kalman in background per l'Hungarian
                elif slot.stale_frames >= self.max_stale_frames:
                    slot.reset()
            
            current_xyz = slot.get_current_xyz()
            
            # Mostriamo il box a schermo SOLO se lo slot è stato effettivamente assegnato in questo frame
            if slot.assigned_this_frame and current_xyz is not None:
                cam_details = slot.current_other_id if isinstance(slot.current_other_id, dict) else {"source": slot.current_ref_id}
                xyz_list = [float(val) for val in current_xyz]

                current_boxes.append({
                    "id": f"slot_{slot.slot_id}",
                    "slot_id": slot.slot_id,
                    "cam_details": cam_details,
                    "xyz": xyz_list
                })

        return current_boxes
    
def pixel_homography_to_meters(court_pos: np.ndarray) -> np.ndarray:
    scale = 28.0 / 735.0
    top_left_x, top_left_y = 80.0, 43.0
    court_width_px, court_height_px = 735.0, 15.0 * (735.0 / 28.0)
    center_px_x = top_left_x + (court_width_px / 2.0)
    center_px_y = top_left_y + (court_height_px / 2.0)
    mx = (center_px_x - court_pos[0]) * scale
    my = -(center_px_y - court_pos[1]) * scale
    return np.array([np.clip(mx, -18.0, 18.0), np.clip(my, -12.0, 12.0), 0.00], dtype=np.float32)
