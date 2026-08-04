import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from scipy.optimize import linear_sum_assignment

@dataclass
class PlayerSlot:
    slot_id: int
    current_ref_id: Optional[int] = None
    current_camera: Optional[str] = None
    current_other_id: Optional[int] = None
    xyz: Optional[np.ndarray] = None
    ema_xyz: Optional[np.ndarray] = None  # Posizione filtrata con EMA
    last_distance: Optional[float] = None
    stale_frames: int = 0
    assigned_this_frame: bool = False
    
    # Parametro alfa per il filtro EMA (0.3 = reattivo e fluido)
    ema_alpha: float = 0.3

    def update_position(self, new_xyz: np.ndarray, new_ref_id: Optional[int]):
        """Aggiorna la posizione applicando l'EMA o resettandola se il ref_id cambia."""
        self.xyz = new_xyz
        
        # Se lo slot cambia giocatore (ref_id) o era inattivo, resetta l'EMA immediatamente
        if self.current_ref_id != new_ref_id or self.ema_xyz is None or self.stale_frames >= 5:
            self.ema_xyz = np.asarray(new_xyz, dtype=np.float32).copy()
        else:
            self.ema_xyz = (self.ema_alpha * new_xyz) + ((1.0 - self.ema_alpha) * self.ema_xyz)

    def reset(self):
        self.current_ref_id = None
        self.current_camera = None
        self.current_other_id = None
        self.xyz = None
        self.ema_xyz = None
        self.last_distance = None
        self.stale_frames = 5
        self.assigned_this_frame = False


class MultiViewHomographyFusion:
    def __init__(self, match_distance: float = 30.0): 
        self.match_distance = match_distance

    def fuse_views(self, frame_players: dict, calib_cache: Any, geometry_transform: Any) -> List[Dict[str, Any]]:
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
                            "center_px": info.get("center_px")
                        })

        if not all_detections:
            return []

        clusters = []
        for det in all_detections:
            merged = False
            for cluster in clusters:
                if any(s["camera"] == det["camera"] for s in cluster["sources"]):
                    continue
                
                rep_pos = cluster["court_pos"]
                dist = float(np.linalg.norm(rep_pos - det["court_pos"]))
                
                if dist <= self.match_distance:
                    cluster["sources"].append({
                        "camera": det["camera"],
                        "track_id": det["track_id"],
                        "center_px": det["center_px"],
                        "court_pos": det["court_pos"]
                    })
                    cluster["court_pos"] = np.mean([s["court_pos"] for s in cluster["sources"]], axis=0)
                    merged = True
                    break
            
            if not merged:
                clusters.append({
                    "court_pos": det["court_pos"],
                    "sources": [{
                        "camera": det["camera"],
                        "track_id": det["track_id"],
                        "center_px": det["center_px"],
                        "court_pos": det["court_pos"]
                    }]
                })

        fused_entities = []
        for cluster in clusters[:12]:
            sources_map = {s["camera"]: s["track_id"] for s in cluster["sources"]}
            
            xyz = None
            if geometry_transform and hasattr(geometry_transform, "triangulate_direct"):
                cam_list = list(sources_map.keys())
                if len(cam_list) >= 2:
                    cam_a = "out13" if "out13" in cam_list else cam_list[0]
                    cam_b = [c for c in cam_list if c != cam_a][0]
                    
                    p_a = next(s["center_px"] for s in cluster["sources"] if s["camera"] == cam_a)
                    p_b = next(s["center_px"] for s in cluster["sources"] if s["camera"] == cam_b)
                    
                    xyz = geometry_transform.triangulate_direct(cam_a, cam_b, p_a, p_b, calib_cache)

            if xyz is None:
                xyz = pixel_homography_to_meters(cluster["court_pos"])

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
    def __init__(self, num_slots=12, max_stale_frames=5, match_distance=30.0, max_jump_distance_m=1.0, debug_frame_limit=300):
        self.num_slots = num_slots
        self.max_stale_frames = max_stale_frames
        self.match_distance = match_distance
        self.max_jump_distance_m = max_jump_distance_m  
        self.debug_frame_limit = debug_frame_limit
        self.slots = [PlayerSlot(slot_id=i) for i in range(num_slots)]
        self.fusion_engine = MultiViewHomographyFusion(match_distance=match_distance)

    def assign_frame(self, frame_players, calib_cache, frame_idx=None, geometry_transform=None):
        is_debug = frame_idx is not None and frame_idx <= self.debug_frame_limit
        if is_debug:
            print(f"\n================ [DEBUG FRAME {frame_idx}] ================")

        matches = self.fusion_engine.fuse_views(frame_players, calib_cache, geometry_transform)

        if is_debug:
            print(f"-> Totale entità fuse multi-vista generate da assegnare ai 12 slot: {len(matches)}")

        for slot in self.slots:
            slot.assigned_this_frame = False

        if matches:
            slot_list = self.slots
            num_slots = len(slot_list)
            num_matches = len(matches)
            
            slot_cost_matrix = np.full((num_slots, num_matches), fill_value=1e6, dtype=np.float32)

            for i, slot in enumerate(slot_list):
                for j, match in enumerate(matches):
                    det_xyz = match["xyz"]
                    det_ref_id = match["ref_id"]

                    # Calcoliamo la distanza effettiva se lo slot ha già una posizione valida
                    if slot.ema_xyz is not None and slot.stale_frames < self.max_stale_frames:
                        dist = float(np.linalg.norm(slot.ema_xyz[:2] - det_xyz[:2]))
                        
                        # CONTROLLO ANTISALTO: se il movimento supera la soglia fisica massima, blocchiamo l'associazione
                        if dist > self.max_jump_distance_m:
                            slot_cost_matrix[i, j] = 1e6  # Scartato (troppo lontano)
                            continue

                        # Se lo slot conteneva già lo stesso ID ed è vicino, costo azzerato o fortemente premiato
                        if slot.current_ref_id == det_ref_id:
                            slot_cost_matrix[i, j] = dist * 0.1
                        else:
                            slot_cost_matrix[i, j] = dist + 5.0
                    else:
                        # Slot libero o scaduto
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

            # Match non assegnati per via del controllo anti-salto o carenza slot
            unassigned_matches = [m for j, m in enumerate(matches) if j not in assigned_match_indices]
            for match in unassigned_matches:
                det_xyz = match["xyz"]
                
                # Cerca uno slot libero o scaduto
                available_slot = next((s for s in slot_list if s.stale_frames >= self.max_stale_frames and not s.assigned_this_frame), None)
                if available_slot is None:
                    available_slot = next((s for s in slot_list if not s.assigned_this_frame), None)

                if available_slot is not None:
                    # Se lo slot aveva una storia recente, controlliamo che il salto non superi la soglia
                    if available_slot.ema_xyz is not None:
                        jump_dist = float(np.linalg.norm(available_slot.ema_xyz[:2] - det_xyz[:2]))
                        if jump_dist > self.max_jump_distance_m:
                            # Salto troppo elevato: rifiutiamo l'assegnazione forzata per questo slot!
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
                if slot.stale_frames >= self.max_stale_frames:
                    slot.reset()
            
            if is_debug:
                print(f"   [Slot {slot.slot_id}] ref_id={slot.current_ref_id}, stale={slot.stale_frames}, assigned={slot.assigned_this_frame}, xyz={slot.ema_xyz}")

            if slot.stale_frames < self.max_stale_frames and slot.ema_xyz is not None:
                cam_details = slot.current_other_id if isinstance(slot.current_other_id, dict) else {"source": slot.current_ref_id}
                xyz_list = [float(val) for val in slot.ema_xyz]

                current_boxes.append({
                    "id": f"slot_{slot.slot_id}",
                    "slot_id": slot.slot_id,
                    "cam_details": cam_details,
                    "xyz": xyz_list
                })

        if is_debug:
            print(f"-> Box 3D finali restituiti al renderer per il frame {frame_idx}: {len(current_boxes)}\n")

        return current_boxes
    
def pixel_homography_to_meters(court_pos: np.ndarray) -> np.ndarray:
    scale = 28.0 / 735.0
    top_left_x, top_left_y = 80.0, 43.0
    court_width_px, court_height_px = 735.0, 15.0 * (735.0 / 28.0)
    center_px_x = top_left_x + (court_width_px / 2.0)
    center_px_y = top_left_y + (court_height_px / 2.0)
    mx = (center_px_x - court_pos[0]) * scale
    my = -(center_px_y - court_pos[1]) * scale
    # Posizione Z impostata di default a 0.90 m per evitare il clipping col pavimento
    return np.array([np.clip(mx, -18.0, 18.0), np.clip(my, -12.0, 12.0), 0.00], dtype=np.float32)
