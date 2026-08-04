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


class PlayerSlotManager:
    def __init__(self, num_slots=12, max_stale_frames=5, match_distance=20.0, debug_frame_limit=300):
        self.num_slots = num_slots
        self.max_stale_frames = max_stale_frames
        self.match_distance = match_distance
        self.debug_frame_limit = debug_frame_limit
        self.slots = [PlayerSlot(slot_id=i) for i in range(num_slots)]

    def assign_frame(self, frame_players, calib_cache, frame_idx=None, geometry_transform=None):
        matches = []
        ref_ids = list(frame_players.get("out13", {}).keys())
        
        is_debug = frame_idx is not None and frame_idx <= self.debug_frame_limit
        if is_debug:
            print(f"\n================ [DEBUG FRAME {frame_idx}] ================")
            print(f"-> Giocatori grezzi rilevati in out13 ({len(ref_ids)}): {ref_ids}")

        if ref_ids:
            ref_points = {}
            for tid, info in frame_players["out13"].items():
                pos = info.get("court_pos")
                if pos is not None:
                    ref_points[tid] = np.asarray(pos, dtype=np.float32)

            all_other_candidates = []
            for cam_name in ["out4", "out2"]:
                if cam_name not in frame_players or not frame_players[cam_name]:
                    continue
                for tid, info in frame_players[cam_name].items():
                    pos = info.get("court_pos")
                    if pos is not None:
                        all_other_candidates.append({
                            "camera": cam_name,
                            "track_id": tid,
                            "court_pos": np.asarray(pos, dtype=np.float32),
                            "center_px": info["center_px"],
                        })

            matched_ref_ids = set()
            if all_other_candidates and ref_points:
                num_refs = len(ref_ids)
                num_cands = len(all_other_candidates)
                cost_matrix = np.full((num_refs, num_cands), fill_value=1e6, dtype=np.float32)

                for i, ref_id in enumerate(ref_ids):
                    if ref_id not in ref_points:
                        continue
                    pos_ref = ref_points[ref_id]
                    for j, cand in enumerate(all_other_candidates):
                        pos_cand = cand["court_pos"]
                        if not np.isfinite(pos_ref).all() or not np.isfinite(pos_cand).all():
                            continue
                        d = float(np.linalg.norm(pos_ref - pos_cand))
                        if d <= self.match_distance:
                            cost_matrix[i, j] = d

                row_ind, col_ind = linear_sum_assignment(cost_matrix)

                for i, j in zip(row_ind, col_ind):
                    ref_id = ref_ids[i]
                    cand = all_other_candidates[j]
                    cost = float(cost_matrix[i, j])

                    if cost >= 1e5:
                        continue

                    p_a = frame_players["out13"][ref_id]["center_px"]
                    p_b = cand["center_px"]
                    cam_name = cand["camera"]

                    xyz = None
                    if geometry_transform and hasattr(geometry_transform, "triangulate_direct"):
                        xyz = geometry_transform.triangulate_direct("out13", cam_name, p_a, p_b, calib_cache)

                    if xyz is None:
                        court_pos = ref_points[ref_id]
                        xyz = pixel_homography_to_meters(court_pos)

                    matches.append({
                        "ref_id": ref_id,
                        "other_id": cand["track_id"],
                        "other_camera": cam_name,
                        "distance": cost,
                        "xyz": xyz,
                    })
                    matched_ref_ids.add(ref_id)

            for ref_id in ref_ids:
                if ref_id not in matched_ref_ids:
                    court_pos = ref_points.get(ref_id, None)
                    if court_pos is not None and np.isfinite(court_pos).all():
                        fallback_xyz = pixel_homography_to_meters(court_pos)
                    else:
                        fallback_xyz = np.array([0.0, 0.0, 0.00], dtype=np.float32)

                    matches.append({
                        "ref_id": ref_id,
                        "other_id": None,
                        "other_camera": "direct_court",
                        "distance": 999.0,
                        "xyz": fallback_xyz,
                    })

        if is_debug:
            print(f"-> Totale match generati da assegnare ai 12 slot: {len(matches)}")

        # --- MATCHING DEGLI SLOT CON PERSISTENZA DEL REF_ID ---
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

                    # Priorità assoluta allo slot che conteneva già lo stesso ref_id
                    if slot.stale_frames < self.max_stale_frames and slot.current_ref_id == det_ref_id:
                        slot_cost_matrix[i, j] = 0.0
                    elif slot.ema_xyz is not None and slot.stale_frames < self.max_stale_frames:
                        dist = float(np.linalg.norm(slot.ema_xyz[:2] - det_xyz[:2]))
                        # Penalità per evitare di cambiare ref_id senza necessità
                        slot_cost_matrix[i, j] = dist + 5.0
                    else:
                        slot_cost_matrix[i, j] = 100.0  # Slot libero/scaduto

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
                slot.current_camera = match["other_camera"]
                slot.current_other_id = match["other_id"]
                slot.last_distance = match["distance"]
                slot.stale_frames = 0
                slot.assigned_this_frame = True
                assigned_match_indices.add(m_idx)

            unassigned_matches = [m for j, m in enumerate(matches) if j not in assigned_match_indices]
            for match in unassigned_matches:
                available_slot = next((s for s in slot_list if s.stale_frames >= self.max_stale_frames and not s.assigned_this_frame), None)
                if available_slot is None:
                    available_slot = next((s for s in slot_list if not s.assigned_this_frame), None)

                if available_slot is not None:
                    available_slot.update_position(match["xyz"], new_ref_id=match["ref_id"])
                    available_slot.current_ref_id = match["ref_id"]
                    available_slot.current_camera = match["other_camera"]
                    available_slot.current_other_id = match["other_id"]
                    available_slot.last_distance = match["distance"]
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
                cam_details = {"out13": slot.current_ref_id}
                if slot.current_camera and slot.current_camera not in ("direct_court", None) and slot.current_other_id is not None:
                    cam_details[slot.current_camera] = slot.current_other_id

                # Conversione esplicita in liste di float nativi di Python per compatibilità con i renderer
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