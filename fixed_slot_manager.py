import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field
from utils import BoundingBoxTracking

@dataclass
class Slot:
    slot_id: int
    current_track_id: Optional[int] = None
    last_seen_bbox: Optional[Tuple[float, float]] = None  # (x, y)
    frames_since_seen: int = 0
    is_active: bool = False
    
    # Memoria per gli embeddings (liste di array numpy)
    osnet_embeddings: List[np.ndarray] = field(default_factory=list)
    team_embeddings: List[np.ndarray] = field(default_factory=list)
    
    def update_embeddings(self, osnet_emb: Optional[np.ndarray], team_emb: Optional[np.ndarray], max_memory: int = 10):
        if osnet_emb is not None:
            self.osnet_embeddings.append(osnet_emb)
            if len(self.osnet_embeddings) > max_memory:
                self.osnet_embeddings.pop(0)
        if team_emb is not None:
            self.team_embeddings.append(team_emb)
            if len(self.team_embeddings) > max_memory:
                self.team_embeddings.pop(0)
                
    def get_mean_osnet(self) -> Optional[np.ndarray]:
        return np.mean(self.osnet_embeddings, axis=0) if self.osnet_embeddings else None

    def get_mean_team(self) -> Optional[np.ndarray]:
        return np.mean(self.team_embeddings, axis=0) if self.team_embeddings else None

class BaseSlotManager:
    def __init__(self, num_slots: int = 12, max_age: int = 5, max_emb_memory: int = 10):
        self.slots = [Slot(i) for i in range(num_slots)]
        self.max_age = max_age
        self.max_emb_memory = max_emb_memory
        # Flag per abilitare log/annotazioni di reassociazione
        self.verbose_reassoc = False
        # Ultimo stato di reassociazione dopo l'ultimo update
        self.last_reassociation = False

    def _get_center(self, bbox):
        return ((bbox.x1 + bbox.x2) / 2, (bbox.y1 + bbox.y2) / 2)

    def _compute_cost(self, slot: Slot, cand: 'BoundingBoxTracking', pred_pos: Optional[Tuple[float, float]], 
                      cand_osnet: Optional[np.ndarray], cand_team: Optional[np.ndarray]) -> float:
        """Metodo da iper-definire nelle sottoclassi per calcolare la distanza/costo"""
        raise NotImplementedError

    def update(self, 
               detected_tracks: List['BoundingBoxTracking'], 
               predictions: dict, 
               osnet_embeddings: Optional[Dict[int, np.ndarray]] = None, 
               team_embeddings: Optional[Dict[int, np.ndarray]] = None) -> List['BoundingBoxTracking']:
        
        osnet_embeddings = osnet_embeddings or {}
        team_embeddings = team_embeddings or {}
        
        # 1. Mantenimento mapping esistente
        tracked_ids_in_frame = {t.track_id for t in detected_tracks}
        prev_mapping = {s.slot_id: s.current_track_id for s in self.slots}
        self.last_reassociation = False
        
        for slot in self.slots:
            if slot.is_active:
                if slot.current_track_id in tracked_ids_in_frame:
                    track = next(t for t in detected_tracks if t.track_id == slot.current_track_id)
                    slot.last_seen_bbox = self._get_center(track)
                    slot.frames_since_seen = 0
                    # Aggiorna memoria embeddings se presenti nel frame corrente
                    slot.update_embeddings(
                        osnet_embeddings.get(track.track_id), 
                        team_embeddings.get(track.track_id),
                        self.max_emb_memory
                    )
                else:
                    slot.frames_since_seen += 1
                    if slot.frames_since_seen > self.max_age:
                        slot.is_active = False
                        slot.current_track_id = None
                        # Opzionale: pulisci memoria al reset dello slot
                        slot.osnet_embeddings.clear()
                        slot.team_embeddings.clear()

        # 2. Hungarian Matching per i NUOVI ID
        mapped_ids = {s.current_track_id for s in self.slots if s.is_active}
        new_candidates = [t for t in detected_tracks if t.track_id not in mapped_ids]
        empty_slots = [s for s in self.slots if not s.is_active]

        if new_candidates and empty_slots:
            cost_matrix = np.full((len(empty_slots), len(new_candidates)), 1000.0)
            
            for i, slot in enumerate(empty_slots):
                for j, cand in enumerate(new_candidates):
                    pred_pos = predictions.get(slot.current_track_id)
                    cand_osnet = osnet_embeddings.get(cand.track_id)
                    cand_team = team_embeddings.get(cand.track_id)
                    
                    # Chiamata polimorfica al calcolo del costo
                    cost_matrix[i, j] = self._compute_cost(slot, cand, pred_pos, cand_osnet, cand_team)
            
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                # Soglia massima di costo accettabile (può essere customizzata per classe)
                if cost_matrix[r, c] < 500: 
                    cand = new_candidates[c]
                    empty_slots[r].current_track_id = cand.track_id
                    empty_slots[r].last_seen_bbox = self._get_center(cand)
                    empty_slots[r].is_active = True
                    empty_slots[r].update_embeddings(
                        osnet_embeddings.get(cand.track_id), 
                        team_embeddings.get(cand.track_id),
                        self.max_emb_memory
                    )
                    if getattr(self, 'verbose_reassoc', False):
                        print(f"Slot {empty_slots[r].slot_id} assegnato a TrackID {cand.track_id}")

        # 3. Rimappatura finale e FILTRO
        final_id_map = {s.current_track_id: s.slot_id for s in self.slots if s.is_active}
        # Rileva se c'e' stata una reassociazione rispetto al mapping precedente
        new_mapping = {s.slot_id: s.current_track_id for s in self.slots}
        for sid, prev_tid in prev_mapping.items():
            new_tid = new_mapping.get(sid)
            if prev_tid is not None and new_tid is not None and prev_tid != new_tid:
                self.last_reassociation = True
                break
        filtered_tracks = []
        
        for box in detected_tracks:
            if box.track_id in final_id_map:
                box.track_id = final_id_map[box.track_id]
                filtered_tracks.append(box)
        
        return filtered_tracks

class DistanceSlotManager(BaseSlotManager):
    def _compute_cost(self, slot: Slot, cand: 'BoundingBoxTracking', pred_pos: Optional[Tuple[float, float]], *args) -> float:
        if pred_pos:
            return float(np.linalg.norm(np.array(pred_pos) - np.array(self._get_center(cand))))
        elif slot.last_seen_bbox is not None:
            return float(np.linalg.norm(np.array(slot.last_seen_bbox) - np.array(self._get_center(cand))))
        return 0.0  # Slot mai visto prima

class DistanceOSNETSlotManager(BaseSlotManager):
    def _compute_cost(self, slot: Slot, cand: 'BoundingBoxTracking', pred_pos: Optional[Tuple[float, float]], 
                      cand_osnet: Optional[np.ndarray], *args) -> float:
        # Costo Spaziale
        if pred_pos:
            spatial_dist = np.linalg.norm(np.array(pred_pos) - np.array(self._get_center(cand)))
        elif slot.last_seen_bbox is not None:
            spatial_dist = np.linalg.norm(np.array(slot.last_seen_bbox) - np.array(self._get_center(cand)))
        else:
            spatial_dist = 0.0

        # Costo Embedding (Coseno)
        emb_dist = 0.5 # Default se non abbiamo embedding per il confronto
        mean_osnet = slot.get_mean_osnet()
        if mean_osnet is not None and cand_osnet is not None:
            # 1 - cosine_similarity (assumendo vettori già normalizzati a norma L2)
            emb_dist = 1.0 - float(np.dot(mean_osnet, cand_osnet))
            
        # Fusione dei pesi (es. normalizzando la distanza spaziale o usando un gate)
        # Se la distanza spaziale è enorme, blocca il matching ritornando un costo alto
        if spatial_dist > 300: 
            return 1000.0
            
        return float(spatial_dist + emb_dist * 200) # Bilancia il peso spaziale ed embedding

class DistanceTeamSlotManager(BaseSlotManager):
    def _compute_cost(self, slot: Slot, cand: 'BoundingBoxTracking', pred_pos: Optional[Tuple[float, float]], 
                      _cand_osnet, cand_team: Optional[np.ndarray]) -> float:
        
        if pred_pos:
            spatial_dist = np.linalg.norm(np.array(pred_pos) - np.array(self._get_center(cand)))
        elif slot.last_seen_bbox is not None:
            spatial_dist = np.linalg.norm(np.array(slot.last_seen_bbox) - np.array(self._get_center(cand)))
        else:
            spatial_dist = 0.0

        # Vincolo di Team (Hard constraint o Soft cost)
        mean_team = slot.get_mean_team()
        if mean_team is not None and cand_team is not None:
            team_dist = 1.0 - float(np.dot(mean_team, cand_team))
            # Se appartengono chiaramente a team diversi, forziamo un costo altissimo
            if team_dist > 0.6: 
                return 1000.0
        
        return float(spatial_dist)

class FullFeatureSlotManager(BaseSlotManager):
    def _compute_cost(self, slot: Slot, cand: 'BoundingBoxTracking', pred_pos: Optional[Tuple[float, float]], 
                      cand_osnet: Optional[np.ndarray], cand_team: Optional[np.ndarray]) -> float:
        
        if pred_pos:
            spatial_dist = np.linalg.norm(np.array(pred_pos) - np.array(self._get_center(cand)))
        elif slot.last_seen_bbox is not None:
            spatial_dist = np.linalg.norm(np.array(slot.last_seen_bbox) - np.array(self._get_center(cand)))
        else:
            spatial_dist = 0.0

        # Vincolo di Team (Filtro preliminare / Hard gate)
        mean_team = slot.get_mean_team()
        if mean_team is not None and cand_team is not None:
            if (1.0 - np.dot(mean_team, cand_team)) > 0.6:
                return 1000.0 # Team differenti -> Match non permesso

        # Costo OSNET
        osnet_dist = 0.5
        mean_osnet = slot.get_mean_osnet()
        if mean_osnet is not None and cand_osnet is not None:
            osnet_dist = 1.0 - float(np.dot(mean_osnet, cand_osnet))

        if spatial_dist > 300:
            return 1000.0

        return float(spatial_dist + osnet_dist * 200)