from evaluation_utils import ResultExporter
from person_detection import RoiFilter 
from utils import BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer
import argparse
import os
from typing import List
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
from tqdm import tqdm  # Libreria per la barra progressiva e stima del tempo

class TrajectoryManager:
    def __init__(self, max_trail_len: int = 100, max_gap_frames: int = 10):
        self.max_trail_len = max_trail_len
        # Numero massimo di fotogrammi consecutivi in cui un oggetto può essere perso prima che la sua traiettoria sia considerata interrotta (e non più interpolabile).
        self.max_gap_frames = max_gap_frames
        
        # Dizionario che memorizza, per ogni track_id, una lista di tuple: (frame_idx, (x, y)).
        self.tracking_trails = defaultdict(list)
        
        # Dizionario che memorizza l'ultimo frame_idx in cui l'oggetto è stato visto.
        self.last_seen_frame = {}

    def _interpolate_points(self, start_point, end_point, num_missing):
        """Esegue un'interpolazione lineare semplice tra due punti per il numero di punti mancanti."""
        x_start, y_start = start_point
        x_end, y_end = end_point
        
        # Generiamo le coordinate interpolate
        missing_xs = np.linspace(x_start, x_end, num_missing + 2)[1:-1]
        missing_ys = np.linspace(y_start, y_end, num_missing + 2)[1:-1]
        
        # Restituiamo una lista di tuple (x, y) interpolate
        return [(float(x), float(y)) for x, y in zip(missing_xs, missing_ys)]

    def update(self, active_tracks: List[BoundingBoxTracking], frame_idx: int) -> dict:
        """
        Aggiorna le scie basandosi sugli ID forniti, interpolando i punti mancanti per un gap temporale specificato.
        """
        current_ids = {track.track_id for track in active_tracks}
        
        # --- LOGICA DI AGGIORNAMENTO E INTERPOLAZIONE ---
        for track in active_tracks:
            track_id = track.track_id
            current_position = track.feet  # Assumiamo che .feet sia una tupla (x, y)

            # Controlliamo se l'oggetto è riapparso dopo un'assenza
            if track_id in self.last_seen_frame:
                last_idx = self.last_seen_frame[track_id]
                gap_frames = frame_idx - last_idx
                
                # Se c'è un gap, ma non è troppo grande, eseguiamo l'interpolazione
                if gap_frames > 1 and gap_frames <= self.max_gap_frames:
                    # Otteniamo l'ultimo punto salvato
                    last_point = self.tracking_trails[track_id][-1][1]
                    
                    # Generiamo i punti interpolati
                    num_missing = gap_frames - 1
                    interpolated_points = self._interpolate_points(last_point, current_position, num_missing)
                    
                    # Aggiungiamo i punti interpolati alla traiettoria
                    for i, point in enumerate(interpolated_points):
                        interp_frame_idx = last_idx + i + 1
                        self.tracking_trails[track_id].append((interp_frame_idx, point))
                        
            # Aggiungiamo il punto corrente
            self.tracking_trails[track_id].append((frame_idx, current_position))
            self.last_seen_frame[track_id] = frame_idx
            
            # Gestione della lunghezza massima (basata sul numero effettivo di punti)
            if len(self.tracking_trails[track_id]) > self.max_trail_len:
                # Rimuoviamo il punto più vecchio (sia interpolato che reale)
                self.tracking_trails[track_id].pop(0)

        # --- PULIZIA ID OBSOLETI (TIMEOUT) ---
        for old_id in list(self.tracking_trails.keys()):
            if old_id not in current_ids:
                # Gestione del timeout: rimuoviamo solo se l'ultimo avvistamento è troppo vecchio
                last_seen_idx = self.last_seen_frame[old_id]
                frames_since_last_seen = frame_idx - last_seen_idx
                
                if frames_since_last_seen > self.max_gap_frames:
                    del self.tracking_trails[old_id]
                    del self.last_seen_frame[old_id]
        
        # --- RITORNO DATI PER LA VISUALIZZAZIONE ---
        # Il FrameDrawer richiede solo le coordinate (x, y), non i frame_idx. 
        # Estraiamo solo le posizioni per comodità nel disegno.
        simplified_trails = {}
        for track_id, points in self.tracking_trails.items():
            simplified_trails[track_id] = [p[1] for p in points]
            
        return simplified_trails
