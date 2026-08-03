import numpy as np
from collections import deque

class TrackPointSmoother:
    def __init__(self, max_history: int = 10, max_jump_distance: float = 25.0, alpha: float = 0.4):
        """
        Args:
            max_history: Numero massimo di punti recenti da mantenere in memoria (finestra di 10).
            max_jump_distance: Soglia in pixel oltre la quale il movimento è considerato uno scatto anomalo (reset memoria).
            alpha: Peso della EMA (Exponential Moving Average) per rendere il punto fluido.
        """
        self.max_history = max_history
        self.max_jump_distance = max_jump_distance
        self.alpha = alpha
        # Dizionario che memorizza una deque per ogni track_id: {track_id: deque([p1, p2, ...], maxlen=4)}
        self.histories = {}
        # Memorizza l'ultimo punto filtrato per ciascun track_id per calcolare la EMA
        self.smoothed_positions = {}

    def update(self, track_id: int, current_pt: np.ndarray) -> np.ndarray:
        current_pt = np.array(current_pt, dtype=np.float32)
        
        # Se è la prima volta che vediamo questo track_id, inizializziamo la memoria
        if track_id not in self.histories:
            self.histories[track_id] = deque(maxlen=self.max_history)
            self.histories[track_id].append(current_pt)
            self.smoothed_positions[track_id] = current_pt.copy()
            return current_pt

        # Calcoliamo la posizione di riferimento precedente (o la media della cronologia recente)
        history = self.histories[track_id]
        last_smoothed = self.smoothed_positions[track_id]
        
        # Controllo della distanza: se il punto corrente è troppo distante dall'ultimo noto, resettiamo
        distance = np.linalg.norm(current_pt - last_smoothed)
        if distance > self.max_jump_distance:
            # Reset della memoria per questo ID specifico a causa dello scatto anomalo
            history.clear()
            history.append(current_pt)
            self.smoothed_positions[track_id] = current_pt.copy()
            return current_pt

        # Applicazione dello smoothing (Media Esponenziale tra il nuovo punto e l'ultimo filtrato)
        smoothed_pt = self.alpha * current_pt + (1 - self.alpha) * last_smoothed
        
        # Aggiorniamo la history e la posizione filtrata
        history.append(current_pt)
        self.smoothed_positions[track_id] = smoothed_pt
        
        return smoothed_pt

    def clean_stale_tracks(self, active_track_ids: list):
        """Pulisce la memoria dei track_id che non sono più attivi per evitare memory leak."""
        current_keys = list(self.histories.keys())
        for tid in current_keys:
            if tid not in active_track_ids:
                del self.histories[tid]
                del self.smoothed_positions[tid]