import cv2
import os
import numpy as np
from typing import Generator

class VideoBuffer:
    def __init__(self, output_path: str, fps: float = 30.0):
        self.output_path = output_path
        self.fps = fps
        self.frames = []

    def add_frame(self, frame: np.ndarray):
        """Aggiunge un frame modificato al buffer."""
        self.frames.append(frame)

    def save(self):
        """Finalizza e salva il video su disco."""
        if not self.frames:
            print("Nessun frame da salvare.")
            return

        # Recupera le dimensioni dal primo frame
        height, width = self.frames[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (width, height))
        
        for frame in self.frames:
            writer.write(frame)
        
        writer.release()
        print(f"Video salvato con successo: {self.output_path}")

class VideoProcessor:
    def __init__(self, video_path: str, window_name: str = "Video Processing Live", show_window: bool = True):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video non trovato: {video_path}")
        
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise IOError("Impossibile aprire il video")
            
        self.frame_idx = 0
        self.window_name = window_name
        self.show_window = show_window 
        
        # Inizializza la finestra grafica solo se richiesto
        if self.show_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 800, 450)

    def __iter__(self) -> Generator[tuple[int, np.ndarray], None, None]:
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            yield self.frame_idx, frame
            self.frame_idx += 1

    def display(self, frame: np.ndarray) -> bool:
        """
        Mostra il frame se la finestra è attiva e gestisce l'interruzione da tastiera.
        Restituisce False se l'utente preme 'q' per uscire, altrimenti True.
        """
        if self.show_window:
            cv2.imshow(self.window_name, frame)
            # Controlla se è stata premuta la 'q' per interrompere
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False
        return True

    def close(self):
        """Rilascia il file video e chiude le finestre grafiche se aperte."""
        self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    processor = VideoProcessor("./dataset/tracking_02/out13.mp4")
    
    for idx, frame in processor:
        processor.display(frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Interruzione utente.")
            break
            
        print(f"Processato frame {idx}")

    processor.close()