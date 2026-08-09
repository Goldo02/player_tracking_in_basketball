import cv2
import os
import numpy as np
from typing import Generator

class VideoBuffer:
    def __init__(self, output_path: str, fps: float = 30.0, buffer_dir: str = "./tmp_output/buffer_chunks"):
        self.output_path = output_path
        self.fps = fps
        self.buffer_dir = buffer_dir
        self.frames = []
        self.chunk_paths = []
        self.chunk_counter = 0

        # Crea la cartella di supporto per i chunk se non esiste
        os.makedirs(self.buffer_dir, exist_ok=True)

    def add_frame(self, frame: np.ndarray):
        """Aggiunge un frame modificato al buffer e gestisce il salvataggio a blocchi di 50."""
        self.frames.append(frame)
        
        # Ogni 50 frame, salva un chunk su disco per liberare memoria
        if len(self.frames) >= 50:
            self._flush_chunk()

    def _flush_chunk(self):
        """Salva i frame attuali come un video temporaneo nella cartella buffer_dir."""
        if not self.frames:
            return

        height, width = self.frames[0].shape[:2]
        chunk_name = os.path.join(self.buffer_dir, f"chunk_{self.chunk_counter:04d}.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(chunk_name, fourcc, self.fps, (width, height))
        
        for frame in self.frames:
            writer.write(frame)
            
        writer.release()
        
        self.chunk_paths.append(chunk_name)
        self.chunk_counter += 1
        self.frames = [] 

    def save(self):
        """Finalizza salvando gli ultimi frame rimasti e combina tutti i chunk nel video finale."""
        # Salva eventuali frame rimanenti (meno di 50)
        if self.frames:
            self._flush_chunk()

        if not self.chunk_paths:
            print("Nessun frame o chunk da salvare.")
            return

        # Legge le dimensioni dal primo chunk disponibile
        first_cap = cv2.VideoCapture(self.chunk_paths[0])
        width = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        first_cap.release()

        # Inizializza il VideoWriter definitivo
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        final_writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (width, height))

        # Legge sequenzialmente ogni chunk e scrive i frame nel video finale
        for chunk_path in self.chunk_paths:
            cap = cv2.VideoCapture(chunk_path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                final_writer.write(frame)
            cap.release()

        final_writer.release()
        print(f"Video finale combinato con successo: {self.output_path}")

        # Pulizia opzionale dei file temporanei dei chunk e della cartella
        for chunk_path in self.chunk_paths:
            if os.path.exists(chunk_path):
                os.remove(chunk_path)
        if os.path.exists(self.buffer_dir):
            try:
                os.rmdir(self.buffer_dir)
            except OSError:
                pass  # La cartella potrebbe non essere vuota o gestita altrove
            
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