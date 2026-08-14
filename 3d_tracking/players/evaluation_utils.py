import os

import numpy as np

class MOTChallengeResultExporter:
    def __init__(self):
        self.records_sampled = []  
        self.gt_frame_counter = 1  
        self.sampling_rate = 5     

    def add_tracks(self, frame_idx: int, valid_tracks):
        if not valid_tracks:
            return

        if frame_idx % self.sampling_rate == 0:
            if isinstance(valid_tracks, (list, tuple)):
                items = enumerate(valid_tracks)
            elif isinstance(valid_tracks, dict):
                items = valid_tracks.items()
            else:
                return

            for key, val in items:
                p_info = val
                if not isinstance(p_info, dict):
                    continue

                slot_id = p_info.get("slot_id")
                if slot_id is None:
                    slot_str = p_info.get("id", "")
                    if "slot_" in slot_str:
                        try:
                            slot_id = int(slot_str.replace("slot_", ""))
                        except ValueError:
                            slot_id = int(key) if isinstance(key, (int, float)) else 0
                    else:
                        slot_id = int(key) if isinstance(key, (int, float)) else 0

                # --- CORRETTO QUI: Aggiungiamo +1 per far partire gli ID da 1 anziché da 0 ---
                adjusted_id = int(slot_id) + 1

                box_w, box_h = 60.0, 120.0
                x1 = 50.0 + (adjusted_id * 70.0)  # Aggiornato anche il calcolo spaziale coerentemente
                y1 = 100.0                        
                w = box_w
                h = box_h
                confidence = 1.0

                x_w, y_w, z_w = -1.0, -1.0, 0.0
                xyz = p_info.get("xyz")
                if xyz is not None:
                    try:
                        if isinstance(xyz, (list, tuple, np.ndarray)) and len(xyz) >= 2:
                            x_w = float(xyz[0])
                            y_w = float(xyz[1])
                            if len(xyz) >= 3:
                                z_w = float(xyz[2])
                    except (ValueError, TypeError):
                        pass

                record_sampled = [
                    int(self.gt_frame_counter), adjusted_id,  # Usiamo l'ID corretto
                    x1, y1, w, h, confidence,
                    x_w, y_w, z_w
                ]
                self.records_sampled.append(record_sampled)

            self.gt_frame_counter += 1

    def save(self, clip_name: str, tracker_name: str = "baseline_bytetrack"):
        base_dir = os.path.join(
            "./person_evaluation_data", f"eval_data_{clip_name}",
            "predictions", tracker_name, "data"
        )
        os.makedirs(base_dir, exist_ok=True)

        output_txt_path = os.path.join(base_dir, "out.txt")
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            for r in self.records_sampled:
                # Formato a 11 colonne: inseriamo la classe '1' (pedestrian) nella colonna 8
                # r = [frame, id, x1, y1, w, h, conf, x_w, y_w, z_w]
                class_id = 1
                f.write(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},{class_id},{r[7]:.4f},{r[8]:.4f},{r[9]:.4f}\n")
        
        print(f"✅ [Export] Salvato file out.txt con classe esplicita in: {output_txt_path} ({len(self.records_sampled)} righe totali)")
