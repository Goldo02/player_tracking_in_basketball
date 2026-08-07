import os
import glob
import trackeval
import argparse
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

class MOTChallengeTrackerEvaluator:
    def __init__(self, clip_dir: str, tracker_name: str = "bytetrack"):
        self.clip_dir = clip_dir
        self.tracker_name = tracker_name
        self.predictions_dir = os.path.join(clip_dir, "predictions", tracker_name, "data")
        self.gt_dir = os.path.join(clip_dir, "gt")

    def _get_status(self):
        all_seqs = []
        if os.path.exists(self.gt_dir):
            if os.path.isdir(self.gt_dir):
                all_seqs = [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(self.gt_dir, "*.txt"))]
                if not all_seqs:
                    all_seqs = [os.path.basename(p) for p in glob.glob(os.path.join(self.gt_dir, "*")) if os.path.isdir(p)]
        
        if not all_seqs:
            all_seqs = ["out"]

        valid = [s for s in all_seqs if os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        invalid = [s for s in all_seqs if not os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        return valid, invalid

    def _get_seq_length(self, seq_name: str) -> int:
        gt_file = os.path.join(self.gt_dir, f"{seq_name}.txt")
        if not os.path.exists(gt_file):
            return 100 
        
        max_frame = 0
        with open(gt_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(',')
                if parts and parts[0].isdigit():
                    frame_idx = int(parts[0])
                    if frame_idx > max_frame:
                        max_frame = frame_idx
        return max_frame if max_frame > 0 else 100

    def evaluate(self):
        valid, invalid = self._get_status()
        
        print(f"\n--- STATUS ELABORAZIONE (Pipeline: {self.tracker_name}) ---")
        for s in valid: print(f"✅ Inclusa (Vista): {s}")
        for s in invalid: print(f"❌ Esclusa (mancante): {s}")
        
        if not valid:
            print("❌ Nessuna sequenza valida da valutare.")
            return

        # --- DEBUG PRINT: Ispezioniamo le prime 3 righe dei file generati ---
        for seq_name in valid:
            pred_file = os.path.join(self.predictions_dir, f"{seq_name}.txt")
            gt_file = os.path.join(self.gt_dir, f"{seq_name}.txt")
            
            print(f"\n🔍 [DEBUG] Contenuto file Prediction ({pred_file}):")
            if os.path.exists(pred_file):
                with open(pred_file, 'r') as f:
                    for i in range(3):
                        line = f.readline()
                        if line: print(f"   Line {i+1}: {line.strip()}")
            else:
                print("   ⚠️ File prediction non trovato!")

            print(f"\n🔍 [DEBUG] Contenuto file Ground Truth ({gt_file}):")
            if os.path.exists(gt_file):
                with open(gt_file, 'r') as f:
                    for i in range(3):
                        line = f.readline()
                        if line: print(f"   Line {i+1}: {line.strip()}")
            else:
                print("   ⚠️ File GT non trovato!")
        print("-----------------------------------------------------------\n")

        seq_info_dict = {seq: self._get_seq_length(seq) for seq in valid}

        dataset_config = {
            'GT_FOLDER': self.gt_dir,
            'TRACKERS_FOLDER': os.path.join(self.clip_dir, "predictions"),
            'TRACKERS_TO_EVAL': [self.tracker_name],
            'CLASSES_TO_EVAL': ['pedestrian'],
            'BENCHMARK': 'MOTChallenge',
            'SPLIT_TO_EVAL': 'train',
            'SEQ_INFO': seq_info_dict,
            'SKIP_SPLIT_FOL': True,
            'GT_LOC_FORMAT': '{gt_folder}/{seq}.txt'
        }
        
        dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        
        print(f"\n--- AVVIO EVALUATOR PER: {self.tracker_name} ---")
        evaluator = trackeval.Evaluator({'DISPLAY_LESS_PROGRESS': True, 'PRINT_RESULTS': False})
        results, messages = evaluator.evaluate([dataset], metrics)
        
        print(f"\n==============================================")
        print(f" REPORT RISULTATI PER PIPELINE: {self.tracker_name}")
        print(f"==============================================")
        
        try:
            tracker_res = results['MotChallenge2DBox'][self.tracker_name]['COMBINED_SEQ']['pedestrian']
            seq_res = results['MotChallenge2DBox'][self.tracker_name]
            
            for seq_name in valid:
                if seq_name in seq_res:
                    print(f"\n🎥 Vista / Clip: [{seq_name}]")
                    metrics_data = seq_res[seq_name]['pedestrian']
                    
                    hota = metrics_data['HOTA']['HOTA'][0] * 100
                    deta = metrics_data['HOTA']['DetA'][0] * 100
                    mota = metrics_data['CLEAR']['MOTA'] * 100
                    idf1 = metrics_data['Identity']['IDF1'] * 100
                    idsw = int(metrics_data['CLEAR']['IDSW'])
                    fp = int(metrics_data['CLEAR']['CLR_FP'])
                    fn = int(metrics_data['CLEAR']['CLR_FN'])
                    
                    print(f"   • HOTA:  {hota:.2f}%")
                    print(f"   • DetA:  {deta:.2f}%")
                    print(f"   • MOTA:  {mota:.2f}%")
                    print(f"   • IDF1:  {idf1:.2f}%")
                    print(f"   • IDsw:  {idsw}")
                    print(f"   • FP / FN: {fp} / {fn}")
            
            print(f"\n----------------------------------------------")
            print(f" 📊 RISULTATO COMBINATO (OVERALL)")
            print(f"----------------------------------------------")
            comb_hota = tracker_res['HOTA']['HOTA'][0] * 100
            comb_deta = tracker_res['HOTA']['DetA'][0] * 100
            comb_mota = tracker_res['CLEAR']['MOTA'] * 100
            comb_idf1 = tracker_res['Identity']['IDF1'] * 100
            comb_idsw = int(tracker_res['CLEAR']['IDSW'])
            comb_fp = int(tracker_res['CLEAR']['CLR_FP'])
            comb_fn = int(tracker_res['CLEAR']['CLR_FN'])

            print(f"   • HOTA (Comb): {comb_hota:.2f}%")
            print(f"   • DetA (Comb): {comb_deta:.2f}%")
            print(f"   • MOTA (Comb): {comb_mota:.2f}%")
            print(f"   • IDF1 (Comb): {comb_idf1:.2f}%")
            print(f"   • IDsw (Comb): {comb_idsw}")
            print(f"   • FP / FN (Comb): {comb_fp} / {comb_fn}")
            print(f"==============================================\n")
            
        except Exception as e:
            print(f"⚠️ Impossibile formattazione avanzata dei risultati: {e}")

        print("--- VALUTAZIONE COMPLETATA ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Esegui la valutazione del tracker per una specifica cartella di tracking.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Cartella di tracking da valutare")
    args = parser.parse_args()

    clip_dir_path = f"./person_evaluation_data/eval_data_{args.tracking}"
    print(f"🔎 Analisi cartella di valutazione: {clip_dir_path}")

    trackers_to_evaluate = ["baseline_bytetrack"]

    for tracker in trackers_to_evaluate:
        prediction_path = os.path.join(clip_dir_path, "predictions", tracker)
        if os.path.exists(prediction_path):
            evaluator = MOTChallengeTrackerEvaluator(clip_dir_path, tracker)
            evaluator.evaluate()
        else:
            print(f"⚠️ Saltato {tracker}: Nessuna previsione trovata in {prediction_path}")