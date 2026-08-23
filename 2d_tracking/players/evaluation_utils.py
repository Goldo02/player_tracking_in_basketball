import os
import glob
import trackeval
import argparse
import numpy as np

class MOTChallengeResultExporter:
    def __init__(self):
        self.records_sampled = []  # Per i frame campionati (es. ogni 5)
        self.records_all = []      # Per TUTTI i frame

        self.gt_frame_counter = 1
        self.sampling_rate = 5 # Definibile o configurabile

    def _project_to_homography(self, track, h_mapper, view_type):
        if h_mapper is None or view_type is None:
            return None

        point = getattr(track, 'feet', None)
        if point is None and hasattr(track, 'center'):
            point = getattr(track, 'center')
        if point is None:
            bbox = getattr(track, 'bbox', None)
            if bbox is not None and hasattr(bbox, 'feet'):
                point = bbox.feet
        if point is None:
            return None

        try:
            mapped = h_mapper.map_unrectified_points_into_2d_real_world_plane(
                view_type,
                [[float(point[0]), float(point[1])]],
            )
            if mapped:
                return np.asarray(mapped[0], dtype=np.float32)
        except Exception:
            pass
        return None

    def add_tracks(self, frame_idx: int, valid_tracks: list, court_positions: dict | None = None, h_mapper=None, view_type=None):
        """
        Riceve i dati dal ciclo principale.
        Salva sempre in records_all e condizionatamente in records_sampled.
        Se vengono passate anche le coordinate sul piano dell'omografia, le aggiunge
        soltanto nel file completo *_all.txt, non nel file MOTChallenge standard.
        """
        court_positions = court_positions or {}

        for t in valid_tracks:
            w = t.x2 - t.x1
            h = t.y2 - t.y1
            confidence = getattr(t, 'confidence', 1.0) # Gestione sicura se manca confidence
            court_pos = court_positions.get(getattr(t, 'track_id', None))
            if court_pos is None and h_mapper is not None and view_type is not None:
                court_pos = self._project_to_homography(t, h_mapper, view_type)

            record = [
                frame_idx, t.track_id,
                t.x1, t.y1, w, h, confidence
            ]
            if court_pos is not None:
                record.extend([
                    float(court_pos[0]),
                    float(court_pos[1]),
                ])
            self.records_all.append(record)

        # 2. Salvataggio in versione campionata (basata sul sampling_rate)
        if frame_idx % self.sampling_rate == 0:
            for t in valid_tracks:
                w = t.x2 - t.x1
                h = t.y2 - t.y1
                confidence = getattr(t, 'confidence', 1.0)

                self.records_sampled.append([
                    self.gt_frame_counter, t.track_id,
                    t.x1, t.y1, w, h, confidence
                ])
            self.gt_frame_counter += 1

    def save(self, clip_name: str, sequence_name: str, tracker_name: str):
        base_dir = os.path.join(
            f"./person_evaluation_data/eval_data_{clip_name}",
            "predictions", tracker_name, "data"
        )
        os.makedirs(base_dir, exist_ok=True)

        # --- Percorso 1: File Campionato ({sequence_name}.txt) ---
        output_txt_path = os.path.join(base_dir, f"{sequence_name}.txt")
        with open(output_txt_path, 'w') as f:
            for r in self.records_sampled:
                f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
        print(f"✅ Storico campionato salvato in: {output_txt_path}")

        # --- Percorso 2: File con Tutti i Frame ({sequence_name}_all.txt) ---
        output_all_path = os.path.join(base_dir, f"{sequence_name}_all.txt")
        with open(output_all_path, 'w') as f:
            for r in self.records_all:
                if len(r) >= 9:
                    court_x = r[7]
                    court_y = r[8]
                    if court_x is not None and court_y is not None:
                        f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},{court_x:.4f},{court_y:.4f},-1,-1\n")
                        continue
                f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
        print(f"✅ Storico completo salvato in: {output_all_path}")

class MOTChallengeTrackerEvaluator:
    def __init__(self, clip_dir: str, tracker_name: str = "bytetrack"):
        self.clip_dir = clip_dir
        self.tracker_name = tracker_name
        self.predictions_dir = os.path.join(clip_dir, "predictions", tracker_name, "data")
        self.gt_dir = os.path.join(clip_dir, "gt")

    def _get_status(self):
        all_seqs = [os.path.basename(p) for p in glob.glob(os.path.join(self.gt_dir, "*")) if os.path.isdir(p)]
        valid = [s for s in all_seqs if os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        invalid = [s for s in all_seqs if not os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        return valid, invalid

    def _extract_metrics(self, raw_results, seq_name):
        """Estrae in modo sicuro le metriche richieste navigando la struttura TrackEval."""
        try:
            # TrackEval struttura i risultati come: [dataset_name][tracker_name][class_name][seq_name]
            # Oppure se 'COMBINED' è a livello di sequenze filtrate
            base_dict = raw_results['MotChallenge2DBox'][self.tracker_name]['pedestrian']
            
            if seq_name not in base_dict:
                return None
            
            res_dict = base_dict[seq_name]
            
            hota = res_dict['HOTA']['HOTA'] * 100
            mota = res_dict['CLEAR']['mota'] * 100
            idf1 = res_dict['Identity']['IDF1'] * 100
            deta = res_dict['HOTA']['DetA'] * 100
            idsw = res_dict['CLEAR']['IDsw']
            
            return {
                "HOTA": hota,
                "MOTA": mota,
                "IDF1": idf1,
                "DetA": deta,
                "IDswitches": int(idsw)
            }
        except Exception as e:
            return None

    def evaluate(self):
        valid, invalid = self._get_status()
        
        print(f"\n--- STATUS ELABORAZIONE (Pipeline: {self.tracker_name}) ---")
        for s in valid: print(f"✅ Inclusa (Vista): {s}")
        for s in invalid: print(f"❌ Esclusa (mancante): {s}")
        
        if not valid:
            print("❌ Nessuna sequenza valida da valutare.")
            return

        dataset_config = {
            'GT_FOLDER': self.gt_dir,
            'TRACKERS_FOLDER': os.path.join(self.clip_dir, "predictions"),
            'TRACKERS_TO_EVAL': [self.tracker_name],
            'CLASSES_TO_EVAL': ['pedestrian'],
            'BENCHMARK': 'MOTChallenge',
            'SPLIT_TO_EVAL': 'train',
            'SEQ_INFO': {seq: None for seq in valid},
            'SKIP_SPLIT_FOL': True
        }
        
        dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        
        print(f"\n--- AVVIO EVALUATOR PER: {self.tracker_name} ---")
        evaluator = trackeval.Evaluator({'DISPLAY_LESS_PROGRESS': True, 'PRINT_RESULTS': False})
        results, messages = evaluator.evaluate([dataset], metrics)
        
        # Estrazione e stampa pulita dei risultati per singola clip/vista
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
                    
                    # Estrazione corretta dagli array di TrackEval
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
            print(results)

        print("--- VALUTAZIONE COMPLETATA ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Esegui la valutazione del tracker per una specifica cartella di tracking.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Cartella di tracking da valutare (es. tracking_01, tracking_02)")
    args = parser.parse_args()

    clip_dir_path = f"./person_evaluation_data/eval_data_{args.tracking}"
    print(f"🔎 Analisi cartella di valutazione: {clip_dir_path}")

    trackers_to_evaluate = [
        "baseline_bytetrack",
        "baseline_botsort",
        "baseline_deepocsort",
        "bytetrack_slot_dist",
        "botsort_my_reid",
        "botsort_reid_slot_dist"
    ]

    for tracker in trackers_to_evaluate:
        prediction_path = os.path.join(clip_dir_path, "predictions", tracker)
        if os.path.exists(prediction_path):
            evaluator = MOTChallengeTrackerEvaluator(clip_dir_path, tracker)
            evaluator.evaluate()
        else:
            print(f"⚠️ Saltato {tracker}: Nessuna previsione trovata in {prediction_path}")