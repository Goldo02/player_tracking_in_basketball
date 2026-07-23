import os
import glob
import trackeval
import argparse

class MOTChallengeResultExporter:
    def __init__(self):
        self.records = []
        self.gt_frame_counter = 1
        self.sampling_rate = 5 # Definibile o configurabile

    def add_tracks(self, frame_idx: int, valid_tracks: list):
        """
        Riceve i dati dal ciclo principale. 
        Decide internamente se salvare in base al frame_idx.
        """
        if frame_idx % self.sampling_rate == 0:
            for t in valid_tracks:
                # Calcolo interno: l'exporter si occupa della logica di formattazione
                w = t.x2 - t.x1
                h = t.y2 - t.y1
                self.records.append([
                    self.gt_frame_counter, t.track_id, 
                    t.x1, t.y1, w, h, t.confidence
                ])
            self.gt_frame_counter += 1

    def save(self, clip_name: str, sequence_name: str, tracker_name: str):
        # (La logica di salvataggio su file resta invariata...)
        output_txt_path = os.path.join(
            f"./person_evaluation_data/eval_data_{clip_name}", 
            "predictions", tracker_name, "data", f"{sequence_name}.txt"
        )
        os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
        with open(output_txt_path, 'w') as f:
            for r in self.records:
                f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")
        print(f"✅ Storico salvato in: {output_txt_path}")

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

    def evaluate(self):
        valid, invalid = self._get_status()
        
        print("\n--- STATUS ELABORAZIONE ---")
        for s in valid: print(f"✅ Inclusa: {s}")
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
        
        # Esegue la valutazione senza ulteriori elaborazioni manuali
        print("\n--- AVVIO EVALUATOR ---")
        trackeval.Evaluator({'DISPLAY_LESS_PROGRESS': True}).evaluate([dataset], metrics)
        print("\n--- VALUTAZIONE COMPLETATA ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Esegui la valutazione del tracker.")
    parser.add_argument("tracker", help="Nome del tracker da utilizzare (es. botsort)")
    
    args = parser.parse_args()
    
    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "baseline_botsort")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "baseline_deepocsort")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "baseline_bytetrack")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_mobileclip")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "deepocsort_mobileclip")
    # evaluator.evaluate()

    evaluator = MOTChallengeTrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "deepocsort_my_reid")
    evaluator.evaluate()

    evaluator = MOTChallengeTrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_my_reid")
    evaluator.evaluate()

    evaluator = MOTChallengeTrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_reid_slot_dist")
    evaluator.evaluate()

    evaluator = MOTChallengeTrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "deepocsort_reid_slot_dist")
    evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_reid_slot_dist_osnet")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_reid_slot_dist_team")
    # evaluator.evaluate()

    # evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "botsort_reid_slot_full")
    # evaluator.evaluate()