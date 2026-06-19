import os
import glob
import trackeval

class TrackerEvaluator:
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
    evaluator = TrackerEvaluator("./person_evaluation_data/eval_data_tracking_02", "bytetrack")
    evaluator.evaluate()