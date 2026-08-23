import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import trackeval


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT / "3d_tracking") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "3d_tracking"))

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

                adjusted_id = int(slot_id) + 1

                x1, y1, w, h = -1.0, -1.0, -1.0, -1.0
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
                    int(self.gt_frame_counter), adjusted_id,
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
                class_id = 1
                f.write(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},{class_id},{r[7]:.4f},{r[8]:.4f},{r[9]:.4f}\n")
        
        print(f"✅ [Export] Salvato file out.txt con coordinate 3D in: {output_txt_path} ({len(self.records_sampled)} righe totali)")


class MotChallenge3DBox(trackeval.datasets.MotChallenge2DBox):
    def __init__(self, config=None):
        super().__init__(config)
        self.zero_distance = self.config.get('ZERO_DISTANCE', 2.0)

    def _load_raw_file(self, tracker, seq, is_gt):
        raw_data = super()._load_raw_file(tracker, seq, is_gt)
        file_key = 'gt_dets' if is_gt else 'tracker_dets'
        if is_gt:
            file = self.config['GT_LOC_FORMAT'].format(gt_folder=self.gt_fol, seq=seq)
        else:
            file = os.path.join(self.tracker_fol, tracker, self.tracker_sub_fol, f"{seq}.txt")
            
        read_data, _ = self._load_simple_text_file(file)
        num_timesteps = self.seq_lengths[seq]
        for t in range(num_timesteps):
            time_key = str(t + 1)
            if time_key in read_data:
                time_data = np.asarray(read_data[time_key], dtype=float)
                if time_data.shape[1] >= 11:
                    raw_data[file_key][t] = np.atleast_2d(time_data[:, 8:11])
                elif time_data.shape[1] >= 10:
                    xy = np.atleast_2d(time_data[:, 8:10])
                    z = np.zeros((xy.shape[0], 1))
                    raw_data[file_key][t] = np.hstack([xy, z])
                else:
                    raw_data[file_key][t] = np.empty((0, 3))
            else:
                raw_data[file_key][t] = np.empty((0, 3))
        return raw_data

    def _calculate_similarities(self, gt_dets_t, tracker_dets_t):
        return self._calculate_euclidean_similarity(gt_dets_t, tracker_dets_t, zero_distance=self.zero_distance)


class MOTChallengeTrackerEvaluator:
    def __init__(
        self,
        tracking_name: str = "tracking_02",
        tracker_name: str = "baseline_bytetrack",
        geometry_processor=None,
    ):
        self.tracking_name = self._normalize_tracking_name(tracking_name)
        self.tracker_name = tracker_name
        self.geometry_processor = geometry_processor
        self.eval_3d_dir = self._resolve_eval_dir("3d_tracking")
        self.clip_dir = str(self.eval_3d_dir)
        self.predictions_dir = str(self.eval_3d_dir / "predictions" / tracker_name / "data")
        self.gt_dir = str(self.eval_3d_dir / "gt")
        self.predictions_3d_dir = self.predictions_dir
        self.gt_3d_dir = self.gt_dir

    @staticmethod
    def _normalize_tracking_name(tracking_name: str) -> str:
        return tracking_name if tracking_name.startswith("eval_data_") else f"eval_data_{tracking_name}"

    def _resolve_eval_dir(self, pipeline_dir: str) -> Path:
        eval_dir = PROJECT_ROOT / pipeline_dir / "players" / "person_evaluation_data" / self.tracking_name
        if not eval_dir.exists():
            raise FileNotFoundError(f"Cartella evaluation non trovata: {eval_dir}")
        return eval_dir

    def _get_status(self):
        pred_out = os.path.join(self.predictions_dir, "out.txt")
        gt_out = os.path.join(self.gt_dir, "out.txt")
        
        if os.path.exists(gt_out) and os.path.exists(pred_out):
            return ["out"], []
            
        gt_files = glob.glob(os.path.join(self.gt_dir, "*.txt"))
        all_seqs = [Path(p).stem for p in gt_files if Path(p).name != "out.txt"]
        
        valid = [s for s in all_seqs if os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        invalid = [s for s in all_seqs if not os.path.exists(os.path.join(self.predictions_dir, f"{s}.txt"))]
        return valid, invalid

    def evaluate(self):
        valid, invalid = self._get_status()

        print(f"\n--- STATUS ELABORAZIONE ({self.tracking_name} | Pipeline: {self.tracker_name}) ---")
        print(f"📁 3D Evaluation Dir: {self.eval_3d_dir}")
        for s in valid:
            print(f"✅ Inclusa (Vista): {s}")
        for s in invalid:
            print(f"❌ Esclusa (mancante): {s}")

        if not valid:
            print("❌ Nessuna sequenza valida da valutare.")
            return

        for seq in valid:
            seq_folder = os.path.join(self.gt_dir, seq)
            os.makedirs(seq_folder, exist_ok=True)
            sub_gt_dir = os.path.join(seq_folder, "gt")
            os.makedirs(sub_gt_dir, exist_ok=True)
            
            src_txt = os.path.join(self.gt_dir, f"{seq}.txt")
            dst_txt = os.path.join(sub_gt_dir, "gt.txt")
            if os.path.exists(src_txt):
                import shutil
                shutil.copy(src_txt, dst_txt)

            max_frame = 0
            if os.path.exists(dst_txt):
                with open(dst_txt, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split(",")
                        if parts and parts[0].strip().replace('.', '', 1).isdigit():
                            max_frame = max(max_frame, int(float(parts[0])))

            ini_path = os.path.join(seq_folder, "seqinfo.ini")
            with open(ini_path, "w", encoding="utf-8") as ini:
                ini.write(f"[Sequence]\nname={seq}\nimDir=\nframeRate=30\nseqLength={max(max_frame, 1)}\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n")

        dataset_config = {
            'GT_FOLDER': self.gt_dir,
            'TRACKERS_FOLDER': str(self.eval_3d_dir / "predictions"),
            'TRACKERS_TO_EVAL': [self.tracker_name],
            'CLASSES_TO_EVAL': ['pedestrian'],
            'BENCHMARK': 'MOTChallenge',
            'SPLIT_TO_EVAL': 'train',
            'SEQ_INFO': {seq: None for seq in valid},
            'SKIP_SPLIT_FOL': True,
            'PRINT_CONFIG': False,
            'ZERO_DISTANCE': 2.0,
        }

        dataset = MotChallenge3DBox(dataset_config)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]

        print(f"\n--- AVVIO EVALUATOR 3D PER: {self.tracker_name} ---")
        evaluator = trackeval.Evaluator({'DISPLAY_LESS_PROGRESS': True, 'PRINT_RESULTS': False, 'PLOT_CURVES': False})
        results, messages = evaluator.evaluate([dataset], metrics)

        print(f"\n==============================================")
        print(f" REPORT RISULTATI 3D PER PIPELINE: {self.tracker_name}")
        print(f"==============================================")

        try:
            tracker_res = results['MotChallenge3DBox'][self.tracker_name]['COMBINED_SEQ']['pedestrian']
            seq_res = results['MotChallenge3DBox'][self.tracker_name]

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

                    print(f"   • HOTA 3D: {hota:.2f}%")
                    print(f"   • DetA 3D: {deta:.2f}%")
                    print(f"   • MOTA 3D: {mota:.2f}%")
                    print(f"   • IDF1 3D: {idf1:.2f}%")
                    print(f"   • IDsw 3D: {idsw}")
                    print(f"   • FP / FN: {fp} / {fn}")

            print(f"\n----------------------------------------------")
            print(f" 📊 RISULTATO COMBINATO 3D (OVERALL)")
            print(f"----------------------------------------------")
            comb_hota = tracker_res['HOTA']['HOTA'][0] * 100
            comb_deta = tracker_res['HOTA']['DetA'][0] * 100
            comb_mota = tracker_res['CLEAR']['MOTA'] * 100
            comb_idf1 = tracker_res['Identity']['IDF1'] * 100
            comb_idsw = int(tracker_res['CLEAR']['IDSW'])
            comb_fp = int(tracker_res['CLEAR']['CLR_FP'])
            comb_fn = int(tracker_res['CLEAR']['CLR_FN'])

            print(f"   • HOTA 3D (Comb): {comb_hota:.2f}%")
            print(f"   • DetA 3D (Comb): {comb_deta:.2f}%")
            print(f"   • MOTA 3D (Comb): {comb_mota:.2f}%")
            print(f"   • IDF1 3D (Comb): {comb_idf1:.2f}%")
            print(f"   • IDsw 3D (Comb): {comb_idsw}")
            print(f"   • FP / FN (Comb): {comb_fp} / {comb_fn}")
            print(f"==============================================\n")

        except Exception as e:
            print(f"⚠️ Impossibile formattazione avanzata dei risultati: {e}")
            print(results)

        print("--- VALUTAZIONE COMPLETATA ---")


def _build_default_geometry_processor():
    try:
        from core.geometry import GeometryProcessor
    except Exception as exc:
        print(f"⚠️ GeometryProcessor non disponibile: {exc}")
        return None
    return GeometryProcessor()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valutazione triangolazione piedi 3D e tracking giocatori.")
    parser.add_argument(
        "--tracking",
        type=str,
        default="tracking_02",
        help="Nome tracking da valutare (default: tracking_02)",
    )
    parser.add_argument(
        "--pipeline", "--tracker", 
        dest="pipeline", 
        type=str, 
        default=None, 
        help="Nome della pipeline / tracker da valutare (se non specificato, esegue tutte le pipeline predefinite)"
    )

    args = parser.parse_args()

    # Lista delle pipeline predefinite da eseguire se nessuna viene passata da riga di comando
    DEFAULT_PIPELINES = [
        "baseline_bytetrack",
        "baseline_botsort",
        "baseline_deepocsort",
        "bytetrack_slot_dist",
        "botsort_my_reid",
        "botsort_reid_slot_dist"
    ]

    # Se --pipeline non è stato specificato (è None), usiamo la lista predefinita
    pipelines_to_evaluate = [args.pipeline] if args.pipeline is not None else DEFAULT_PIPELINES

    print(f"\n🚀 Avvio valutazione per {len(pipelines_to_evaluate)} pipeline: {pipelines_to_evaluate}")

    for pipeline_name in pipelines_to_evaluate:
        try:
            evaluator = MOTChallengeTrackerEvaluator(
                tracking_name=args.tracking,
                tracker_name=pipeline_name,
                geometry_processor=_build_default_geometry_processor(),
            )
            evaluator.evaluate()
        except Exception as e:
            print(f"❌ Errore durante la valutazione della pipeline '{pipeline_name}': {e}")