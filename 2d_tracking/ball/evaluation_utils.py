import os
import sys
from typing import Dict, Optional, Tuple
from ball_tracking import TrackedBall
import glob
import numpy as np
import pandas as pd
import cv2
import os
import glob
from typing import Dict, Any
import os
import glob
import argparse
from typing import Dict, Any

class BallResultExporter:
    def __init__(self, output_txt_path: str, frame_width: int = 3840, frame_height: int = 2160):
        self.output_txt_path = output_txt_path
        self.frame_width = frame_width
        self.frame_height = frame_height

    @staticmethod
    def convert_to_yolo(
        x: float, y: float, w: float, h: float, frame_width: int, frame_height: int
    ) -> Tuple[float, float, float, float]:
        """
        Converte le coordinate del bounding box (angolo in alto a sinistra x, y + w, h)
        nel formato YOLO normalizzato (x_center, y_center, w_norm, h_norm) compreso tra 0 e 1.
        """
        if frame_width <= 0 or frame_height <= 0:
            return 0.0, 0.0, 0.0, 0.0

        x_center = (x + w / 2.0) / frame_width
        y_center = (y + h / 2.0) / frame_height
        w_norm = w / frame_width
        h_norm = h / frame_height
        
        return x_center, y_center, w_norm, h_norm

    def export(
        self,
        history_tracked_balls: Dict[int, Optional[TrackedBall]],
        last_frame_idx: Optional[int]
    ) -> None:
        if last_frame_idx is None or last_frame_idx <= 0:
            print("⚠️ Nessun frame registrato da esportare.")
            return

        os.makedirs(os.path.dirname(self.output_txt_path), exist_ok=True)
        total_frames = last_frame_idx
        
        # 1. Raccogliamo e pre-calcoliamo i dati normalizzati di tutti i frame con detection YOLO valida
        yolo_data = {}
        for f_eval in range(0, total_frames):
            tb = history_tracked_balls.get(f_eval)
            if tb is not None and tb.source.startswith("yolo_"):
                x, y, w, h = tb.to_box(default_size=20.0)
                conf = tb.detection.confidence if tb.detection is not None else 0.0
                xc, yc, wn, hn = self.convert_to_yolo(x, y, w, h, self.frame_width, self.frame_height)
                yolo_data[f_eval] = {
                    "x_center": xc, "y_center": yc, 
                    "w_norm": wn, "h_norm": hn, 
                    "confidence": conf, "source": tb.source
                }

        yolo_frames = sorted(yolo_data.keys())
        tracking_records = []

        # 2. Scansione di tutti i frame da 0 a total_frames - 1
        for f_eval in range(0, total_frames):
            tb = history_tracked_balls.get(f_eval)
            
            x_center, y_center, w_norm, h_norm = 0.0, 0.0, 0.0, 0.0
            confidence = 0.0
            source = "none"

            # CASO A: Frame YOLO diretto
            if f_eval in yolo_data:
                data = yolo_data[f_eval]
                x_center = data["x_center"]
                y_center = data["y_center"]
                w_norm = data["w_norm"]
                h_norm = data["h_norm"]
                confidence = data["confidence"]
                source = data["source"]

            # CASO B: Frame INTERMEDIO compreso tra due YOLO -> Interpolazione Lineare Pura
            elif yolo_frames and yolo_frames[0] < f_eval < yolo_frames[-1]:
                prev_yolo = max([yf for yf in yolo_frames if yf < f_eval])
                next_yolo = min([yf for yf in yolo_frames if yf > f_eval])
                
                d_prev = yolo_data[prev_yolo]
                d_next = yolo_data[next_yolo]
                
                # Fattore di interpolazione lineare (alpha tra 0 e 1)
                alpha = (f_eval - prev_yolo) / (next_yolo - prev_yolo)
                
                # Interpolazione lineare matematica perfetta sui valori normalizzati
                x_center = d_prev["x_center"] + alpha * (d_next["x_center"] - d_prev["x_center"])
                y_center = d_prev["y_center"] + alpha * (d_next["y_center"] - d_prev["y_center"])
                w_norm = d_prev["w_norm"] + alpha * (d_next["w_norm"] - d_prev["w_norm"])
                h_norm = d_prev["h_norm"] + alpha * (d_next["h_norm"] - d_prev["h_norm"])
                
                confidence = 1.0
                source = "offline_interpolated"

            # CASO C: DOPO l'ultima YOLO (Coda finale con Kalman se presente)
            elif yolo_frames and f_eval > yolo_frames[-1] and tb is not None and tb.source == "kalman_only":
                x, y, w, h = tb.to_box(default_size=20.0)
                x_center, y_center, w_norm, h_norm = self.convert_to_yolo(x, y, w, h, self.frame_width, self.frame_height)
                confidence = 0.0
                source = "kalman_only"

            # CASO D: Nessun dato
            else:
                x_center, y_center, w_norm, h_norm = 0.0, 0.0, 0.0, 0.0
                confidence = 0.0
                source = "none"

            tracking_records.append(f"{f_eval},{x_center:.6f},{y_center:.6f},{w_norm:.6f},{h_norm:.6f},{confidence:.4f},{source}\n")

        with open(self.output_txt_path, "w") as f:
            f.write("frame_idx,x_center,y_center,w_norm,h_norm,confidence,source\n")
            f.writelines(tracking_records)
            
        print(f"✅ Dati di tracking esportati correttamente in: {self.output_txt_path}")

class BallTrackerEvaluator:
    def __init__(
        self,
        tracking_file: str,
        gt_dir: str,
        iou_threshold: float = 0.5,
        video_path: str = None,
        debug_output_dir: str = "./debug_boxes",
        tracking_frame_offset: int = 0,
        frame_width: int = 3840,
        frame_height: int = 2160,
    ):
        self.tracking_file = tracking_file
        self.gt_dir = gt_dir
        self.iou_threshold = iou_threshold
        self.video_path = video_path
        self.frame_width = frame_width
        self.frame_height = frame_height

        if debug_output_dir == "./debug_boxes":
            self.debug_output_dir = os.path.join(os.path.dirname(__file__), "debug_boxes")
        else:
            self.debug_output_dir = debug_output_dir
        self.tracking_frame_offset = tracking_frame_offset
        
        if self.video_path:
            pass
            #os.makedirs(self.debug_output_dir, exist_ok=True)
            
        self.df_tracking = None
        self.df_gt = None
        self.df_merged = None
        self.df_eval = None
        self.eval_start_frame = 0
        self.eval_end_frame = 0
        
        self._load_data()

    def _load_data(self):
        """Legge e unisce i dati di tracking e di ground truth applicando la corretta sincronizzazione dei frame."""
        # 1. Caricamento del file di tracking
        if not os.path.exists(self.tracking_file):
            raise FileNotFoundError(f"File di tracking non trovato: {self.tracking_file}")
            
        self.df_tracking = pd.read_csv(
            self.tracking_file, 
            names=['frame_idx', 'x_center', 'y_center', 'w_norm', 'h_norm', 'confidence', 'source'],
            header=0 if self._has_header(self.tracking_file) else None
        )
        self.df_tracking['frame_idx'] = pd.to_numeric(self.df_tracking['frame_idx'], errors='coerce')
        self.df_tracking = self.df_tracking.dropna(subset=['frame_idx']).copy()
        self.df_tracking['frame_idx'] = self.df_tracking['frame_idx'].astype(int)
        
        # Manteniamo una copia del frame raw del tracker per i log se serve
        self.df_tracking['frame_idx_raw'] = self.df_tracking['frame_idx']

        # 2. Caricamento di tutti i file di Ground Truth nella cartella e sottocartelle
        gt_files = glob.glob(os.path.join(self.gt_dir, "**", "gt.txt"), recursive=True)
        if not gt_files:
            gt_files = glob.glob(os.path.join(self.gt_dir, "**", "*.txt"), recursive=True)
            
        if not gt_files:
            raise FileNotFoundError(f"Nessun file di Ground Truth trovato nella cartella: {self.gt_dir}")

        gt_list = []
        for file in gt_files:
            df_temp = pd.read_csv(
                file,
                names=['frame_idx', 'x', 'y', 'w', 'h', 'confidence', 'source'],
                header=0 if self._has_header(file) else None
            )
            gt_list.append(df_temp)
            
        self.df_gt = pd.concat(gt_list, ignore_index=True)
        self.df_gt = self.df_gt.drop_duplicates(subset=['frame_idx']).sort_values('frame_idx').reset_index(drop=True)
        
        # --- APPLICAZIONE DELL'OFFSET SULLA GROUND TRUTH ---
        # Il GT frame N corrisponde al frame video reale N + tracking_frame_offset
        self.df_gt['video_frame_idx'] = self.df_gt['frame_idx'] + self.tracking_frame_offset

        self.df_tracking = self.df_tracking.drop_duplicates(subset=['frame_idx']).sort_values('frame_idx').reset_index(drop=True)

        # 3. Merge dei dataframe basato sul frame reale del video (video_frame_idx del GT <-> frame_idx del Tracking)
        self.df_merged = pd.merge(
            self.df_gt, 
            self.df_tracking, 
            left_on='video_frame_idx', 
            right_on='frame_idx', 
            suffixes=('_gt', '_track'),
            how='outer'
        ).sort_values('video_frame_idx').reset_index(drop=True)
        
        # Uniformiamo la colonna frame_idx nel dataframe unito (usando l'indice del GT originale come riferimento primario)
        self.df_merged['frame_idx'] = self.df_merged['frame_idx_gt'].fillna(self.df_merged['frame_idx_track'] - self.tracking_frame_offset)
        
        # Sostituisci i NaN nei campi sorgente con 'none'
        self.df_merged['source_track'] = self.df_merged['source_track'].fillna('none')
        self.df_merged['source_gt'] = self.df_merged['source_gt'].fillna('none')

        if not self.df_tracking.empty and not self.df_gt.empty:
            self.eval_start_frame = int(self.df_merged['frame_idx'].min())
            self.eval_end_frame = int(self.df_merged['frame_idx'].max())
            self.df_eval = self.df_merged.copy()
        else:
            self.df_eval = self.df_merged.copy()

    @staticmethod
    def _has_header(filepath):
        """Controlla se il file CSV ha un header testuale."""
        with open(filepath, 'r') as f:
            first_line = f.readline()
        try:
            float(first_line.split(',')[0])
            return False
        except ValueError:
            return True

    def _calculate_iou(self, box1, box2):
        """Calcola l'Intersection over Union (IoU) tra due bounding box [x_center, y_center, w, h]."""
        b1_x1, b1_y1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
        b1_x2, b1_y2 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
        
        b2_x1, b2_y1 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
        b2_x2, b2_y2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2
        
        inter_x1 = max(b1_x1, b2_x1)
        inter_y1 = max(b1_y1, b2_y1)
        inter_x2 = min(b1_x2, b2_x2)
        inter_y2 = min(b1_y2, b2_y2)
        
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        
        b1_area = box1[2] * box1[3]
        b2_area = box2[2] * box2[3]
        
        union_area = b1_area + b2_area - inter_area
        if union_area == 0:
            return 0.0
        return inter_area / union_area

    def _save_debug_image(
        self,
        frame_idx: int,
        box_gt,
        box_track,
        iou: float,
        tracker_frame_idx: Optional[int] = None,
    ):
        """Apre il frame GT valutato, disegna GT e tracking, e salva un debug leggibile."""
        if not self.video_path or not os.path.exists(self.video_path):
            return

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return

        # Allineamento: il GT frame N va mostrato sul video frame N + offset.
        target_frame = max(0, frame_idx + self.tracking_frame_offset)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        
        success, img = cap.read()
        cap.release()

        if not success or img is None:
            return

        h_img, w_img, _ = img.shape

        def norm_to_pixel(box):
            cx, cy, w_box, h_box = box
            x1 = int((cx - w_box / 2) * w_img)
            y1 = int((cy - h_box / 2) * h_img)
            x2 = int((cx + w_box / 2) * w_img)
            y2 = int((cy + h_box / 2) * h_img)
            return x1, y1, x2, y2

        # Disegna Ground Truth in VERDE (sempre presente)
        gt_x1, gt_y1, gt_x2, gt_y2 = norm_to_pixel(box_gt)
        gt_x1, gt_y1, gt_x2, gt_y2 = self._clamp_box(gt_x1, gt_y1, gt_x2, gt_y2, w_img, h_img)
        cv2.rectangle(img, (gt_x1, gt_y1), (gt_x2, gt_y2), (0, 255, 0), 2)
        cv2.putText(img, "GT", (gt_x1, max(0, gt_y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Controlla se box_track contiene valori validi (non NaN) prima di disegnarla
        has_valid_track = all(pd.notna(val) for val in box_track)
        if has_valid_track:
            tr_x1, tr_y1, tr_x2, tr_y2 = norm_to_pixel(box_track)
            tr_x1, tr_y1, tr_x2, tr_y2 = self._clamp_box(tr_x1, tr_y1, tr_x2, tr_y2, w_img, h_img)
            
            # Disegna il tracking in ROSSO
            cv2.rectangle(img, (tr_x1, tr_y1), (tr_x2, tr_y2), (0, 0, 255), 2)
            cv2.putText(img, "TRACK", (tr_x1, max(0, tr_y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Info testuali sul frame e sull'IoU
        caption = f"GT frame: {frame_idx} | video frame: {target_frame}"
        if tracker_frame_idx is not None:
            caption += f" | tracker raw: {tracker_frame_idx}"
        caption += f" | IoU: {iou:.3f}"
        cv2.putText(img, caption, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Salva l'immagine nella cartella di output
        if tracker_frame_idx is not None:
            out_name = f"debug_frame_gt_{frame_idx:06d}_video_{target_frame:06d}_tracker_{tracker_frame_idx:06d}.jpg"
        else:
            out_name = f"debug_frame_gt_{frame_idx:06d}_video_{target_frame:06d}.jpg"
        out_path = os.path.join(self.debug_output_dir, out_name)
        cv2.imwrite(out_path, img)

    @staticmethod
    def _clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Tuple[int, int, int, int]:
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return x1, y1, x2, y2

    def evaluate_detection_yolo(self):
        df = self.df_eval.copy()
        
        gt_pure = (df['source_gt'] == 'gt')
        yolo_detected = df['source_track'].str.startswith('yolo_')
        
        total_gt_pure = gt_pure.sum()
        if total_gt_pure == 0:
            coverage = 0.0
        else:
            yolo_hits_on_gt = (gt_pure & yolo_detected).sum()
            coverage = yolo_hits_on_gt / total_gt_pure

        tp, fp, fn = 0, 0, 0
        
        for _, row in df[gt_pure].iterrows():
            is_yolo = str(row['source_track']).startswith('yolo_')
            tracker_frame_idx = row.get('frame_idx_raw')
            tracker_frame_idx = int(tracker_frame_idx) if pd.notna(tracker_frame_idx) else None
            box_gt = [row['x'], row['y'], row['w'], row['h']]
            box_track = [row['x_center'], row['y_center'], row['w_norm'], row['h_norm']]

            if is_yolo:
                iou = self._calculate_iou(box_gt, box_track)
                # self._save_debug_image(int(row['frame_idx']), box_gt, box_track, iou, tracker_frame_idx)
                
                if iou >= self.iou_threshold:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            else:
                # self._save_debug_image(int(row['frame_idx']), box_gt, box_track, 0.0, tracker_frame_idx)
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "yolo_detection_coverage": coverage
        }
    
    def evaluate_spatial_rmse(self):
        """
        2. Precisione Spaziale (RMSE):
        - RMSE su YOLO puro (frame con detection YOLO diretta + GT valida).
        - RMSE su Interpolazione / Kalman (frame con stime derivate + GT valida).
        """
        df = self.df_eval.copy()
        gt_valid = df['source_gt'].isin(['gt', 'interpolated'])
        
        # Filtro YOLO puro
        yolo_mask = gt_valid & df['source_track'].str.startswith('yolo_')
        df_yolo = df[yolo_mask]
        rmse_yolo = 0.0
        count_yolo = len(df_yolo)
        if count_yolo > 0:
            sq_err_yolo = (df_yolo['x'] - df_yolo['x_center'])**2 + (df_yolo['y'] - df_yolo['y_center'])**2
            rmse_yolo = np.sqrt(sq_err_yolo.mean())

        # Filtro Interpolazione / Kalman (es. kalman_only, offline_interpolated)
        kalman_interp_mask = gt_valid & df['source_track'].isin(['kalman_only', 'offline_interpolated'])
        df_ki = df[kalman_interp_mask]
        rmse_ki = 0.0
        count_ki = len(df_ki)
        if count_ki > 0:
            sq_err_ki = (df_ki['x'] - df_ki['x_center'])**2 + (df_ki['y'] - df_ki['y_center'])**2
            rmse_ki = np.sqrt(sq_err_ki.mean())

        return {
            "rmse_yolo_puro": rmse_yolo,
            "count_yolo": count_yolo,
            "rmse_kalman_interpolated": rmse_ki,
            "count_kalman_interpolated": count_ki
        }

    def evaluate_global_errors(self):
        """
        3. Errori e Copertura Globale del Sistema:
        - False Allucinazioni: % frame in cui il tracker ha traccia valida ma GT è 'none'.
        - Blackout (Falsi Negativi): % frame in cui GT indica palla presente ma tracker è 'none'.
        """
        df = self.df_eval.copy()
        total_frames = len(df)
        if total_frames == 0:
            return {"false_hallucination_pct": 0.0, "blackout_pct": 0.0}

        # False Allucinazioni: Tracker attivo (non 'none') ma GT assente ('none')
        tracker_active = df['source_track'] != 'none'
        gt_absent = df['source_gt'] == 'none'
        false_hallucinations = (tracker_active & gt_absent).sum()
        false_hallucination_pct = (false_hallucinations / total_frames) * 100

        # Blackout: GT presente (non 'none') ma Tracker assente ('none')
        gt_present = df['source_gt'] != 'none'
        tracker_absent = df['source_track'] == 'none'
        blackouts = (gt_present & tracker_absent).sum()
        blackout_pct = (blackouts / total_frames) * 100

        return {
            "false_hallucination_pct": false_hallucination_pct,
            "blackout_pct": blackout_pct
        }

    def generate_report(self):
        """Esegue tutte le metriche e stampa un report formattato."""
        det_metrics = self.evaluate_detection_yolo()
        spatial_metrics = self.evaluate_spatial_rmse()
        global_metrics = self.evaluate_global_errors()
        
        total_frames = len(self.df_eval) if self.df_eval is not None else 0

        # Calcolo dell'RMSE in pixel (usando la dimensione media o l'approssimazione euclidea)
        # Qui moltiplichiamo l'errore normalizzato per la larghezza/altezza media in pixel
        diag_pixels = np.sqrt(self.frame_width**2 + self.frame_height**2)
        
        # Conversione stimata in pixel (approssimazione geometrica sull'errore radice quadrata)
        rmse_yolo_px = spatial_metrics['rmse_yolo_puro'] * (self.frame_width + self.frame_height) / 2
        rmse_ki_px = spatial_metrics['rmse_kalman_interpolated'] * (self.frame_width + self.frame_height) / 2

        report = "\n" + "="*60 + "\n"
        report += "       BALL TRACKER EVALUATION REPORT (4K RESOLUTION)       \n"
        report += "="*60 + "\n\n"
        report += f"  * Totale Frame Analizzati    : {total_frames}\n"
        report += f"  * Risoluzione Video          : {self.frame_width}x{self.frame_height} px\n\n"
        
        report += "--- 1. Performance di Detection (YOLO Puro) ---\n"
        report += f"  * Precision                  : {det_metrics['precision'] * 100:.2f}%\n"
        report += f"  * Recall                     : {det_metrics['recall'] * 100:.2f}%\n"
        report += f"  * F1-Score                   : {det_metrics['f1_score'] * 100:.2f}%\n"
        report += f"  * YOLO Detection Coverage    : {det_metrics['yolo_detection_coverage'] * 100:.2f}%\n\n"

        report += "--- 2. Precisione Spaziale (RMSE) ---\n"
        report += f"  * RMSE YOLO Puro             : {spatial_metrics['rmse_yolo_puro']:.4f} (~{rmse_yolo_px:.1f} px) [su {spatial_metrics['count_yolo']} frame]\n"
        report += f"  * RMSE Kalman / Interpolated : {spatial_metrics['rmse_kalman_interpolated']:.4f} (~{rmse_ki_px:.1f} px) [su {spatial_metrics['count_kalman_interpolated']} frame]\n\n"

        report += "--- 3. Errori e Copertura Globale del Sistema ---\n"
        report += f"  * False Allucinazioni        : {global_metrics['false_hallucination_pct']:.2f}%\n"
        report += f"  * Blackout (Falsi Negativi)  : {global_metrics['blackout_pct']:.2f}%\n"
        report += "="*60
        
        print(report)
        return {**det_metrics, **spatial_metrics, **global_metrics, "total_frames": total_frames}

def evaluate_tracking_session(tracking_name: str, video_base_dir: str = "../../dataset", eval_base_dir: str = "ball_evaluation_data") -> Dict[str, Dict[str, Any]]:
    """
    Esegue la valutazione per tutte le clip/viste trovate per un determinato tracking.
    """
    eval_folder_name = tracking_name if tracking_name.startswith("eval_data_") else f"eval_data_{tracking_name}"
    target_eval_path = os.path.join(eval_base_dir, eval_folder_name)
    
    if not os.path.exists(target_eval_path):
        print(f"❌ Cartella di valutazione non trovata: {target_eval_path}")
        return {}

    # Trova tutte le clip presenti nella cartella di evaluation (es. out13, out4, out2)
    clip_names = [d for d in os.listdir(target_eval_path) if os.path.isdir(os.path.join(target_eval_path, d))]
    
    session_results = {}
    
    print(f"\n" + "🌐" + f" Avvio valutazione globale per il tracking: {tracking_name} " + "🌐")
    print(f"Trovate {len(clip_names)} clip da valutare: {clip_names}\n")

    # Mappatura inversa o logica per risalire al video e alla vista
    # (Ad esempio out13 = frontal, out4 = left, out2 = right)
    clip_to_view = {"out13": "frontal", "out4": "left", "out2": "right"}

    for clip_name in clip_names:
        view_name = clip_to_view.get(clip_name, "unknown")
        
        # Percorsi specifici per la clip corrente
        tracking_file = os.path.join("ball_evaluation_data", eval_folder_name, clip_name, "predictions", "predicted_tracking_data.txt")
        gt_dir = os.path.join(target_eval_path, clip_name, "gt")
        video_path = os.path.join(video_base_dir, tracking_name, f"{clip_name}.mp4")

        print(f"\n--- Valutazione Clip: {clip_name} (Vista: {view_name}) ---")
        
        if not os.path.exists(tracking_file):
            print(f"⚠️ File di tracking non trovato per la clip {clip_name} in: {tracking_file}")
            continue
            
        if not os.path.exists(video_path):
            print(f"⚠️ Video originale non trovato: {video_path}")
            video_path = None # L'evaluator gestisce video_path=None disattivando i debug image

        try:
            evaluator = BallTrackerEvaluator(
                tracking_file=tracking_file,
                gt_dir=gt_dir,
                iou_threshold=0.5,
                video_path=video_path,
                debug_output_dir=f"./debug_boxes_{tracking_name}_{clip_name}"
            )
            
            # Genera il report per la singola clip
            metrics = evaluator.generate_report()
            session_results[clip_name] = {
                "view": view_name,
                "metrics": metrics
            }
            
        except Exception as e:
            print(f"❌ Errore durante la valutazione della clip {clip_name}: {e}")

    return session_results

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione automatica multi-clip del tracking della palla.")
    parser.add_argument("--tracking", type=str, default="tracking_02",
                        help="Nome della cartella di tracking da valutare (es. tracking_01, tracking_02)")
    return parser.parse_args()

# ==========================================
# Esecuzione principale
# ==========================================
if __name__ == "__main__":
    args = parse_args()
    current_tracking = args.tracking
    
    results_summary = evaluate_tracking_session(
        tracking_name=current_tracking,
        video_base_dir="../../dataset",
        eval_base_dir="ball_evaluation_data"
    )
    
    print(f"\n✨ Valutazione completata per il tracking '{current_tracking}'. Clip elaborate con successo: {list(results_summary.keys())}")