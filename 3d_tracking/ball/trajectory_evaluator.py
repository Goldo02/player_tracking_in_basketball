import numpy as np
import pandas as pd

class TrajectoryEvaluator:
    """
    Classe per la valutazione finale del tracking 3D della palla tra traiettorie filtrate.
    """
    def __init__(
        self,
        df_gt_full,
        geometry_processor=None,
        gt_2d_dict=None,
        print_high_reproj_errors: bool = True,
        reproj_error_threshold: float = 15.0,
    ):
        self.df_gt_full = df_gt_full
        self.geometry_processor = geometry_processor
        self.gt_2d_dict = gt_2d_dict
        self.print_high_reproj_errors = print_high_reproj_errors
        self.reproj_error_threshold = reproj_error_threshold

    def compute_reprojection_error(self, merged_df, cameras=(2, 4, 13), gt_2d_dict=None):
        """
        Calcola l'errore di riproiezione 2D in pixel confrontando la proiezione 2D della posizione 3D stimata
        con i punti Ground Truth 2D reali delle singole telecamere, filtrando rigorosamente per source == 'gt'.
        """
        if self.geometry_processor is None:
            try:
                from ball.geometry import BallGeometryProcessor
                self.geometry_processor = BallGeometryProcessor()
            except Exception:
                return None

        if merged_df.empty:
            return None

        if gt_2d_dict is None:
            gt_2d_dict = self.gt_2d_dict

        width = getattr(self.geometry_processor, 'width', 3840)
        height = getattr(self.geometry_processor, 'height', 2160)

        # Lookup table per i punti GT 2D reali (cam_id, frame_idx) -> np.array([x_px, y_px])
        gt_lookup = {}
        if gt_2d_dict is not None:
            for cam_id, df_cam in gt_2d_dict.items():
                if df_cam is None or df_cam.empty:
                    continue
                # Filtro rigoroso: solo source == 'gt' (scarta 'interpolated', 'none', ecc.)
                df_gt_only = df_cam[df_cam['source'].astype(str).str.strip() == 'gt']
                for _, r in df_gt_only.iterrows():
                    f_idx = int(r['frame_idx'])
                    x_val = float(r['x'])
                    y_val = float(r['y'])
                    if pd.isna(x_val) or pd.isna(y_val) or x_val <= 0 or y_val <= 0:
                        continue
                    x_px = x_val * width if x_val <= 1.0 else x_val
                    y_px = y_val * height if y_val <= 1.0 else y_val
                    gt_lookup[(int(cam_id), f_idx)] = np.array([x_px, y_px], dtype=np.float32)

        errors = []
        high_error_frames = []

        for _, row in merged_df.iterrows():
            frame_idx = int(row['frame_idx'])
            pt_pred = np.array([row['X_pred'], row['Y_pred'], row['Z_pred']], dtype=np.float32)

            pair_str = str(row.get('source_pair', row.get('source_pair_pred', ''))).strip()
            if 'Cam13-Cam2' in pair_str or '13-2' in pair_str:
                active_cams = (13, 2)
            elif 'Cam13-Cam4' in pair_str or '13-4' in pair_str:
                active_cams = (13, 4)
            else:
                continue

            for cam_id in active_cams:
                if gt_lookup:
                    px_gt = gt_lookup.get((int(cam_id), frame_idx))
                    if px_gt is None:
                        continue
                else:
                    # Fallback al calcolo 3D->2D se gt_2d_dict non è presente
                    pt_gt = np.array([row['X_gt'], row['Y_gt'], row['Z_gt']], dtype=np.float32)
                    try:
                        px_gt = self.geometry_processor.project_point(pt_gt, cam_id)
                    except Exception:
                        continue

                try:
                    px_pred = self.geometry_processor.project_point(pt_pred, cam_id)
                    if np.isfinite(px_pred).all() and np.isfinite(px_gt).all():
                        err = float(np.linalg.norm(px_pred - px_gt))
                        errors.append(err)
                        if err > self.reproj_error_threshold:
                            high_error_frames.append((frame_idx, cam_id, err))
                except Exception:
                    pass

        if self.print_high_reproj_errors and high_error_frames:
            print(f"\n⚠️  FRAME CON ERRORE DI RIPROIEZIONE > {self.reproj_error_threshold:.1f} px ({len(high_error_frames)} proiezioni):")
            print("-" * 65)
            for f_idx, c_id, err_val in high_error_frames:
                print(f"   • Frame {f_idx:4d} | Camera {c_id:2d} | Errore: {err_val:6.2f} px")
            print("-" * 65)

        if not errors:
            return None

        err_arr = np.array(errors, dtype=np.float32)
        return {
            "mean_px": float(np.mean(err_arr)),
            "max_px": float(np.max(err_arr)),
            "count": int(len(err_arr)),
        }

    def evaluate_pair(self, df_pred, df_gt):
        """Calcola RMSE 3D, orizzontale (XY), verticale (Z), errore di riproiezione (pixel) e metriche temporali sui frame in comune."""
        merged = pd.merge(df_pred, df_gt, on='frame_idx', suffixes=('_pred', '_gt'))

        if merged.empty:
            return {
                "rmse_3d": 0.0, "rmse_xy": 0.0, "rmse_z": 0.0,
                "common_points": 0, "precision": 0.0, "recall": 0.0
            }

        diff_x = merged['X_pred'] - merged['X_gt']
        diff_y = merged['Y_pred'] - merged['Y_gt']
        diff_z = merged['Z_pred'] - merged['Z_gt']

        sq_dist_3d = diff_x**2 + diff_y**2 + diff_z**2
        sq_dist_xy = diff_x**2 + diff_y**2
        sq_dist_z = diff_z**2

        rmse_3d = np.sqrt(sq_dist_3d.mean())
        rmse_xy = np.sqrt(sq_dist_xy.mean())
        rmse_z = np.sqrt(sq_dist_z.mean())

        common_pts = len(merged)
        total_gt_pts = len(self.df_gt_full) if self.df_gt_full is not None else common_pts
        total_pred_pts = len(df_pred)

        recall = (common_pts / total_gt_pts) * 100.0 if total_gt_pts > 0 else 0.0
        precision = (common_pts / total_pred_pts) * 100.0 if total_pred_pts > 0 else 0.0

        reproj = self.compute_reprojection_error(merged)

        res = {
            "rmse_3d": float(rmse_3d),
            "rmse_xy": float(rmse_xy),
            "rmse_z": float(rmse_z),
            "common_points": common_pts,
            "precision": float(precision),
            "recall": float(recall)
        }

        if reproj is not None:
            res["reproj_mean_px"] = reproj["mean_px"]
            res["reproj_max_px"] = reproj["max_px"]

        return res

    def print_final_report(self, df_pred_savgol, df_gt_savgol):
        """Stampa esclusivamente il report finale tra le traiettorie filtrate."""
        res = self.evaluate_pair(df_pred_savgol, df_gt_savgol)

        print("\n" + "="*65)
        print(f"{'REPORT FINALE: Savgol Predicted vs Savgol Ground Truth':^65}")
        print("="*65)
        print(f"    - RMSE 3D Totale:        {res['rmse_3d']:.4f} metri")
        print(f"    - RMSE Orizzontale (XY): {res['rmse_xy']:.4f} metri")
        print(f"    - RMSE Verticale (Z):    {res['rmse_z']:.4f} metri")
        if "reproj_mean_px" in res:
            print(f"    - Reprojection Error:    {res['reproj_mean_px']:.2f} px (Max: {res['reproj_max_px']:.2f} px)")
        print(f"    - Frame in comune:       {res['common_points']}")
        print(f"    - Recall temporale:      {res['recall']:.2f}% (sul GT)")
        print(f"    - Precisione stima:      {res['precision']:.2f}% (sulle predizioni)")
        print("="*65 + "\n")
