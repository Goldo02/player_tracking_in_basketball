import os
import json
import glob
import numpy as np
import pandas as pd
import cv2
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.signal import savgol_filter

from filters import EpipolarGeometryFilter, FieldFilter

WIDTH, HEIGHT = 3840, 2160

class GeometryTransform:
    def __init__(self):
        self.width = WIDTH
        self.height = HEIGHT
        self.epipolar_filter = EpipolarGeometryFilter()
        self.field_filter = FieldFilter(x_bounds=(-15.0, 15.0), y_bounds=(-8.5, 8.5), max_height=10.0)

    def load_projection_matrix(self, calib_path):
        print(f"Caricamento matrice di proiezione da: {calib_path}")
        with open(calib_path, 'r') as f:
            calib = json.load(f)
            
        mtx = np.array(calib["mtx"], dtype=np.float32)
        dist = np.array(calib["dist"], dtype=np.float32)
        rvec = np.array(calib["rvecs"], dtype=np.float32)
        tvec = np.array(calib["tvecs"], dtype=np.float32)
        
        R, _ = cv2.Rodrigues(rvec)
        RT = np.hstack((R, tvec))
        P = mtx @ RT
        return mtx, dist, P

    def get_calib_path(self, cam_id):
        path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib_real.json")
        if not os.path.exists(path):
            path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib.json")
        return path

    def process_pair(self, row, cam_src_key, cam_tgt_key, mtx_src, dist_src, P_src, mtx_tgt, dist_tgt, P_tgt, allowed_sources, max_epi_dist=225.0):
        source_src = str(row.get(f'source_{cam_src_key}', '')).strip()
        source_tgt = str(row.get(f'source_{cam_tgt_key}', '')).strip()
        
        if pd.isna(row.get(f'x_{cam_src_key}')) or pd.isna(row.get(f'x_{cam_tgt_key}')):
            return None, "Dati mancanti (NaN)"
            
        if source_src not in allowed_sources or source_tgt not in allowed_sources:
            return None, f"Sorgenti non valide (src: '{source_src}', tgt: '{source_tgt}')"
        
        if source_src == 'none' or source_tgt == 'none':
            return None, "Sorgente 'none'"
            
        x_src = row[f'x_{cam_src_key}'] * self.width
        y_src = row[f'y_{cam_src_key}'] * self.height
        x_tgt = row[f'x_{cam_tgt_key}'] * self.width
        y_tgt = row[f'y_{cam_tgt_key}'] * self.height
        
        if x_src == 0.0 or y_src == 0.0 or x_tgt == 0.0 or y_tgt == 0.0:
            return None, "Coordinate a zero (0.0)"
        
        pair_identifier = "13_4" if (cam_src_key == 'cam13' and cam_tgt_key == 'cam4') or (cam_src_key == 'cam4' and cam_tgt_key == 'cam13') else "13_2"
        
        # Modificato per restituire anche la distanza calcolata
        is_valid_epipolar, epi_dist = self.epipolar_filter.check_epipolar_constraint(
            (x_src, y_src) if cam_src_key == 'cam13' else (x_tgt, y_tgt),
            (x_tgt, y_tgt) if cam_src_key == 'cam13' else (x_src, y_src),
            pair_type=pair_identifier,
            max_distance_px=max_epi_dist
        )
        
        if not is_valid_epipolar:
            return None, f"Rifiutato da EpipolarGeometryFilter (Distanza: {epi_dist:.2f}px > {max_epi_dist}px)"
        
        pts_src_arr = np.array([[[x_src, y_src]]], dtype=np.float32)
        pts_tgt_arr = np.array([[[x_tgt, y_tgt]]], dtype=np.float32)
        
        pt_src_undist = cv2.undistortPoints(pts_src_arr, mtx_src, dist_src, P=mtx_src)
        pt_tgt_undist = cv2.undistortPoints(pts_tgt_arr, mtx_tgt, dist_tgt, P=mtx_tgt)
        
        point_4d_hom = cv2.triangulatePoints(P_src, P_tgt, pt_src_undist, pt_tgt_undist)
        
        if point_4d_hom[3] != 0:
            X_mm = point_4d_hom[0][0] / point_4d_hom[3][0]
            Y_mm = point_4d_hom[1][0] / point_4d_hom[3][0]
            Z_mm = point_4d_hom[2][0] / point_4d_hom[3][0]
            
            X = float(X_mm) / 1000.0
            Y = float(Y_mm) / 1000.0
            Z = float(Z_mm) / 1000.0
            
            if not self.field_filter.is_valid_point(X, Y, Z):
                return None, f"Rifiutato da FieldFilter (X={X:.2f}, Y={Y:.2f}, Z={Z:.2f})"
            
            return (X, Y, Z), "OK"
            
        return None, "Triangolazione fallita (W=0)"
