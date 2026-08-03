import os
import json
import glob
import argparse
import numpy as np
import pandas as pd
import cv2
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.signal import savgol_filter
import sys

class TrajectoryEvaluator:
    """
    Classe per la valutazione finale del tracking 3D della palla tra traiettorie filtrate.
    """
    def __init__(self, df_gt_full):
        self.df_gt_full = df_gt_full

    def evaluate_pair(self, df_pred, df_gt):
        """Calcola RMSE 3D, orizzontale (XY), verticale (Z) e metriche temporali sui frame in comune."""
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

        return {
            "rmse_3d": float(rmse_3d),
            "rmse_xy": float(rmse_xy),
            "rmse_z": float(rmse_z),
            "common_points": common_pts,
            "precision": float(precision),
            "recall": float(recall)
        }

    def print_final_report(self, df_pred_savgol, df_gt_savgol):
        """Stampa esclusivamente il report finale tra le traiettorie filtrate."""
        res = self.evaluate_pair(df_pred_savgol, df_gt_savgol)
        
        print("\n" + "="*65)
        print(f"{'REPORT FINALE: Savgol Predicted vs Savgol Ground Truth':^65}")
        print("="*65)
        print(f"    - RMSE 3D Totale:        {res['rmse_3d']:.4f} metri")
        print(f"    - RMSE Orizzontale (XY): {res['rmse_xy']:.4f} metri")
        print(f"    - RMSE Verticale (Z):    {res['rmse_z']:.4f} metri")
        print(f"    - Frame in comune:       {res['common_points']}")
        print(f"    - Recall temporale:      {res['recall']:.2f}% (sul GT)")
        print(f"    - Precisione stima:      {res['precision']:.2f}% (sulle predizioni)")
        print("="*65 + "\n")