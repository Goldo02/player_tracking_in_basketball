import os
import json
import glob
import numpy as np
import pandas as pd
import cv2
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.signal import savgol_filter

WIDTH, HEIGHT = 3840, 2160

class FieldFilter:
    def __init__(self, x_bounds=(-15.0, 15.0), y_bounds=(-8.5, 8.5), max_height=10.0):
        """
        Filtro geometrico spaziale per validare le coordinate 3D della palla.
        - x_bounds: Limiti del campo sull'asse X (in metri) con eventuale margine.
        - y_bounds: Limiti del campo sull'asse Y (in metri) con eventuale margine.
        - max_height: Altezza massima consentita sull'asse Z (in metri).
        """
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.max_height = max_height

    def is_valid_point(self, X, Y, Z):
        """
        Verifica se il punto 3D si trova all'interno dei confini del campo 
        e sotto l'altezza massima consentita.
        """
        if not (self.x_min <= X <= self.x_max):
            return False
        if not (self.y_min <= Y <= self.y_max):
            return False
        if not (0.0 <= Z <= self.max_height):
            return False
        return True

class EpipolarGeometryFilter:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.width = width
        self.height = height
        
        # Punti di corrispondenza definiti dal primo script (calibrazione manuale/epipolare)
        self.pts_13_4_cam13 = np.array([
            [230, 1832], [675, 1091], [916, 1259], [1097, 1093],
            [552, 811],  [647, 777],  [1836, 1390], [1830, 1612]
        ], dtype=np.float32)
        
        self.pts_13_4_cam4 = np.array([
            [3090, 832], [1554, 2072], [1523, 1080], [335, 1289],
            [2371, 246], [1873, 250],  [775, 560],   [1254, 518]
        ], dtype=np.float32)
        
        self.pts_13_2_cam13 = np.array([
            [1836, 1390], [1830, 1612], [363, 1875], [275, 1884],
            [2598, 1115], [2772, 1287], [3455, 1875], [3587, 1886],
            [3065, 816],  [3152, 851],  [3220, 884]
        ], dtype=np.float32)
        
        self.pts_13_2_cam2 = np.array([
            [2787, 510],  [2300, 402],  [2542, 102], [2465, 29],
            [3146, 1362], [1958, 986],  [387, 524],  [274, 369],
            [1711, 170],  [1224, 82],   [898, 344]
        ], dtype=np.float32)
        
        # Calcolo delle Matrici Fondamentali F tramite RANSAC
        self.F_13_4, _ = cv2.findFundamentalMat(self.pts_13_4_cam13, self.pts_13_4_cam4, cv2.FM_RANSAC, 3.0, 0.99)
        self.F_13_2, _ = cv2.findFundamentalMat(self.pts_13_2_cam13, self.pts_13_2_cam2, cv2.FM_RANSAC, 3.0, 0.99)

    def check_epipolar_constraint(self, pt_src, pt_tgt, pair_type="13_4", max_distance_px=50.0):
        pt_src_arr = np.array([[[pt_src[0], pt_src[1]]]], dtype=np.float32)
        pt_tgt_arr = np.array([pt_tgt[0], pt_tgt[1]], dtype=np.float32)
        
        F = self.F_13_4 if pair_type == "13_4" else self.F_13_2
        if F is None:
            return True, 0.0
            
        lines = cv2.computeCorrespondEpilines(pt_src_arr, 1, F)
        if lines is None:
            return False, float('inf')
            
        a, b, c = lines[0][0]
        numerator = abs(a * pt_tgt_arr[0] + b * pt_tgt_arr[1] + c)
        denominator = np.sqrt(a**2 + b**2)
        
        if denominator == 0:
            return False, float('inf')
            
        distance = numerator / denominator
        return distance <= max_distance_px, float(distance)