import cv2
import numpy as np
import json
import os
import re

class HomographyMap:
    def __init__(self, output_dir="../../tmp_output", camera_data_dir="../../camera_data"):
        self.output_dir = output_dir
        self.camera_data_dir = camera_data_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _get_calib_path(self, cam_index):
        """Cerca prima la calibrazione reale, altrimenti quella standard."""
        calib_path = os.path.join(self.camera_data_dir, f"cam_{cam_index}", "calib", "camera_calib_real.json")
        if not os.path.exists(calib_path):
            calib_path = os.path.join(self.camera_data_dir, f"cam_{cam_index}", "calib", "camera_calib.json")
        return calib_path

    def load_calibration(self, calib_path):
        """Carica i parametri di calibrazione della camera da file JSON."""
        with open(calib_path, 'r') as f:
            calib = json.load(f)
        mtx = np.array(calib["mtx"], dtype=np.float32)
        dist = np.array(calib["dist"], dtype=np.float32)
        return mtx, dist

    def load_homography_matrices(self, filename="homography_matrices.json"):
        """Carica le matrici di omografia precedentemente salvate dal file JSON."""
        homography_path = os.path.join(self.output_dir, filename)
        if not os.path.exists(homography_path):
            raise FileNotFoundError(f"File delle matrici non trovato in {homography_path}")
        
        with open(homography_path, 'r') as f:
            h_data = json.load(f)
        
        self.homographies = {}
        for view_name, data in h_data.items():
            self.homographies[view_name] = np.array(data["homography_matrix"], dtype=np.float32)
        return self.homographies

    def extract_and_rectify_first_frames(self):
        """1. Estrae e rettifica il primo frame per ogni telecamera."""
        video_paths = [
            "../../dataset/tracking_02/out13.mp4",
            "../../dataset/tracking_02/out4.mp4",
            "../../dataset/tracking_02/out2.mp4"
        ]
        
        rectified_dir = os.path.join(self.output_dir, "tmp_rectified_frames")
        os.makedirs(rectified_dir, exist_ok=True)
        
        for video_path in video_paths:
            if not os.path.exists(video_path):
                print(f"Video non trovato: {video_path}")
                continue
                
            basename = os.path.basename(video_path)
            match = re.search(r'out(\d+)\.mp4', basename, re.IGNORECASE)
            if match:
                cam_index = match.group(1)
                calib_path = self._get_calib_path(cam_index)
            else:
                print(f"Impossibile estrarre l'indice della camera da: {basename}")
                continue
                
            if not os.path.exists(calib_path):
                print(f"File di calibrazione non trovato per cam {cam_index} in {calib_path}")
                continue
                
            mtx, dist = self.load_calibration(calib_path)
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Errore nell'apertura del video: {video_path}")
                continue
                
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            map_x, map_y = cv2.initUndistortRectifyMap(mtx, dist, None, mtx, (width, height), cv2.CV_32FC1)
            
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                rectified_frame = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR)
                out_filename = f"rectified_first_frame_out{cam_index}.jpg"
                out_filepath = os.path.join(rectified_dir, out_filename)
                cv2.imwrite(out_filepath, rectified_frame)
                print(f"Salvato con successo: {out_filepath}")
            else:
                print(f"Impossibile leggere il primo frame da {video_path}")

    def compute_homography_matrices(self):
        """2. Calcola e salva le matrici di omografia per out13, out2 e out4 basate sui punti definiti."""
        
        # Dataset dei punti per le tre viste
        datasets = {
            "out13": {
                "image_points": [
                    [738, 958], [1848, 980], [1828, 1618], [2914, 998],
                    [576, 1370], [1420, 1030], [1580, 1040], [1420, 1384],
                    [2244, 1392], [2108, 1050], [3038, 1397], [2628, 1058]
                ],
                "court_points": [
                    [80, 43], [448, 43], [447, 437], [815, 43],
                    [211, 358], [211, 122], [369, 122], [370, 358],
                    [527, 358], [527, 122], [684, 358], [684, 122]
                ]
            },
            "out2": {
                "image_points": [
                    [571, 1464], [1817, 2083], [3164, 1375], [1958, 989],
                    [1412, 907], [3705, 1607], [2420, 614], [2800, 505],
                    [3127, 414], [2304, 400]
                ],
                "court_points": [
                    [80, 176], [80, 304], [233, 304], [233, 176],
                    [211, 122], [211, 358], [369, 122], [448, 122],
                    [527, 122], [448, 43]
                ]
            },
            "out4": {
                "image_points": [
                    [286, 1301], [1521, 1083], [1548, 2090], [2810, 1653],
                    [2058, 1068], [1111, 693], [746, 549], [1245, 512]
                ],
                "court_points": [
                    [662, 304], [662, 176], [815, 304], [815, 176],
                    [648, 122], [527, 122], [448, 122], [448, 43]
                ]
            }
        }

        all_homographies = {}

        for view_name, data in datasets.items():
            pts_src = np.array(data["image_points"], dtype=np.float32)
            pts_dst = np.array(data["court_points"], dtype=np.float32)

            # Calcolo della matrice di omografia con RANSAC
            H, status = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)

            if H is not None:
                valid_points_count = int(np.sum(status))
                print(f"\n[{view_name}] Matrice di Omografia calcolata (Inliers RANSAC: {valid_points_count}/{len(pts_src)})")
                all_homographies[view_name] = {
                    "homography_matrix": H.tolist(),
                    "inliers_count": valid_points_count,
                    "total_points": len(pts_src)
                }
            else:
                print(f"[{view_name}] Errore nel calcolo dell'omografia.")

        output_path = os.path.join(self.output_dir, "homography_matrices.json")
        with open(output_path, 'w') as f:
            json.dump(all_homographies, f, indent=4)
            
        print(f"\nTutte le matrici di omografia sono state salvate in: {output_path}")

    def map_unrectified_points_into_2d_real_world_plane(self, view_type, points_list):
        """
        Prende in input il tipo di vista ('out13', 'out2', 'out4') e una lista di punti 
        corrispondenti ai piedi nell'immagine non rettificata, rimuove la distorsione 
        e applica la matrice di omografia per mapparli nel piano reale 2D.
        """
        view_type = view_type.lower()
        match = re.search(r'(\d+)', view_type)
        if not match:
            raise ValueError(f"Vista non valida: {view_type}")
        cam_index = match.group(1)

        # Caricamento calibrazione
        calib_path = self._get_calib_path(cam_index)
        if not os.path.exists(calib_path):
            raise FileNotFoundError(f"File di calibrazione non trovato per la camera {cam_index}: {calib_path}")
        mtx, dist = self.load_calibration(calib_path)

        # Caricamento matrice di omografia dal file salvato
        homography_path = os.path.join(self.output_dir, "homography_matrices.json")
        if not os.path.exists(homography_path):
            raise FileNotFoundError(f"File delle matrici di omografia non trovato in {homography_path}. Eseguire prima il calcolo.")
        
        with open(homography_path, 'r') as f:
            h_data = json.load(f)
        
        if view_type not in h_data:
            raise KeyError(f"Matrice di omografia per la vista '{view_type}' non presente nel file di configurazione.")
        
        H = np.array(h_data[view_type]["homography_matrix"], dtype=np.float32)

        if not points_list:
            return []

        # Preparazione dei punti per cv2.undistortPoints (richiede formato Nx1x2)
        pts_input = np.array(points_list, dtype=np.float32).reshape(-1, 1, 2)

        # Rimozione della distorsione e proiezione sul piano immagine normalizzato/rettificato
        # Usiamo R=None e P=mtx in modo che i punti vengano riscaldati nello spazio dei pixel originali calibrati
        pts_undistorted = cv2.undistortPoints(pts_input, mtx, dist, R=None, P=mtx)

        # Applicazione della trasformazione di omografia (cv2.perspectiveTransform richiede Nx1x2)
        pts_court = cv2.perspectiveTransform(pts_undistorted, H)

        # Riconversione in lista di tuple/liste standard (x, y)
        mapped_points = pts_court.reshape(-1, 2).tolist()

        # Inversione/specchiamento degli assi X e Y per le telecamere slave (out4 e out2)
        if view_type in ["out2", "out4"]:
            court_width = 895.0
            court_height = 480.0
            mapped_points = [[court_width - x, court_height - y] for x, y in mapped_points]

        return mapped_points

if __name__ == "__main__":
    # --- ESEMPIO DI UTILIZZO ---
    
    EXTRACT_AND_RECTIFY = False   # Imposta a True per estrarre e rettificare i primi frame
    COMPUTE_HOMOGRAPHY = True     # Imposta a True per calcolare e salvare le omografie
    TEST_MAPPING = True           # Imposta a True per testare il mapping dei punti
    
    mapper = HomographyMap()

    if EXTRACT_AND_RECTIFY:
        print("=== Esecuzione: Estrazione e rettifica primi frame ===")
        mapper.extract_and_rectify_first_frames()
        
    if COMPUTE_HOMOGRAPHY:
        print("\n=== Esecuzione: Calcolo e salvataggio omografie ===")
        mapper.compute_homography_matrices()

    if TEST_MAPPING:
        print("\n=== Esecuzione: Test mapping punti piedi (es. OUT13) ===" )
        sample_tracker_points = [[1848, 980], [1828, 1618]]
        try:
            result_points = mapper.map_unrectified_points_into_2d_real_world_plane("out13", sample_tracker_points)
            for orig, mapped in zip(sample_tracker_points, result_points):
                print(f"Immagine {orig} ---> Piano Campo {mapped}")
        except Exception as e:
            print(f"Errore durante il mapping: {e}")