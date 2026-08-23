import os
import re
import glob
import argparse

def create_mot_gt_from_yolo_no_ball(labels_dir: str, output_base_dir: str, img_width: int = 3840, img_height: int = 2160):
    """
    Scansiona la cartella delle label YOLO di Roboflow.
    Il primo elemento è il Class ID: se è 0 (palla) viene ignorato, 
    se è >= 1 viene tenuto come giocatore.
    Crea inoltre il file seqinfo.ini richiesto da TrackEval.
    """
    pattern = re.compile(r"(out\d+)_frame_(\d+)_png")
    video_groups = {}
    
    yolo_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    print(f"Trovati {len(yolo_files)} file .txt nella cartella delle label.")
    
    for file_path in yolo_files:
        filename = os.path.basename(file_path)
        match = pattern.search(filename)
        
        if match:
            video_name = match.group(1)   
            frame_num = int(match.group(2)) 
            
            if video_name not in video_groups:
                video_groups[video_name] = {}
                
            video_groups[video_name][frame_num] = file_path

    total_players_saved = 0
    total_balls_ignored = 0

    for video_name, frames in video_groups.items():
        print(f"\nElaborazione video: {video_name} ({len(frames)} frame trovati)")
        
        # Directory di output per il ground truth di questa vista
        video_gt_base = os.path.join(output_base_dir, "gt", video_name)
        gt_output_dir = os.path.join(video_gt_base, "gt")
        os.makedirs(gt_output_dir, exist_ok=True)
        gt_output_file = os.path.join(gt_output_dir, "gt.txt")
        
        sorted_frames = sorted(frames.keys())
        seq_length = len(sorted_frames)
        video_players = 0
        video_balls = 0
        
        with open(gt_output_file, "w") as out_file:
            for index, frame_num in enumerate(sorted_frames):
                mot_frame_id = index + 1 
                yolo_file_path = frames[frame_num]
                
                with open(yolo_file_path, "r") as f:
                    lines = f.readlines()
                    
                for line in lines:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    
                    class_id = int(parts[0])
                    
                    if class_id == 0:  # Classe 0 = Palla
                        video_balls += 1
                        continue       # Salta la riga
                    
                    video_players += 1
                    track_id = class_id 
                    
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    w_norm = float(parts[3])
                    h_norm = float(parts[4])
                    
                    w = w_norm * img_width
                    h = h_norm * img_height
                    x_top_left = (x_center * img_width) - (w / 2)
                    y_top_left = (y_center * img_height) - (h / 2)
                    
                    conf = 1          
                    mot_class_id = 1      
                    visibility = 1    
                    
                    out_file.write(f"{mot_frame_id},{track_id},{x_top_left:.2f},{y_top_left:.2f},"
                                   f"{w:.2f},{h:.2f},{conf},{mot_class_id},{visibility}\n")
                    
        # --- Generazione automatica del file seqinfo.ini ---
        seqinfo_path = os.path.join(video_gt_base, "seqinfo.ini")
        seqinfo_content = f"""[Sequence]
name={video_name}
imDir=img1
frameRate=25
seqLength={seq_length}
imWidth={img_width}
imHeight={img_height}
imExt=.jpg
"""
        with open(seqinfo_path, "w") as seq_file:
            seq_file.write(seqinfo_content)

        print(f"-> Creato GT: {gt_output_file}")
        print(f"-> Creato SeqInfo: {seqinfo_path} (Lunghezza sequenza: {seq_length} frame)")
        print(f"   Giocatori salvati: {video_players} | Palle ignorate: {video_balls}")
        
        total_players_saved += video_players
        total_balls_ignored += video_balls

    print(f"\n=== CONVERSIONE COMPLETATA PER QUESTA CARTELLA ===")
    print(f"Totale Bounding Box Giocatori (GT): {total_players_saved}")
    print(f"Totale Bounding Box Palle escluse:  {total_balls_ignored}")

def parse_args():
    parser = argparse.ArgumentParser(description="Convert YOLO bounding boxes to MOT Ground Truth format.")
    parser.add_argument(
        "--tracking", 
        type=str, 
        default=None, 
        help="Specify a single tracking folder name to process (e.g., tracking_02). If omitted, processes all tracking folders."
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    DATASET_ROOT = "../../dataset"
    BASE_OUTPUT_DIR = "./person_evaluation_data"
    
    VIDEO_WIDTH = 3840  
    VIDEO_HEIGHT = 2160
    
    if args.tracking:
        target_path = os.path.join(DATASET_ROOT, args.tracking)
        if not os.path.isdir(target_path) or not os.path.isdir(os.path.join(target_path, "labels")):
            raise ValueError(f"La cartella di tracking specificata '{args.tracking}' non esiste o non contiene una sottocartella 'labels'.")
        tracking_dirs = [target_path]
    else:
        tracking_pattern = os.path.join(DATASET_ROOT, "tracking_*")
        tracking_dirs = [d for d in glob.glob(tracking_pattern) if os.path.isdir(os.path.join(d, "labels"))]
    
    if not tracking_dirs:
        print(f"Nessuna cartella di tracking valida trovata.")
    else:
        print(f"Trovate {len(tracking_dirs)} cartelle di tracking da elaborare.")
        
        for tracking_path in tracking_dirs:
            tracking_name = os.path.basename(tracking_path)
            labels_folder = os.path.join(tracking_path, "labels")
            output_eval_data = os.path.join(BASE_OUTPUT_DIR, f"eval_data_{tracking_name}")
            
            print(f"\n--------------------------------------------------")
            print(f"Avvio elaborazione per: {tracking_name}")
            print(f"Cartella label: {labels_folder}")
            print(f"Cartella output: {output_eval_data}")
            print(f"--------------------------------------------------")
            
            create_mot_gt_from_yolo_no_ball(
                labels_dir=labels_folder,
                output_base_dir=output_eval_data,
                img_width=VIDEO_WIDTH,
                img_height=VIDEO_HEIGHT
            )
            
        print(f"\n=== ELABORAZIONE COMPLETATA CON SUCCESSO ===")