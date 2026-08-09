import os
import re
import glob

def create_mot_gt_from_yolo_no_ball(labels_dir: str, output_base_dir: str, img_width: int = 3840, img_height: int = 2160):
    """
    Scansiona la cartella delle label YOLO di Roboflow.
    Il primo elemento è il Class ID: se è 0 (palla) viene ignorato, 
    se è >= 1 viene tenuto come giocatore.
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
        
        gt_output_dir = os.path.join(output_base_dir, "gt", video_name, "gt")
        os.makedirs(gt_output_dir, exist_ok=True)
        gt_output_file = os.path.join(gt_output_dir, "gt.txt")
        
        sorted_frames = sorted(frames.keys())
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
                    
                    # Il primo elemento è la classe!
                    class_id = int(parts[0])
                    
                    if class_id == 0:  # Classe 0 = Palla
                        video_balls += 1
                        continue       # Salta la riga
                    
                    # Se arriviamo qui, class_id >= 1 (Giocatori/Arbitri)
                    video_players += 1
                    
                    # Usiamo momentaneamente il class_id come track_id per non rompere il formato MOT
                    track_id = class_id 
                    
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    w_norm = float(parts[3])
                    h_norm = float(parts[4])
                    
                    # Conversione in Pixel Assoluti (Top-Left)
                    w = w_norm * img_width
                    h = h_norm * img_height
                    x_top_left = (x_center * img_width) - (w / 2)
                    y_top_left = (y_center * img_height) - (h / 2)
                    
                    conf = 1          
                    mot_class_id = 1      
                    visibility = 1    
                    
                    out_file.write(f"{mot_frame_id},{track_id},{x_top_left:.2f},{y_top_left:.2f},"
                                   f"{w:.2f},{h:.2f},{conf},{mot_class_id},{visibility}\n")
                    
        print(f"-> Creato: {gt_output_file}")
        print(f"   Giocatori salvati: {video_players} | Palle ignorate: {video_balls}")
        total_players_saved += video_players
        total_balls_ignored += video_balls

    print(f"\n=== CONVERSIONE COMPLETATA ===")
    print(f"Totale Bounding Box Giocatori (GT): {total_players_saved}")
    print(f"Totale Bounding Box Palle escluse:  {total_balls_ignored}")

if __name__ == "__main__":
    LABELS_FOLDER = "../../dataset/tracking_04/labels"
    OUTPUT_EVAL_DATA = "./person_evaluation_data"
    
    VIDEO_WIDTH = 3840  
    VIDEO_HEIGHT = 2160
    
    create_mot_gt_from_yolo_no_ball(
        labels_dir=LABELS_FOLDER,
        output_base_dir=OUTPUT_EVAL_DATA,
        img_width=VIDEO_WIDTH,
        img_height=VIDEO_HEIGHT
    )