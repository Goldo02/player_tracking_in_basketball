from pathlib import Path
import yaml

def convert_classes_to_one(dataset_path: str):
    """
    Scansiona il dataset YOLO e converte tutte le classi diverse da 0 nella classe 1.
    Ottimizzato per la struttura con train, valid, test.
    """
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        # CORRETTO: rimosso 'self' che causava NameError fuori da una classe
        print(f"[ERRORE] Il percorso {dataset_path} non esiste.")
        return

    print(f"[INFO] Avvio conversione nel dataset: {dataset_dir.resolve()}")
    
    # Trova tutti i file .txt ricorsivamente (cerca in train/labels, valid/labels, test/labels)
    txt_files = list(dataset_dir.rglob("*.txt"))
    converted_count = 0

    for txt_file in txt_files:
        # Salta i file di configurazione noti di Roboflow ed eventuali classes.txt
        if txt_file.name in ["classes.txt", "README.dataset.txt", "README.roboflow.txt"]:
            continue

        with open(txt_file, "r") as f:
            lines = f.readlines()

        new_lines = []
        modified = False

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            class_id = parts[0]
            
            # Se la classe non è '0' (Ball), la convertiamo in '1' (Player)
            if class_id != "0":
                parts[0] = "1"
                modified = True
            
            new_lines.append(" ".join(parts) + "\n")

        if modified:
            with open(txt_file, "w") as f:
                f.writelines(new_lines)
            converted_count += 1

    print(f"[OK] Modificati con successo {converted_count} file .txt di annotazione.")

    # Aggiorna il file data.yaml
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        try:
            with open(yaml_path, "r") as f:
                data = yaml.safe_load(f)
            
            # Forziamo la corretta mappatura accademica richiesto dal tuo mapping:
            data["nc"] = 2
            data["names"] = {0: "Ball", 1: "Player"}
            
            # OPZIONALE MA CONSIGLIATO: Sistema i percorsi interni se Roboflow ha usato "valid"
            # YOLO si aspetta la chiave "val", mentre Roboflow spesso esporta la cartella come "valid"
            if "val" not in data and "valid" in data:
                data["val"] = data["valid"]
            
            with open(yaml_path, "w") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            print("[OK] File data.yaml aggiornato con 'nc: 2' -> {0: Ball, 1: Player}.")
        except Exception as e:
            print(f"[AVVISO] Impossibile aggiornare automaticamente data.yaml: {e}")
    else:
        print("[AVVISO] File data.yaml non trovato. Assicurati che sia nella root della cartella del dataset.")

if __name__ == "__main__":
    # Imposta il percorso relativo alla cartella principale del tuo dataset
    PATH_DATASET = "../dataset_player_detection" 
    
    convert_classes_to_one(PATH_DATASET)