# Player Tracking in Basketball

Questo README spiega i concetti principali usati in `team_2d_tracking_yolo.py`.
Lo script realizza un sistema di tracking 2D dei giocatori di basket usando:

- YOLOv8 per rilevare i giocatori nel frame.
- Segmentazione per ottenere la sagoma del giocatore, quando disponibile.
- ByteTrack o BoT-SORT per mantenere un ID temporaneo tra frame consecutivi.
- Un gestore di slot fissi da 1 a 12 per trasformare gli ID del tracker in ID stabili.
- Istogrammi colore HSV e feature di appearance per ridurre gli scambi di identita.
- OpenCV per disegnare overlay, maschere, bounding box, ID e traiettorie.
- Una ROI del campo per ignorare persone fuori dall'area di gioco.

## Obiettivo dello script

Il problema non e solo "trovare i giocatori" in ogni frame. Lo script prova a
rispondere a una domanda piu difficile:

> Questo giocatore nel frame corrente e lo stesso giocatore visto nei frame precedenti?

Per farlo combina detection, tracking, memoria storica e confronto visivo.

Il risultato finale e un video annotato in cui ogni giocatore rilevato ha:

- una bounding box;
- una maschera di segmentazione, se il modello la fornisce;
- un ID stabile tra 1 e 12;
- una traiettoria disegnata nel tempo;
- informazioni di debug come colore dominante e costo di assegnazione.

## Pipeline generale

Il flusso logico e questo:

1. Il programma sceglie una vista (`frontal`, `left`, `right`) e carica la sua configurazione.
2. Apre il video corrispondente alla vista.
3. Costruisce una maschera ROI, cioe la zona del campo in cui cercare giocatori.
4. Per ogni frame chiama `YoloPlayerTracker.detect()`.
5. YOLO produce bounding box, classi, maschere e ID nativi del tracker.
6. Lo script filtra solo la classe persona e solo i soggetti dentro la ROI.
7. Per ogni detection crea un `DetectionCandidate`.
8. Il `FixedSlotManager` assegna ogni candidato a uno slot stabile 1-12.
9. `draw_overlay()` disegna box, maschere, ID e traiettorie.
10. Il frame annotato viene scritto nel video di output.

## Detection, tracking e identity management

Nel codice ci sono tre livelli diversi di identita:

### 1. Detection

La detection risponde alla domanda:

> Dove sono i giocatori in questo singolo frame?

YOLO restituisce bounding box del tipo:

```text
[x1, y1, x2, y2]
```

dove:

- `x1, y1` sono l'angolo in alto a sinistra;
- `x2, y2` sono l'angolo in basso a destra.

Se il modello e segmentativo, restituisce anche una maschera binaria del giocatore.

### 2. Tracker nativo

ByteTrack o BoT-SORT rispondono alla domanda:

> Questa detection sembra continuare una traccia gia vista nei frame precedenti?

Il tracker di Ultralytics assegna un ID nativo, chiamato nel codice `native_track_id`.
Questo ID e utile, ma puo non essere stabile per tutta la partita: in caso di occlusioni,
incroci o uscite temporanee dall'inquadratura, il tracker puo cambiare ID.

### 3. Slot fisso 1-12

Il `FixedSlotManager` aggiunge un livello sopra il tracker nativo:

> Anche se ByteTrack cambia ID, posso mantenere un'identita piu stabile tra 1 e 12?

Per questo esistono gli slot:

```text
slot 1, slot 2, ..., slot 12
```

Ogni slot rappresenta un giocatore reale stimato. Lo script conserva una mappatura:

```text
native_track_id -> slot_id
```

In questo modo l'overlay mostra gli ID stabili, non direttamente gli ID prodotti dal tracker.

## Configurazioni principali

### `TrackerConfig`

`TrackerConfig` contiene i parametri che controllano il comportamento del tracking stabile.

I campi piu importanti sono:

- `max_fixed_track_ids`: numero massimo di slot reali. Di default e 12.
- `inactive_recent_frames`: quanti frame uno slot puo restare inattivo prima di essere liberato.
- `spatial_weight`: peso della distanza spaziale nel matching.
- `reid_weight`: peso della somiglianza visiva.
- `color_weight`: peso del confronto colore corrente.
- `historical_color_weight`: peso della memoria colore storica.
- `use_color_identity_fix`: abilita la correzione degli scambi di identita tramite colore.
- `max_assignment_cost`: costo massimo accettabile per assegnare un candidato a uno slot.
- `histogram_bins`: numero di bin usati negli istogrammi HSV.

Questi pesi servono per calcolare quanto un candidato assomiglia a uno slot gia noto.
Piu il costo e basso, piu l'assegnazione e considerata plausibile.

## Stato persistente dei giocatori

### `SlotState`

`SlotState` rappresenta la memoria di uno slot stabile.

Conserva informazioni come:

- `slot_id`: ID fisso tra 1 e 12.
- `native_track_id`: ID attuale dato da ByteTrack o BoT-SORT.
- `last_seen_frame`: ultimo frame in cui lo slot e stato visto.
- `last_center`: centro dell'ultima bounding box.
- `last_bbox`: ultima bounding box.
- `last_embedding`: descrittore visivo dell'aspetto.
- `last_color_histogram`: istogramma colore piu recente.
- `last_lower_color_histogram`: istogramma colore della parte inferiore della sagoma.
- `last_color_name`: colore dominante stimato.
- `last_assignment_cost`: costo dell'ultima assegnazione.
- `color_history`: memoria degli istogrammi colore.
- `lower_color_history`: memoria degli istogrammi della meta inferiore.
- `history`: lista degli ultimi centri, usata per disegnare la traiettoria.

Il metodo `age(frame_idx)` misura da quanti frame lo slot non viene aggiornato.
Il metodo `status(...)` classifica lo slot come:

- `free`: libero;
- `active`: visto nel frame corrente;
- `inactive_recent`: non visto ora, ma ancora recuperabile;
- `inactive_expired`: troppo vecchio, quindi liberabile.

### `DetectionCandidate`

`DetectionCandidate` e una detection arricchita con informazioni utili per il matching.

Contiene:

- ID nativo del tracker;
- bounding box;
- centro;
- embedding di appearance;
- istogramma colore;
- istogramma colore della meta inferiore;
- nome del colore dominante.

Questa classe e il "pacchetto dati" che il `FixedSlotManager` usa per decidere a quale slot assegnare la detection.

## ROI: Region Of Interest

La ROI e una maschera che definisce la zona valida del campo.

Serve per evitare di tracciare:

- pubblico;
- staff;
- persone a bordo campo;
- detection spurie fuori dal parquet.

Nel codice la ROI viene costruita con:

```python
roi_mask = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(roi_mask, [roi_np], 255)
```

Poi, per ogni bounding box, viene controllato soprattutto il punto del piede:

```text
foot_x = centro x della bbox
foot_y = y2 della bbox
```

Il piede e piu affidabile del centro per capire se una persona e davvero dentro il campo,
perche rappresenta meglio il punto di contatto con il parquet.

## Maschere e sagome

Quando `show_masks` e attivo, lo script usa le maschere di segmentazione di YOLO.
La maschera isola i pixel del giocatore rispetto allo sfondo.

Questo e importante perche il colore della maglia o dei pantaloncini deve essere calcolato
sul giocatore, non sul rettangolo intero della bounding box. Una bounding box contiene spesso
anche parquet, linee del campo, altri giocatori o sfondo.

### `_prepare_silhouette_crop()`

Questa funzione prepara il ritaglio della sagoma:

1. Limita la bounding box ai bordi del frame.
2. Estrae il crop dell'immagine.
3. Estrae il crop della maschera.
4. Converte la maschera in formato binario.
5. Taglia via la parte bassa della sagoma dopo il 70% dell'altezza.

Il taglio serve a evitare rumore visivo su scarpe, parquet o punti poco stabili.

## Istogrammi colore HSV

Lo script usa lo spazio colore HSV invece del classico BGR/RGB.

HSV separa:

- `H` hue: tonalita, cioe il tipo di colore;
- `S` saturation: saturazione, cioe quanto il colore e intenso;
- `V` value: luminosita.

Questo e utile perche il colore percepito di una maglia cambia con luci e ombre.
HSV rende piu semplice ragionare su "rosso", "bianco" o "scuro".

### `compute_silhouette_color_histogram()`

Calcola un istogramma HSV sulla sagoma del giocatore.

In pratica:

1. prende solo i pixel della sagoma;
2. converte il crop in HSV;
3. calcola un istogramma separato per H, S e V;
4. concatena i tre istogrammi;
5. normalizza il vettore.

La normalizzazione rende confrontabili giocatori di dimensioni diverse nel frame.

### `compute_lower_silhouette_color_histogram()`

Fa lo stesso lavoro, ma solo sulla meta inferiore della sagoma.

Questo puo essere utile perche:

- pantaloncini e divise hanno colori discriminanti;
- la parte alta puo essere coperta da braccia, contatti o occlusioni;
- in certe viste la parte inferiore e piu stabile per distinguere squadre o arbitro.

### Distanza di Bhattacharyya

Per confrontare due istogrammi il codice usa:

```python
cv2.HISTCMP_BHATTACHARYYA
```

La distanza di Bhattacharyya misura quanto due distribuzioni sono simili.
In questo contesto:

- valore vicino a `0`: istogrammi molto simili;
- valore piu alto: colori piu diversi.

## Colore dominante

### `classify_silhouette_dominant_color()`

Questa funzione stima un'etichetta semplice per il colore dominante:

- `Arbitro`;
- `Bianco`;
- `Rosso`.

La logica e euristica:

- se la luminosita media e bassa, classifica come `Arbitro`;
- se saturazione bassa e luminosita alta, classifica come `Bianco`;
- altrimenti guarda il picco dell'istogramma hue;
- hue vicino a rosso produce `Rosso`;
- in caso contrario torna a `Bianco`.

Non e un classificatore allenato: e una regola pratica basata su HSV.
Serve soprattutto come debug e come supporto al controllo degli switch di identita.

## Appearance embedding

### `AppearanceEncoder`

Un embedding e un vettore numerico che descrive l'aspetto visivo di un giocatore.

L'idea e:

> Se due crop hanno embedding simili, probabilmente rappresentano lo stesso giocatore.

La classe `AppearanceEncoder` puo funzionare in due modi.

### Con feature extractor esterno

Se viene passato un vero modello Re-ID, per esempio OSNet, lo script usa quello:

```python
embedding = self.feature_extractor(crop)
```

Questo sarebbe il caso piu forte, perche un modello Re-ID e allenato proprio a riconoscere
la stessa persona in immagini diverse.

### Fallback basato su HSV

Se non viene passato nessun modello, lo script usa un fallback deterministico:

1. ridimensiona il crop a `128x256`;
2. converte in HSV;
3. calcola istogrammi sui canali H, S e V;
4. concatena e normalizza il vettore.

Non e potente come un vero Re-ID, ma e semplice, riproducibile e non richiede un modello aggiuntivo.

## Matching tra candidati e slot

Il cuore del tracking stabile e nella classe `FixedSlotManager`.

### Distanza spaziale

La distanza spaziale confronta il centro corrente del candidato con l'ultimo centro noto dello slot.

Viene normalizzata rispetto alla diagonale del frame:

```text
distanza = distanza_euclidea / diagonale_frame
```

Questo evita che il valore dipenda direttamente dalla risoluzione del video.

### Distanza cosine sugli embedding

La distanza cosine confronta due vettori di appearance.

Nel codice:

- similarita alta significa stesso aspetto;
- distanza bassa significa buon match;
- distanza alta significa match sospetto.

La formula usata concettualmente e:

```text
cosine_distance = 1 - cosine_similarity
```

### Costo colore corrente

Se candidato e slot hanno un istogramma colore recente, vengono confrontati con la distanza di Bhattacharyya.

Questo aiuta a evitare assegnazioni assurde, per esempio un giocatore in rosso assegnato a uno storico molto bianco.

### Costo colore storico

Quando `use_color_identity_fix` e attivo, lo script confronta il candidato non solo con l'ultimo istogramma,
ma con la media della history colore dello slot.

Questo rende la decisione piu stabile:

- un singolo frame puo essere rumoroso;
- la media storica riduce gli errori dovuti a occlusioni o illuminazione;
- la memoria aiuta a recuperare identita dopo piccoli switch.

### Formula del costo finale

La funzione `_slot_cost()` combina tutto:

```text
costo =
  spatial_weight * distanza_spaziale
+ reid_weight * distanza_appearance
+ color_weight * distanza_colore_corrente
+ historical_color_weight * distanza_colore_storica
```

Il risultato e un numero: piu e basso, piu candidato e slot sono compatibili.

## Algoritmo ungherese

Quando ci sono piu candidati nuovi e piu slot liberi, bisogna scegliere la combinazione migliore.

Lo script costruisce una matrice dei costi:

```text
righe   = candidati
colonne = slot liberi
valore  = costo candidato-slot
```

Poi usa:

```python
linear_sum_assignment(cost_matrix)
```

Questa funzione implementa l'algoritmo ungherese.

Serve a trovare l'assegnazione globale con costo minimo, evitando decisioni greedy locali.
Per esempio, non assegna semplicemente ogni candidato al primo slot vicino, ma cerca la combinazione
migliore per tutti i candidati insieme.

## Gestione degli slot

### `_assign_slot()`

Aggiorna uno slot con i dati del candidato:

- collega `native_track_id` e `slot_id`;
- salva ultimo centro e bounding box;
- salva embedding e istogrammi;
- aggiorna le history;
- marca lo slot come attivo nel frame corrente.

Se lo slot cambia `native_track_id`, la traiettoria viene resettata. Questo evita di disegnare
una linea continua tra due persone diverse.

### `_release_slot()`

Libera uno slot quando non e piu affidabile.

Rimuove la mappatura:

```text
native_track_id -> slot_id
slot_id -> native_track_id
```

Lo slot torna disponibile per nuove assegnazioni.

### `update()`

E il metodo principale del `FixedSlotManager`.

Fa tre cose:

1. Mantiene gli slot gia associati se il tracker nativo continua a vederli.
2. Libera gli slot inattivi da troppo tempo.
3. Assegna i nuovi candidati agli slot liberi usando la matrice dei costi.

Alla fine ritorna:

```python
Dict[int, int]
```

cioe:

```text
native_track_id -> slot_id
```

## Correzione degli identity switch

Un identity switch avviene quando due giocatori si scambiano ID.

Esempio:

```text
prima:
slot 3 = giocatore A
slot 7 = giocatore B

dopo un incrocio:
slot 3 = giocatore B
slot 7 = giocatore A
```

La funzione `_resolve_identity_switches()` prova a correggere questi casi quando
`use_color_identity_fix` e attivo.

La logica e:

1. Calcola quanto ogni candidato assomiglia allo slot assegnato.
2. Calcola quanto assomiglierebbe allo slot dell'altro candidato.
3. Se lo scambio produce un costo colore storico migliore con un margine sufficiente, scambia i payload degli slot.

Questa correzione e basata sulla memoria cromatica, quindi funziona meglio quando le squadre hanno colori distinguibili.

## `YoloPlayerTracker`

`YoloPlayerTracker` estende `YoloPlayerDetector` definito in `team_detection_yolo.py`.

Il detector base sa gia:

- caricare YOLO;
- eseguire detection;
- filtrare per classe persona;
- applicare la ROI;
- restituire box e maschere.

`YoloPlayerTracker` aggiunge:

- tracking con `model.track()`;
- scelta tra `bytetrack` e `botsort`;
- estrazione degli ID nativi;
- creazione dei `DetectionCandidate`;
- assegnazione agli slot fissi;
- history delle traiettorie.

### `model.track(..., persist=True)`

La chiamata importante e:

```python
results = self.model.track(
    frame,
    persist=True,
    tracker=tracker_file,
    conf=self.conf_threshold,
    imgsz=self.imgsz,
    iou=self.iou_threshold,
)
```

`persist=True` dice a Ultralytics di mantenere lo stato del tracker tra un frame e il successivo.
Senza questa opzione il tracking non avrebbe memoria temporale.

## Overlay grafico

### `draw_overlay()`

Questa funzione costruisce il frame finale annotato.

Prima richiama `base_draw_overlay()` dal file `team_detection_yolo.py`, che disegna:

- ROI;
- maschere;
- bounding box;
- conteggio dei giocatori.

Poi aggiunge elementi specifici del tracking:

- ID stabile dello slot;
- costo di assegnazione;
- colore dominante stimato;
- traiettorie gialle;
- overlay di debug sulla sagoma usata per l'HSV, se abilitato.

### Traiettorie

Ogni slot conserva una `deque` degli ultimi centri.

La traiettoria viene disegnata collegando punti consecutivi:

```python
cv2.line(output, pt1, pt2, (0, 255, 255), thickness=3)
```

Questo rende visibile il movimento recente del giocatore.

## Modalita pre-trained e modello custom

Nel `main()` ci sono due modalita.

### Modello pre-trained

Se usi:

```bash
python team_2d_tracking_yolo.py frontal --pre-trained
```

il codice imposta:

```python
config.yolo_model_path = "yolov8n-seg.pt"
config.show_masks = True
config.person_class_id = 0
```

Qui viene usato il modello YOLOv8n-seg pre-addestrato, dove la classe `person` ha ID `0`.
Le maschere sono disponibili, quindi si possono calcolare istogrammi sulla sagoma.

### Modello custom

Senza `--pre-trained`, il codice usa:

```python
config.yolo_model_path = "best_persons.pt"
config.show_masks = False
config.person_class_id = 1
```

Questa modalita usa un modello custom del progetto. In questo caso le maschere sono disattivate,
quindi il tracking si appoggia meno alla memoria colore della sagoma.

## ByteTrack e BoT-SORT

Lo script permette di scegliere il backend:

```bash
python team_2d_tracking_yolo.py frontal --tracker bytetrack
python team_2d_tracking_yolo.py frontal --tracker botsort
```

### ByteTrack

ByteTrack associa detection tra frame usando anche detection a confidenza piu bassa.
E spesso efficace quando un oggetto viene rilevato con confidenza variabile.

### BoT-SORT

BoT-SORT e un tracker piu ricco, spesso basato anche su informazioni di appearance e movimento.
Nel codice viene selezionato tramite il file YAML standard di Ultralytics.

In entrambi i casi, lo script non mostra direttamente gli ID nativi, ma li rimappa negli slot 1-12.

## Valutazione

Il `main()` prova a importare:

```python
from evaluation_utils import TrackerEvaluator
```

Se disponibile, costruisce un evaluator con un prefisso diverso a seconda della vista:

- `frontal` -> `out13`;
- `left` -> `out4`;
- `right` -> `out2`.

Durante il loop, le bounding box YOLO vengono adattate in oggetti `MockTrack`,
perche l'evaluator si aspetta una struttura simile a quella di un tracker classico.

Alla fine viene chiamato:

```python
evaluator.compute_summary()
```

Se l'import o il caricamento fallisce, la valutazione viene semplicemente disabilitata.

## Comandi utili

Esempi di esecuzione:

```bash
python team_2d_tracking_yolo.py frontal
python team_2d_tracking_yolo.py left
python team_2d_tracking_yolo.py right
```

Con modello pre-addestrato e maschere:

```bash
python team_2d_tracking_yolo.py frontal --pre-trained
```

Con BoT-SORT:

```bash
python team_2d_tracking_yolo.py frontal --tracker botsort
```

Senza finestra OpenCV:

```bash
python team_2d_tracking_yolo.py frontal --no-windows
```

Con soglia di confidenza personalizzata:

```bash
python team_2d_tracking_yolo.py frontal --conf 0.45
```

## Output

Il video di output viene salvato in `tmp_output/`.

Il path base arriva dalla configurazione della vista, ma nel `main()` viene modificato:

```python
config.output_path = config.output_path.replace("yolo_seg_", "yolo_track_")
```

Quindi, per esempio, un output di detection come:

```text
tmp_output/yolo_seg_frontal.mp4
```

diventa:

```text
tmp_output/yolo_track_frontal.mp4
```

## Limiti e aspetti da tenere a mente

- Gli ID 1-12 sono stime, non identita garantite al 100%.
- Se due giocatori hanno colori molto simili, il colore aiuta poco.
- Se il modello non produce maschere, gli istogrammi sulla sagoma non sono disponibili.
- Occlusioni lunghe possono far scadere uno slot e causare una nuova assegnazione.
- La classificazione `Rosso/Bianco/Arbitro` e euristica, non un modello supervisionato.
- I pesi in `TrackerConfig` sono parametri sperimentali: possono richiedere tuning sui video reali.

## Glossario rapido

- **Bounding box**: rettangolo che contiene il giocatore.
- **Maschera**: immagine binaria che isola i pixel del giocatore.
- **ROI**: area del frame considerata valida, di solito il campo.
- **Track ID nativo**: ID prodotto da ByteTrack o BoT-SORT.
- **Slot ID**: ID stabile 1-12 gestito dallo script.
- **Embedding**: vettore numerico che descrive l'aspetto visivo.
- **Istogramma HSV**: descrizione statistica dei colori in hue, saturation e value.
- **Costo di assegnazione**: punteggio che misura quanto candidato e slot sono compatibili.
- **Algoritmo ungherese**: metodo per trovare l'assegnazione globale a costo minimo.
- **Identity switch**: errore in cui due giocatori si scambiano ID.

