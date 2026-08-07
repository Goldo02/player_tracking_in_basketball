import os
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import webbrowser

def debug_top_down_view_plotly(file_path: str, output_html: str = "debug_top_down.html"):
    if not os.path.exists(file_path):
        print(f"❌ File non trovato: {file_path}")
        print("Assicurati di aver eseguito prima la pipeline di valutazione per generare il file.")
        return

    # 1. Lettura del file riga per riga
    frames_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 11:
                continue
            
            frame_idx = int(parts[0])
            track_id = int(parts[1])
            # Colonne 9 e 10 sono X e Y 3D nel formato a 11 colonne (indici 8 e 9 in Python)
            x_3d = float(parts[8])
            y_3d = float(parts[9])
            
            if frame_idx not in frames_data:
                frames_data[frame_idx] = {}
            
            frames_data[frame_idx][track_id] = (x_3d, y_3d)

    if not frames_data:
        print("⚠️ Nessun dato valido trovato nel file.")
        return

    sorted_frames = sorted(frames_data.keys())
    print(f"🎬 Creazione animazione Plotly dall'alto per {len(sorted_frames)} fotogrammi...")

    # 2. Creazione delle forme fisse del campo da basket (Background + Linee + Aree)
    court_shapes = [
        # Sfondo del campo
        dict(
            type="rect",
            x0=-14.0, y0=-7.5, x1=14.0, y1=7.5,
            fillcolor="rgb(210, 150, 90)", line=dict(color="white", width=2),
            layer="below"
        ),
        # Linea di metà campo
        dict(type="line", x0=0, y0=-7.5, x1=0, y1=7.5, line=dict(color="white", width=2)),
        # Cerchio di metà campo
        dict(type="circle", x0=-1.8, y0=-1.8, x1=1.8, y1=1.8, line=dict(color="white", width=2)),
        # Area dei tre secondi (destra)
        dict(type="rect", x0=14.0 - 5.8, y0=-2.45, x1=14.0, y1=2.45, line=dict(color="white", width=2)),
        # Area dei tre secondi (sinistra)
        dict(type="rect", x0=-14.0, y0=-2.45, x1=-14.0 + 5.8, y1=2.45, line=dict(color="white", width=2))
    ]

    # Palette di colori fissa per i track ID
    np.random.seed(42)
    color_palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#393b79", "#525252", "#637939", "#8c6d31", "#843c39"
    ]

    # 3. Traccia iniziale (primo frame)
    first_frame = sorted_frames[0]
    init_track_dict = frames_data[first_frame]

    init_x, init_y, init_text, init_colors = [], [], [], []
    for track_id, (x_3d, y_3d) in init_track_dict.items():
        if x_3d == -1.0 and y_3d == -1.0:
            continue
        init_x.append(x_3d)
        init_y.append(y_3d)
        init_text.append(f"ID: {track_id}")
        init_colors.append(color_palette[track_id % len(color_palette)])

    fig = go.Figure(
        data=[
            go.Scatter(
                x=init_x, y=init_y,
                mode='markers+text',
                marker=dict(size=14, color=init_colors, symbol='circle', line=dict(color='black', width=1)),
                text=[f"ID {t}" for t in init_track_dict.keys()],
                textposition="top center",
                hoverinfo='text',
                name='Giocatori'
            )
        ]
    )

    # 4. Generazione dei Frame temporali preservando le shape del campo e aggiornando il contatore del frame
    frames = []
    for frame_idx in sorted_frames:
        track_dict = frames_data[frame_idx]
        f_x, f_y, f_text, f_colors = [], [], [], []
        
        # Copiamo le forme fisse del campo in questo frame
        frame_shapes = list(court_shapes)

        for track_id, (x_3d, y_3d) in track_dict.items():
            if x_3d == -1.0 and y_3d == -1.0:
                continue

            f_x.append(x_3d)
            f_y.append(y_3d)
            f_text.append(f"Frame: {frame_idx} | ID: {track_id} | X: {x_3d:.2f}, Y: {y_3d:.2f}")
            c = color_palette[track_id % len(color_palette)]
            f_colors.append(c)

            # Aggiunge la bounding box del giocatore sopra le forme del campo
            frame_shapes.append(
                dict(
                    type="rect",
                    x0=x_3d - 0.35, y0=y_3d - 0.35,
                    x1=x_3d + 0.35, y1=y_3d + 0.35,
                    line=dict(color=c, width=1.5),
                    fillcolor=c,
                    opacity=0.35
                )
            )

        # Annotazione dinamica per mostrare il numero del frame corrente nell'animazione
        frame_layout = dict(
            shapes=frame_shapes,
            annotations=[
                dict(
                    text=f"<b>Frame: {frame_idx}</b>",
                    x=0.02, y=0.95,
                    xref="paper", yref="paper",
                    showarrow=False,
                    font=dict(size=18, color="white"),
                    bgcolor="rgba(0, 0, 0, 0.6)",
                    bordercolor="white",
                    borderwidth=1,
                    borderpad=4
                )
            ]
        )

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=f_x, y=f_y,
                        mode='markers+text',
                        marker=dict(size=14, color=f_colors, symbol='circle', line=dict(color='black', width=1)),
                        text=[f"ID {t}" for t in track_dict.keys()],
                        textposition="top center",
                        hovertext=f_text,
                        hoverinfo='text'
                    )
                ],
                layout=frame_layout,
                name=f"frame_{frame_idx}"
            )
        )

    fig.frames = frames

    # 5. Configurazione del Layout generale inserendo le shape fisse del campo e il frame iniziale
    fig.update_layout(
        title="Simulazione Top-Down 2D (Plotly) - Predictions",
        shapes=court_shapes,  # Il campo rimane fisso nel layout principale
        annotations=[
            dict(
                text=f"<b>Frame: {first_frame}</b>",
                x=0.02, y=0.95,
                xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=18, color="white"),
                bgcolor="rgba(0, 0, 0, 0.6)",
                bordercolor="white",
                borderwidth=1,
                borderpad=4
            )
        ],
        updatemenus=[
            dict(
                type="buttons", direction="left", x=0.1, y=1.15, showactive=False,
                buttons=[
                    dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=100, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                    dict(label="⏸ Pausa", method="animate", args=[[[None]], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
                ]
            )
        ],
        xaxis=dict(
            range=[-16, 16], 
            title="Asse X Campo (Metri)", 
            gridcolor="gray"
        ),
        yaxis=dict(
            range=[-9, 9], 
            title="Asse Y Campo (Metri)", 
            gridcolor="gray", 
            scaleanchor="x", 
            scaleratio=1
        ),
        plot_bgcolor="rgb(30, 30, 30)",
        paper_bgcolor="rgb(15, 15, 15)",
        width=1400, 
        height=800,
        font=dict(color="white")
    )

    abs_output = os.path.abspath(output_html)
    pyo.plot(fig, filename=abs_output, auto_play=False, auto_open=False)
    print(f"📊 Grafico Plotly corretto salvato in: {abs_output}")
    
    webbrowser.open('file://' + abs_output)

if __name__ == "__main__":
    # file_input = "./person_evaluation_data/eval_data_tracking_02/gt/out.txt"
    file_input = "./person_evaluation_data/eval_data_tracking_02/predictions/baseline_bytetrack/data/out.txt"
    debug_top_down_view_plotly(file_input)