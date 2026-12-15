# Architektur

APEX besteht aus drei Teilen, die gleichzeitig laufen und über Dateien und UDP miteinander reden:

1. **Im Spiel (Lua):** `src/apex.lua` läuft als BeamNG-Erweiterung in jedem Frame. Hier wird gefahren: Merkmale
   berechnen, das Netz rechnen, Regeln anwenden, Versuche starten und beenden, Fahrten protokollieren, die
   Kamera für APEX Vision rendern und die Fenster (Overlay, Gehirn) zeichnen.
2. **Training (Python, Tesla P100):** `src/dauertrain.py` lernt ohne Pause aus allen Fahrten (TD3+BC) und führt die
   Generationen (Champion gegen Herausforderer). `src/vision/train.py` trainiert das Kamera-Netz.
3. **Kamera-Fahrer und Wächter (Python):** `src/vision/drive.py` holt die Kamerabilder, lässt das Kamera-Netz rechnen,
   schickt Steuerbefehle zurück und speichert Lernbilder. `src/watch.py` und `tools/vision_watch.py` passen auf, dass
   über Nacht alles läuft, und reparieren, was abstürzt.

## Überblick

```mermaid
flowchart LR
    subgraph Spiel["BeamNG.drive (RTX 2060)"]
        L["apex.lua<br/>Merkmale, Netz, Regeln,<br/>Versuche, Overlay"]
        K["Render-View<br/>„apexKamera“"]
        MCP["MCP-Server<br/>127.0.0.1:29292"]
    end

    subgraph Dateien["Spiel-Ordner …/current/apex/"]
        RUNS["runs/run_*.csv<br/>(10 Hz Protokoll)"]
        JSON["apex_vNNN.json<br/>(Netz-Gewichte)"]
        CTRL["current.txt, assist.txt,<br/>maxkmh.txt, gen.txt,<br/>autopilot.txt, level.txt"]
        TS["train_status.json"]
    end

    subgraph P100["Python auf der Tesla P100"]
        DT["dauertrain.py<br/>TD3+BC + Generationen"]
        VT["vision/train.py<br/>Kamera-Netz"]
    end

    subgraph Vision["Python: APEX Vision"]
        VD["vision/drive.py<br/>Aufnahme, Netz, Phasen"]
        EP[("vision/episodes/<br/>Bilder + Labels")]
        VM[("vision/models/<br/>student_latest.pt")]
    end

    W["watch.py<br/>Spiel-Wächter"]
    VW["vision_watch.py<br/>Bericht + Selbstheilung"]

    L -->|schreibt| RUNS
    RUNS -->|liest| DT
    DT -->|exportiert| JSON
    DT -->|schreibt| CTRL
    DT --> TS
    JSON -->|lädt nächster Versuch| L
    CTRL --> L
    L <-->|"UDP 47801 ⇄ 47802<br/>Telemetrie / Steuerung"| VD
    K -->|"Fensterbild (XComposite)"| VD
    VD --> EP
    EP --> VT
    VT --> VM
    VM --> VD
    W -->|"run_lua über tools/bmcp.py"| MCP
    VW -.->|prüft und startet neu| DT & VT & VD & W
```

## Komponenten im Einzelnen

| Komponente | Datei | Läuft wo | Aufgabe |
|---|---|---|---|
| APEX im Spiel | `src/apex.lua` | BeamNG, GE-Lua, jeder Frame | Fahren, Protokoll, Kamera, Overlay, Gehirn-Fenster |
| Fahrtenschreiber | `src/hermesRec.lua` | BeamNG | Menschliche Fahrten mit 50 Hz aufnehmen (Grundlage für Imitation Learning) |
| Regel-Fahrer | `src/hermesDriver.lua` | BeamNG | Älterer regelbasierter Fahrer (Route, Tempo-Plan, Pure Pursuit), heute nur noch Referenz |
| Kamerafahrten | `src/hermesCine.lua` | BeamNG | Kamerafahrten um das Auto für Videos/Replays |
| Aufbereitung | `src/prep.py` | CPU | Aufnahmen + Navgraph → `data/dataset.npz` |
| Imitation Learning | `src/train.py` | P100 | Erstes Netz aus den menschlichen Fahrten |
| Selbsttraining (Logik) | `src/selftrain.py` | – | Netz-Definition, Export, Protokoll lesen, Punkte, Generationen, Lehrplan |
| Dauer-Trainer | `src/dauertrain.py` | P100 | TD3+BC ohne Pause, nutzt die Generationen-Logik aus `selftrain.py` |
| Spiel-Wächter | `src/watch.py` | CPU | Alle 30 s: Spiel und APEX prüfen, bei Bedarf APEX oder BeamNG neu starten |
| Kamera-Fahrer | `src/vision/drive.py` | P100 (Inferenz) | Bild holen, Kamera-Netz rechnen, Phasen und Prüfungen, Lernbilder speichern |
| Kamera-Trainer | `src/vision/train.py` | P100 | Kamera-Netz aus allen gespeicherten Bildern trainieren |
| Vision-Wächter | `tools/vision_watch.py` | CPU | Bericht alle 20 min, tote Prozesse neu starten |
| Stream-Text | `src/stream_text.py` | CPU | Status alle 2 s nach `logs/stream.txt` (Textquelle für OBS) |
| Morgenbericht | `src/bericht.py` | CPU | Auswertung der Logs mit Diagrammen |
| MCP-Helfer | `tools/bmcp.py` | CPU | Spricht mit dem MCP-Server im Spiel (`run_lua`, `load_extension`, …) |

## Datenflüsse

### Sensor-APEX: Fahren → Lernen → Fahren

1. `apex.lua` protokolliert jeden Versuch mit 10 Hz in `apex/runs/run_<Datum>.csv` (eine `S`-Zeile je Moment mit
   Merkmalen und ausgeführter Aktion, eine `END`-Zeile je Versuch mit Grund und Strecke).
2. `dauertrain.py` liest diese Dateien laufend (inkrementell, nur neue Zeilen) und baut daraus alle 5 Minuten den
   Replay-Speicher neu auf.
3. Nach jedem fertigen Versuch rechnet `selftrain.gen_cycle()` die Generationen weiter. Ist ein Herausforderer
   fällig, speichert der Dauer-Trainer seinen aktuellen Stand als `apex_vNNN.pt`, exportiert ihn als JSON in den
   Spiel-Ordner und schreibt den Namen nach `apex/current.txt`.
4. `apex.lua` prüft vor jedem neuen Versuch `current.txt`, `assist.txt` (Stützräder) und `maxkmh.txt` (Tempostufe)
   und lädt bei Bedarf das neue Netz.

### APEX Vision

1. `apex.lua` rendert eine zweite Kamera (`apexKamera`) und zeigt sie in einem eigenen Fenster. Über UDP schickt es
   `K`-Pakete mit dem Bildschirm-Rechteck dieses Fensters sowie `T`-Pakete mit Telemetrie und den Vorgaben des
   Fahrlehrers.
2. `vision/drive.py` schneidet genau dieses Rechteck per XComposite/XRender aus dem Spielfenster (auf der GPU,
   ohne Screenshot), rechnet das Kamera-Netz und schickt `A`-Pakete (Lenkung, Gas, Bremse, …) zurück.
3. Jedes Bild wird mit dem Label des Fahrlehrers gespeichert. `vision/train.py` lernt daraus und legt alle 90 s ein
   neues `student_latest.pt` ab, das der Fahrer automatisch übernimmt.

Details stehen in [vision.md](vision.md).

## Ports, Dateien, Prozesse

| Was | Wert |
|---|---|
| MCP-Server im Spiel | `http://127.0.0.1:29292/mcp` (von `tools/bmcp.py` benutzt) |
| UDP Spiel → Python | Port `47801` ist der Socket in `apex.lua`, Python sendet dorthin |
| UDP Python → Spiel | Port `47802` ist der Socket von `vision/drive.py` |
| Spiel-Ordner | `~/.local/share/BeamNG/BeamNG.drive/current/apex/` |
| Lua-Erweiterung im Spiel | `~/.local/share/BeamNG/BeamNG.drive/current/lua/ge/extensions/apex.lua` |
| Netze | `models/apex_vNNN.pt` (PyTorch), `models/champions/` (alle Champions), JSON im Spiel-Ordner |
| Trainer-Zustand | `models/selftrain_state.json`, `models/critic.pt` (Kritiker überlebt Neustarts) |
| Vision-Daten | `vision/episodes/`, `vision/models/`, `vision/state.json`, `vision/exam.json` (nicht im Repo) |
| Logs | `logs/selftrain.log`, `logs/watch.log`, `logs/vision.log`, `logs/vision_watch.log`, `logs/stream.txt` |

### Steuerdateien im Spiel-Ordner

| Datei | Geschrieben von | Bedeutung |
|---|---|---|
| `current.txt` | `selftrain.py` | Name des Netzes, das als Nächstes fährt |
| `champion.txt` | `selftrain.save_state` | Aktueller Champion; `apex.test()`/`apex.mensch()` lesen ihn bevorzugt, sonst `current.txt` |
| `assist.txt` | `selftrain.curriculum` | Anteil der „Stützräder“ (Spurhalte-Regel lenkt mit), 0,15 … 0,6 |
| `maxkmh.txt` | `selftrain.curriculum` | Tempostufe des Lehrplans |
| `gen.txt` | `selftrain.gen_cycle` | Nummer der Generation (neue Startpunkte je Generation) |
| `timescale.txt` | von Hand | Zeitraffer im Training |
| `autopilot.txt` | `apex.start` / `apex.stop` | `an` = Training läuft, Wächter darf neu starten; `aus` = Finger weg |
| `level.txt` | `apex.start` | Zuletzt benutzte Map (lädt der Wächter nach einem Absturz) |
| `vision.txt` | von Hand | `aus` / `zuschauen` / `an` – `watch.py` stellt danach nach einem Neustart den Vision-Modus wieder her (fehlt die Datei, startet er APEX ohne Vision) |
| `hotspots.csv` | `apex.lua` | Unfallorte (für schwierige Startpunkte) |
| `train_status.json` | `dauertrain.py` | Status für Overlay und Stream-Text |

## Hardware-Aufteilung

| Gerät | Aufgabe |
|---|---|
| RTX 2060 (6 GB) | Spiel inklusive zweiter Kamera |
| Tesla P100 (16 GB, `cuda:1`) | TD3+BC-Trainer, Kamera-Trainer, Inferenz des Kamera-Netzes |
| CPU (i5-12400) | Spiel-Physik, Lua-Netz (~0,5–2 ms je Frame), Protokolle lesen |

Beide Trainer setzen sich selbst auf `nice 10` und der Kamera-Trainer bremst sich auf höchstens 6 Lernschritte pro
Sekunde (`APEX_VISION_MAX_RATE`), damit Spiel-Physik und TD3-Trainer genug Rechenzeit behalten.
