# APEX Vision – Fahren nur mit dem Kamerabild

APEX Vision ist ein zweites neuronales Netz, das **nur das Kamerabild** sieht (plus Tacho und Navi-Hinweis), so wie
ein Mensch am Bildschirm. Es kennt weder die Karte noch Abstände oder Fühler. Später soll es damit auch in anderen
Spielen fahren können (zum Beispiel Assetto Corsa), weil es nichts Spiel-Spezifisches braucht.

Gelernt wird von einem **Fahrlehrer**: einer Regel im Spiel, die die Karte kennt und an jeder Stelle weiß, wie man
richtig fährt (Spurmitte, passendes Tempo). An jedem Kamerabild steht, was der Fahrlehrer in diesem Moment getan hätte.

## Überblick

```mermaid
flowchart LR
    subgraph Spiel["BeamNG (apex.lua)"]
        CAM["Render-View „apexKamera“<br/>640×320, feste Haubenkamera"]
        WIN["imgui-Fenster „APEX Kamera“<br/>+ Vordergrund-Ebene"]
        FL["Fahrlehrer<br/>(Spurmitte, Tempo, Schalten)"]
        CTRL["Auto steuern"]
    end
    subgraph Py["Python"]
        GRAB["xcap.py<br/>XComposite + XRender<br/>→ 320×160"]
        DRV["drive.py<br/>Kamera-Netz, Phasen,<br/>Prüfungen"]
        ST[("vision/episodes/<br/>Bilder + Labels")]
        TR["train.py<br/>(P100)"]
        MOD[("student_latest.pt")]
    end
    CAM --> WIN
    WIN -->|Fensterbild| GRAB
    GRAB --> DRV
    FL -->|"T-Pakete: Telemetrie + Labels"| DRV
    WIN -->|"K-Paket: Rechteck"| DRV
    DRV -->|"A-Pakete: Lenkung, Gas …"| CTRL
    DRV -->|Bild + Label| ST
    ST --> TR --> MOD --> DRV
```

## Kamera

- **Eigene Kamera statt Bildschirm:** `apex.lua` legt mit `RenderViewManagerInstance:getOrCreateView("apexKamera")`
  eine zweite Render-View an (640×320, Sichtfeld 65°). So enthält das Bild nie Spiel-Oberfläche, Overlay oder
  Fenster.
- **Fest montiert:** `camPose()` setzt die Kamera in `onPreRender` jedes Frames aus den Referenz-Knoten des
  Fahrzeugs (wie die Onboard-Kamera des Spiels): über der Motorhaube, mittig (`camFwd = −0.14`, `camRight = 0`,
  `camUp = 0.83`). Kein Glätten, kein Wackeln, kein Zoom – jedes Trainingsbild hat dieselbe Perspektive.
- **Anzeige:** Das Bild wird 1:1 im imgui-Fenster „APEX Kamera“ gezeigt (Position mit `apex.camPos(x, y)`) und
  zusätzlich an derselben Stelle in die **Vordergrund-Ebene** gezeichnet. Dadurch kann kein anderes Fenster das
  Trainingsbild verdecken.
- **K-Paket:** Das Spiel meldet per UDP das genaue Bildschirm-Rechteck dieses Bildes (`K|x,y,w,h`). Nur das wird
  aufgenommen.
- **Kosten:** Größere Render-Views kosten viel Spiel-Leistung (gemessen auf der RTX 2060: ohne zweite Kamera 17 FPS,
  640×320 15 FPS, 1280×640 10 FPS). Deshalb 640×320.

## Bildaufnahme (`src/vision/xcap.py`)

Screenshots sind zu langsam (44–59 ms pro 1080p-Bild über die CPU). `xcap.py` holt das Fensterbild stattdessen
über X11 auf der GPU:

1. XComposite `NameWindowPixmap` liefert das Fensterbild des Spiels.
2. XRender schneidet das Kamera-Rechteck aus und verkleinert es auf der GPU direkt auf die Netzgröße 320×160.
3. Nur dieses kleine Bild wird gelesen (`GetImage`) – etwa 5–16 ms.

Das funktioniert mit jedem X11-Fenster, auch mit Spielen unter Proton. Bilder werden nach **Spielzeit** getaktet:
15 Bilder pro Spielsekunde, auch bei Zeitraffer. Das Spielfenster wird über den Titel gesucht (`^BeamNG.drive - `)
und nach einem Spielneustart automatisch neu gefunden (`open_grab`). Fehlt ein frisches K-Paket, schneidet
`drive.py` einen festen Bereich des Fensters aus und graut die gemeldeten UI-Fenster (`U`-Pakete) aus.

## Protokoll Spiel ⇄ Python (`src/vision/proto.py`)

Kleine Textpakete über UDP, Felder durch `|` getrennt. Das Spiel lauscht auf Port 47801, Python auf 47802.

| Paket | Richtung | Inhalt |
|---|---|---|
| `T` | Spiel → Python | Telemetrie: Versuch `n`, Spielzeit, Tempo, Drehzahl, max. Drehzahl, Gang, Tempostufe, Navi-Befehl `cmd`, Fahrlehrer-Vorgabe `t_st t_th t_br t_cl t_sh t_rv`, ausgeführte Aktion `x_*`, Abstand zur Spurmitte, Winkel, Fortschritt, Crashs, neben der Straße, `teacher` – danach die 100 Sensor-Merkmale |
| `E` | Spiel → Python | Ende eines Versuchs: Nummer, Grund, Strecke, Zeit, Crashs |
| `K` | Spiel → Python | Rechteck des Kamerabildes im Fenster |
| `U` | Spiel → Python | Rechtecke der Spiel-Fenster (nur für den Notfall-Ausschnitt) |
| `A` | Python → Spiel | Aktion: Lenkung, Gas, Bremse, Kupplung, Schalten, Rückwärts, `teacher` (1 = Fahrlehrer soll fahren) |
| `C` | Python → Spiel | Tempostufe und ob es eine Prüfung ist |
| `M` | Python → Spiel | Modus: `fahren` (Kamera-Netz fährt) oder `zuschauen` (Sensor-APEX fährt) |
| `R` | Python → Spiel | Versuch beenden und neu starten, mit Grund (z. B. `Pruefung 1500 m geschafft`, `Wechsel`) |
| `W`, `N` | Python → Spiel | Daten fürs Vision-Gehirn-Fenster (Gewichte alle 10 s, Aktivität 5×/s) |

Kommt länger als 0,5 s keine Aktion an, bremst das Spiel das Auto (`stale`).

## Fahrlehrer und Labels

Der Fahrlehrer (`visAfter` in `apex.lua`) berechnet für jedes Bild:

- **Lenkung:** Pure Pursuit auf die Spurmitte plus Gierdämpfung, begrenzt nach Tempo.
- **Gas/Bremse:** Zieltempo aus Kurven-Tempomat und Tempostufe, Abstand zum Vordermann, sanft geregelt.
- **Schalten:** hoch bei 80 % der Maximaldrehzahl über 25 km/h, runter unter 1700 U/min.
- **Rückwärts:** übernimmt die Regel-Befreiung, wenn APEX feststeckt.

Wichtig: Gelernt wird immer die **Vorgabe des Fahrlehrers** (`t_*`), nicht das, was das Auto gerade tatsächlich
gemacht hat (`x_*`). Der Sensor-APEX fährt mit Erkundungsrauschen; das soll das Kamera-Netz nicht nachmachen.

**Navi-Befehl:** Wie ein Navi im Auto sagt das Spiel dem Netz, was an der nächsten Kreuzung passiert, sobald sie
höchstens 40 m entfernt ist: `0` Spur folgen, `1` links, `2` geradeaus, `3` rechts (`visCmd`, aus dem
Richtungswechsel der geplanten Route).

**DAgger:** Auch wenn das Kamera-Netz selbst fährt, bekommt jedes Bild das Label des Fahrlehrers. So lernt das Netz
genau die Situationen, in die es sich selbst gebracht hat („ich bin zu weit rechts – wie komme ich zurück?“).
Diese Bilder zählen im Training doppelt.

## Datenspeicher (`src/vision/store.py`)

Jede Fahrt (oder jeder Abschnitt) ist ein Ordner `vision/episodes/<Datum>_<Zeit>_n<Versuch>/`:

| Datei | Inhalt |
|---|---|
| `frames.u8` | Rohbilder als uint8, Form T × 160 × 320 × 3 (RGB) |
| `meta.npz` | je Bild: Label des Fahrlehrers (8 Werte), Tacho-Werte (15), die 100 Sensor-Merkmale, wer fuhr (`teacher`) |
| `summary.json` | Zusammenfassung der Fahrt |

- Lange Fahrten des Sensor-APEX werden alle 1800 Bilder (~2 min) als Abschnitt abgeschlossen, damit der Trainer
  laufend neue Daten bekommt.
- Fahrten ohne Bilder werden verworfen.
- Der Trainer liest die Bilder per Memory-Map (es muss nicht alles in den RAM). Höchstens 25 GB werden aufbewahrt
  (~3 h Fahrt), die ältesten Fahrten werden zuerst gelöscht.

## Netz (`src/vision/net.py`)

**Eingänge:**

- 3 aufeinanderfolgende Kamerabilder (320×160, RGB) übereinander gestapelt = 9 Kanäle. So ist Bewegung sichtbar.
- 15 Tacho-Werte: Tempo, Drehzahl-Anteil, Gang (One-Hot R, N, 1–6), Tempostufe, Navi-Befehl (One-Hot, 4 Werte).
- Bewusst **keine** vorige Aktion, sonst lernt das Netz „mach weiter wie eben“ statt hinzuschauen.

**Aufbau (`Student`):**

```
Bilder (9 × 160 × 320)
  → Conv 5×5/2, 32  → ELU
  → Conv 3×3/2, 48  → ELU
  → Conv 3×3/2, 64  → ELU
  → Conv 3×3/2, 96  → ELU
  → Conv 3×3/2, 128 → ELU      (→ 128 × 5 × 10)
  → Linear 512 → ELU
Tacho (15) → Linear 64 → ELU
[512 + 64] → Linear 512 → ELU → Linear 256 → ELU → Linear 8
```

**Ausgänge** wie beim Sensor-APEX: Lenkung (tanh), Gas/Bremse/Kupplung (sigmoid), Schalten runter/halten/hoch
(Klassen), Rückwärts (sigmoid).

**Verlust (`bc_loss`):** Nachahmung des Fahrlehrers. Lenkung als quadratischer Fehler mit Gewicht 20 („so genau wie
möglich“), Gas/Bremse/Kupplung/Rückwärts als binäre Kreuzentropie, Schalten als Kreuzentropie (runter und hoch 5×
gewichtet, weil selten).

## Training (`src/vision/train.py`)

- Läuft dauerhaft auf der P100 und lernt aus allen gespeicherten Fahrten. Startet ab 1500 Bildern.
- Batch 128, Adam mit Lernrate 3e-4.
- Bilder, in denen das Kamera-Netz selbst gefahren ist, zählen doppelt (`STUDENT_W = 2`).
- **Augmentierung auf der GPU** (`augment.py`): Helligkeit, Kontrast, Farbstich je Kanal, Verschiebung um einige
  Pixel, leichte Unschärfe, Rauschen. So lernt das Netz die Straße statt zufälliger Pixel.
- Höchstens 6 Lernschritte pro Sekunde (`APEX_VISION_MAX_RATE`), damit der TD3-Trainer auf derselben GPU genug Zeit
  bekommt. Jedes neue Bild wird trotzdem im Schnitt ~50× gelernt.
- Alle 90 s ein neues `vision/models/student_latest.pt` (atomar geschrieben), das `drive.py` automatisch lädt.
  Alle 30 min eine Sicherung, die letzten 8 bleiben.
- Kontrollwert im Log: mittlere Lenk-Abweichung zum Fahrlehrer auf der neuesten Fahrt, ohne Verfremdung („Lenk-Abw.“).

## Fahrbetrieb (`src/vision/drive.py`)

### Wechsel-Modus (Standard)

Über Nacht wechseln sich zwei Phasen alle 20 Minuten ab (`rotate: 1200` in `vision/exam.json`):

| Phase | Wer fährt | Was lernt |
|---|---|---|
| `watch` | Sensor-APEX (mit Sensoren, trainiert weiter) | Kamera-Netz lernt mit |
| `drive` | Kamera-Netz **allein** – der Fahrlehrer greift nie ein („pur“) | Kamera-Netz lernt aus seinen eigenen Fahrten (DAgger) |

- Das Kamera-Netz übernimmt erst, wenn es genug gelernt hat (mindestens 8000 Lernbilder und 3000 Lernschritte).
  Bis dahin sagt der Status, was noch fehlt (z. B. „5k/8k Bilder“).
- Fährt das Kamera-Netz, ist alles aus, was ihm helfen würde: keine Stützräder, kein Kurven-Bremser, kein
  Abstandshalter. Anfahren, Kuppeln, Schalt-Ablauf und Befreiung bleiben.
- Das Kamera-Netz startet nur auf asphaltierten Straßen (Befahrbarkeit ≥ 0,9), weil es Feldwege ohne Markierung
  noch nicht kennt.
- Ein Wechsel wartet, bis eine laufende Prüfung fertig ist.
- Durch den Wechsel abgebrochene Fahrten zählen weder für die Prüfungen noch für die Generationen des Sensor-APEX.

### Mensch fährt: `apex.mensch()`

Der Mensch am Steuer fährt selbst, das Kamera-Netz schaut zu und lernt seine Eingaben. `drive.py` schickt dann
nichts ans Spiel und startet keine Prüfung. Die Fahrt wird in 60-s-Abschnitten gespeichert.

## Prüfungen und Tempostufen (`src/vision/curriculum.py`, Klasse `Coach`)

Jede dritte Fahrt des Kamera-Netzes ist eine Prüfung. Bestanden ist sie nur, wenn **alles** stimmt:

| Kriterium | Grenze |
|---|---|
| Strecke | ≥ 1500 m (dann wird die Fahrt beendet) |
| Crashs | 0 |
| Abstand zur Spurmitte im Schnitt | ≤ 0,4 m |
| Anteil der Zeit in der Spur (< 0,9 m neben der Mitte) | ≥ 95 % |

- **3 bestandene Prüfungen in Folge** → Tempostufe +10 km/h (Start 30 km/h, höchstens 130 km/h).
- Eine nicht bestandene Prüfung setzt die Serie auf 0.
- 6 Prüfungen in Folge unter 300 m → eine Stufe zurück.
- Das Urteil steht im Log als `-> BESTANDEN` oder `-> nicht bestanden (Grund)`. „Pruefung 1500 m geschafft“ heißt
  nur, dass die Strecke erreicht ist.
- Zustand: `vision/state.json` (`cap` = Stufe, `pass_streak` = Serie, `pure` = Fahrlehrer greift nie ein).

Ohne `pure` gibt es außerdem einen Lehrer-Anteil `beta`: in 3-s-Abschnitten fährt mit dieser Wahrscheinlichkeit der
Fahrlehrer. Saubere Übungsfahrten senken `beta` um 10 %, schlechte erhöhen ihn.

Es gibt noch einen älteren Prüfungs-Loop (`src/vision/exam.py`, ohne Wechsel-Modus): APEX fährt, alle 40 min fährt
das Kamera-Netz zwei Prüfungsfahrten. Er ist aktiv, wenn `rotate` in `exam.json` 0 ist.

## Vision-Gehirn-Fenster (`src/vision/brain.py`)

Im Spiel zeigt das Fenster „APEX Vision Gehirn“, was im Kamera-Netz passiert: die wichtigsten Neuronen nach der
letzten Faltung und in den vollverbundenen Schichten, ihre Aktivität, die Ausgänge und ein kleines Vorschaubild
(32×16). Python schickt dazu alle 10 s die Gewichte zwischen den gezeigten Neuronen (`W`) und 5× pro Sekunde die
Aktivität (`N`). Jedes Paket bleibt unter 8 KB (Grenze von LuaSocket).

## Wächter (`tools/vision_watch.py`)

Schreibt alle 20 Minuten einen Bericht nach `logs/vision_watch.log`: Spielzustand, Bilder pro Sekunde, Lernschritte,
Lenk-Abweichung, Fahrten des Kamera-Netzes (pur und Prüfung), Fahrten des Sensor-APEX, Generation, freier
Speicherplatz, GPU-Temperaturen. Läuft ein Prozess nicht mehr (Kamera-Fahrer, Kamera-Trainer, Sensor-Trainer,
Spiel-Wächter), startet er ihn neu. Probleme stehen als `PROBLEM:`-Zeilen im Bericht.

## Stand (Dezember 2026)

- Tempostufe 30 km/h. Das Kamera-Netz fährt allein oft 4–8 km am Stück ohne Crash, im Schnitt 0,2–0,4 m neben der
  Spurmitte und 92–98 % in der Spur.
- Mehrere Prüfungen bestanden (beste: 1500 m, 0 Crashs, 0,18 m, 99 %), zweimal zwei in Folge – drei in Folge noch nicht.
- **Schwächen:**
  - Enge Kreuzungen in der Stadt: Das Netz bekommt den Navi-Befehl, biegt aber manchmal zu spät ab und fährt in den
    Bordstein.
  - Feldwege ohne Markierung (deshalb vorerst nur Asphalt-Starts).
  - Die Genauigkeit schwankt von Runde zu Runde; Prüfungen scheitern oft knapp an 95 % in der Spur.

## Ausblick: andere Spiele

Das Kamera-Netz braucht nur ein Fensterbild, Tacho-Werte und einen Weg, Lenkung/Gas/Bremse ans Spiel zu geben.
`xcap.py` funktioniert bereits mit beliebigen X11-Fenstern. Für ein anderes Spiel fehlen noch: ein Weg, Tempo/Gang
auszulesen, die Steuerung (z. B. über ein virtuelles Gamepad) und eine feste Kamera, die zur BeamNG-Haubenkamera
passt. Das ist noch nicht gebaut.
