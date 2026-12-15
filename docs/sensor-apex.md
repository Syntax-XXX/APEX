# Sensor-APEX

Der Sensor-APEX ist der „Hauptfahrer“. Er sieht die Welt nicht als Bild, sondern als 100 Zahlen: Tempo, Gang,
Drehzahl, wo die Straße in den nächsten 150 m hinläuft, Abstände zu Wänden rundherum und wo andere Autos sind.
Daraus rechnet ein kleines neuronales Netz in jedem Frame Lenkung, Gas, Bremse, Kupplung, Schalten und Rückwärtsgang.

Das Netz läuft direkt im Spiel in Lua (`src/apex.lua`). Trainiert wird es in Python auf einer Tesla P100.

## Lebenslauf des Netzes

```mermaid
flowchart LR
    A["Mensch fährt<br/>hermesRec.lua, 50 Hz"] --> B["prep.py<br/>Merkmale + Ziele"]
    B --> C["train.py<br/>Imitation Learning"]
    C --> D["apex_v1<br/>40 Eingänge, 7 Ausgänge"]
    D --> E["Selbsttraining<br/>AWR (selftrain.py)"]
    E --> F["Erweiterungen<br/>v3: 68, v4: Rückwärts, v5: 100 Eingänge"]
    F --> G["TD3+BC-Dauertraining<br/>dauertrain.py + Generationen"]
    G --> G
```

1. **Imitation Learning:** Zuerst ist der Mensch gefahren (Mazda RX-7, manuelles Getriebe mit Kupplung) und das
   Netz hat seine Eingaben nachgeahmt.
2. **Selbsttraining:** Danach fährt APEX selbst und lernt aus den eigenen Versuchen. Anfangs mit
   Advantage-Weighted Regression (`selftrain.py`), heute mit TD3+BC (`dauertrain.py`).
3. **Wachsen ohne Vergessen:** Neue Eingänge, ein neuer Ausgang und breitere Schichten kamen später dazu. Die neuen
   Gewichte starten so, dass das Netz zunächst exakt dasselbe tut wie vorher (siehe [Netz erweitern](#netz-erweitern)).

## Eingänge (100 Merkmale)

Alle Positionen sind im Fahrzeug-Koordinatensystem: x = nach vorne, y = nach links. Die Berechnung steht in
`features()` in `apex.lua` und muss exakt zu `src/prep.py` passen. Die Reihenfolge ist fest:

| Nr. | Anzahl | Merkmal | Skalierung |
|---|---|---|---|
| 1 | 1 | Tempo | m/s ÷ 30 |
| 2 | 1 | Quergeschwindigkeit (Rutschen) | m/s ÷ 5 |
| 3 | 1 | Gierrate (Drehen um die Hochachse) | rad/s |
| 4 | 1 | Drehzahl | U/min ÷ 1000 |
| 5 | 1 | Motorlast | 0 … 1 |
| 6–13 | 8 | Gang als One-Hot: R, N, 1 … 6 | 0/1 |
| 14–37 | 24 | Straßenmitte voraus in 5, 10, 15, 20, 30, 40, 50, 65, 80, 100, 125, 150 m (je x und y) | m ÷ 50 |
| 38 | 1 | Abstand zur Spurmitte | m ÷ 5 |
| 39 | 1 | Winkel zur Straße: Richtung des Punkts 10 m voraus relativ zur Fahrzeugachse | rad |
| 40 | 1 | Straßenradius (halbe Breite laut Navgraph) an der aktuellen Stelle | m ÷ 5 |
| 41–56 | 16 | Fühler: Abstand zu Wänden/Leitplanken alle 22,5° rundherum (Raycast, 0,6 m Höhe) | 0 … 1 = 0 … 50 m |
| 57–65 | 9 | Die 3 nächsten Autos vorne/seitlich: x, y, Annäherung | x ÷ 50, y ÷ 20, Annäherung ÷ 20 |
| 66–68 | 3 | Letzte ausgeführte Aktion: Lenkung, Gas, Bremse (Kurzzeitgedächtnis) | – |
| 69–84 | 16 | Zwischen-Fühler genau zwischen den ersten 16 (32 Strahlen rundherum, alle 11,25°) | 0 … 1 = 0 … 50 m |
| 85–100 | 16 | Auto-Radar: nächstes Fahrzeug je 22,5°-Sektor (1 = vorne, 5 = links, 9 = hinten, 13 = rechts) | 0 … 1 = 0 … 50 m |

Die Liste steht auch in `data/feature_spec.json`. Vor dem Netz wird jedes Merkmal normiert:
`(x − mu) / sd`, begrenzt auf ±10. `mu` und `sd` werden mit dem Netz gespeichert. `sd` hat eine Untergrenze
von 0,1, damit seltene Eingänge nicht explodieren.

## Netz

```
100 Eingänge → Linear 1024 → ReLU → Linear 1024 → ReLU → Linear 512 → ReLU → Linear 8
```

(Im Training zusätzlich Dropout 0,1 nach den ersten beiden Schichten. Definition: `selftrain.Net`.)

| Ausgang | Funktion | Bedeutung |
|---|---|---|
| 1 | tanh | Lenkung −1 … +1 (in BeamNG: + = rechts) |
| 2 | sigmoid | Gas 0 … 1 |
| 3 | sigmoid | Bremse 0 … 1 |
| 4 | sigmoid | Kupplung 0 … 1 |
| 5–7 | Klassen | Schalten: runter / halten / hoch |
| 8 | sigmoid | „will rückwärts“ (wirkt nur fast im Stand) |

### Inferenz im Spiel

`selftrain.export()` schreibt die Gewichte als kompaktes JSON (6 signifikante Stellen) nach `models/apex_vNNN.json`
und in den Spiel-Ordner. `apex.lua` lädt das JSON (`loadNet`) und rechnet den Forward-Pass in reinem Lua
(`forward`). Bei dieser Größe dauert das etwa 0,5–2 ms pro Frame.

## Was in einem Frame passiert

```mermaid
flowchart TD
    A[Fahrzeugdaten + Karte] --> B["features() → 100 Zahlen"]
    B --> C["forward() → Netz-Ausgaben"]
    C --> D["Stützräder: Pure-Pursuit-Spurhalter lenkt anteilig mit (P.assist)"]
    D --> E["Erkundung: Rauschen auf Lenkung/Gas (nicht in Bewertungsversuchen)"]
    E --> F["Lenkgrenze nach Tempo, Glättung, Ratenlimit"]
    F --> G["Regeln: Kurven-Tempomat, Abstandshalter, Anfahrhilfe,<br/>Abwürgeschutz, Schalt-Sequenzer, Rückwärts-Manöver"]
    G --> H["send() → Lenkung, Gas, Bremse, Kupplung ans Auto"]
    H --> I["Protokoll 10 Hz → apex/runs/*.csv"]
    I --> J["Ende-Regeln prüfen → ggf. neuer Versuch"]
```

- **Stützräder (`P.assist`):** Ein regelbasierter Spurhalter (Pure Pursuit) lenkt anteilig mit:
  `lenkung = (1 − assist) · netz + assist · regel`. Der Lehrplan senkt `assist` mit wachsendem Können
  (0,6 → 0,15). Fährt das Kamera-Netz, ist `assist = 0`.
- **Erkundung:** Im Training bekommen Lenkung und Gas Zufallsrauschen (`noiseSt = 0.04`, `noiseTh = 0.18`), damit APEX
  Neues ausprobiert. Jeder 3. Versuch (`evalEvery = 3`) ist ein Bewertungsversuch ohne Zufall.
- **Schalten:** Das Netz schlägt runter/halten/hoch vor. Regeln sperren unsinnige Wechsel (runter, wenn der Motor
  überdrehen würde; hoch unter 3000 U/min). Eine Regel schaltet hoch bei 80 % der Maximaldrehzahl, aber nur
  eingekuppelt, nicht beim Anfahren und erst über 25 km/h. Ein Sequenzer führt jeden Wechsel wie ein Mensch aus:
  Kupplung treten, Gang wechseln, Kupplung kommen lassen.
- **Rückwärts-Manöver:** Steht APEX vor einer Wand oder einem Auto fest, setzt eine Regel zurück (höchstens ~8 km/h,
  mit schleifender Kupplung). Das Netz hat seit v4 einen eigenen Ausgang dafür und lernt diese Manöver aus dem
  Protokoll mit.

## Versuche, Startpunkte, Routen (freie Fahrt)

Mit `apex.start({free=true})` fährt APEX frei auf der Map, statt eine feste Runde zu drehen.

- **Startpunkte (`pickGoodStarts`):** Kandidaten sind Straßenknoten mit genau zwei Nachbarn (also keine Kreuzung)
  und genug Straßenbreite. Die Mindestbreite wird schrittweise gesenkt (4 → 3 → 2,2 m), bis mindestens 40
  Kandidaten da sind. Jeder zweite Start liegt an einer schwierigen Stelle: 40–200 m vor einem der letzten 150
  Unfallorte aus `apex/hotspots.csv` (nur Orte der aktuellen Map). Die Startrichtung kommt aus einer echten Route
  ohne Wenden, das Auto wird auf die rechte Spur gesetzt. Je Generation gibt es 6 feste Startpunkte (Seed aus
  `gen.txt`), damit Champion und Herausforderer genau dieselben Strecken fahren.
- **Nur Asphalt fürs Kamera-Netz:** Mit `minDriv` werden nur Knoten genommen, deren beide Straßen-Verbindungen eine
  Befahrbarkeit ≥ 0,9 haben (1 = Asphalt, ~0 = Feldweg). Das Kamera-Netz bekommt so eine eigene Startliste.
- **Routen (`planRoute`):** Ziel ist ein zufälliger Knoten mindestens 400 m entfernt (`P.minDist`); der Weg kommt aus
  `map.getPath`. Routen mit Wendeknicks über 140° (`sharpTurn`) werden vor dem Knick abgeschnitten (`cutAtTurn`,
  mindestens 80 m bleiben), Routen müssen nach vorne losgehen. Unterwegs wird neu geplant.
- **Tageszeit und Verkehr:** `begin()` stellt die Tageszeit fest auf Tag (`dayTime = 0.1`, Uhr angehalten) und
  entfernt Polizeiautos (`noPolice`).

### Wann ein Versuch endet

APEX soll sich aus Problemen selbst befreien (`P.recover = true`). Ein Crash beendet den Versuch deshalb nicht,
sondern zählt als Vorfall (Strafe im Training). Beendet wird nur, wenn wirklich nichts mehr geht:

| Grund | Bedingung (Parameter in `P`) |
|---|---|
| Wrack | Schaden seit dem Start > 60 000 (`wreckDamage`) |
| Getriebe kaputt | Getriebe defekt oder Synchronring-Verschleiß > 30 % (`maxGearWear`) |
| Überschlag | Auto liegt länger als 4 s auf der Seite/dem Dach (`flipTime`) |
| weit weg von der Straße | > 30 m neben der Straße für 3 s |
| von der Straße | neben der Straße länger als 10 s (`offTime`) |
| falsche Richtung | > 15 s quer oder entgegen der Straße (`wrongTime`) |
| falsche Spur | > 6 s deutlich auf der Gegenspur (`wrongLaneTime`) |
| festgefahren | 45 s keine 15 m Fortschritt (`noProgTime`) oder mehr als 8 Rückwärts-Versuche (`revMax`) |
| Motor springt nicht an | Motor seit 8 s aus, trotz Startversuchen |
| steht | Tempo < 0,5 m/s für 25 s, ohne Ausnahme (`standTime`) |
| zu langsam | < 10 km/h für 20 s ohne guten Grund (`slowKmh`, `slowTime`) |
| Zeitlimit | 480 s Spielzeit (`maxTime`) – kein Fehler, nur ein Schnitt |

Jedes Ende wird als `END`-Zeile protokolliert. Danach setzt `newAttempt()` das Auto an den nächsten Startpunkt.

## Protokoll

`apex/runs/run_<Datum>_<Zeit>.csv`, je Versuch:

- `S`-Zeilen mit 10 Hz: Versuch, Modell, Zeit, Fortschritt (m), Tempo, Gang, Bewertungsversuch (0/1), ausgeführte
  Lenkung/Gas/Bremse/Kupplung, Schalten, danach die 100 Merkmale, Rückwärts (0/1) und Crash-Ereignisse seit der
  letzten Zeile (0–2).
- eine `END`-Zeile: Versuch, Modell, Zeit, Strecke, Grund, Bewertungsversuch.

`selftrain.read_runs()` liest das inkrementell (je Datei werden nur neue, vollständige Zeilen geparst) und füllt
alte, kürzere Zeilen auf 100 Merkmale auf (`pad_row`/`pad_feats`). Zeilen mit unsinnigen Werten werden verworfen.

## Imitation Learning (Start)

1. **Aufnehmen:** `hermesRec.start("name")` im Spiel zeichnet mit 50 Hz Position, Tempo, Richtung, Gierrate,
   Lenkung/Gas/Bremse/Kupplung, Gang, Drehzahl, Getriebemodus und Schaden auf. `src/sync_recordings.sh` kopiert die
   Aufnahmen nach `recordings/`.
2. **Aufbereiten:** `src/prep.py` projiziert die Fahrt auf den Navgraph der Map, berechnet die Merkmale wie im Spiel
   und die Ziele: Lenkung, Gas, Bremse, Kupplung und eine Schalt-Klasse (runter/halten/hoch innerhalb von 0,25 s).
   Ergebnis: `data/dataset.npz`.
3. **Trainieren:** `src/train.py [H]` (Standard H = 256). Validiert wird zeitlich getrennt (jeder 5. 20-s-Block).
   AdamW, Lernrate 1e-3, 60 Epochen mit Cosine-Schedule, leichtes Eingangsrauschen. Lenkung zählt im Verlust doppelt,
   Schalt-Klassen sind nach Häufigkeit gewichtet.

## Selbsttraining mit TD3+BC (`src/dauertrain.py`)

Der Dauer-Trainer läuft ununterbrochen auf der P100 und lernt aus **allen** eigenen Versuchen.

### Belohnung

Für jeden Moment (0,1 s):

| Anteil | Wert |
|---|---|
| Fortschritt entlang der Route | + Meter seit dem letzten Moment |
| Abstand zur Spurmitte | − 0,15 je Meter (jeder Zentimeter zählt) |
| Lenkunruhe | − 1,5 × Änderung der Lenkung |
| Gegenfahrbahn (> 3 m links der Mitte) | − 0,4 |
| Crash-Ereignis (Versuch läuft weiter) | − 40 |
| Ende des Versuchs | − Strafe je Grund: Crash/Abflug/von der Straße/Überschlag/Getriebe/Wrack/weit weg 60, steht 50, falsche Richtung/Spur 40, festgefahren 40, festgesteckt/zu langsam 30, Zeitlimit 0 |
| Runde geschafft (feste Strecke) | + 100 |

„Zeitlimit“ und „keine Route“ gelten nicht als echtes Ende (der Kritiker darf über das Ende hinaus schätzen).

### Lernverfahren

- **Replay:** alle Versuche als Übergänge (Zustand, Aktion, n-Schritt-Belohnung, Folgezustand), alle 300 s neu
  aufgebaut. n-Schritt-Lernen mit n = 3, Abzinsung γ = 0,97 je 0,1 s (Horizont ~3 s).
- **Priorisierung:** Die letzten 3 s vor einem Fehler oder Crash werden 4× so oft geübt, seltene Rückwärts-Momente 3×.
- **Kritiker:** zwei Q-Netze (TD3), je `105 → 1024 → 1024 → 1` (100 Merkmale + 5 Aktionen). Ziel mit Ziel-Netzen,
  Glättungsrauschen 0,1 (begrenzt auf ±0,25), Huber-Verlust, Ziel begrenzt auf ±300. Adam, Lernrate 3e-4.
- **Fahrer (Actor):** Update nur jeden 2. Schritt. Verlust = −λ·Q (wie gut ist meine Aktion laut Kritiker) +
  Nachahmung der eigenen protokollierten Aktionen (BC, Lenkung doppelt gewichtet) + Schalt-Klassen +
  **0,5 × Nachahmung der menschlichen Fahrten** als Anker gegen Verlernen. λ = 2,5 / mittleres |Q| (TD3+BC).
  Adam, Lernrate 3e-5, Batch 2048, weiche Ziel-Updates τ = 0,005.
- **Sicherheit:** Bei NaN werden Fahrer und Kritiker auf den Champion zurückgesetzt. Der Kritiker wird alle 5 min und
  beim Beenden (SIGTERM) gespeichert und überlebt Neustarts (`models/critic.pt`).

## Generationen: Champion gegen Herausforderer

Damit ein zufällig guter Lauf nicht das ganze Training kippt, wird jeder neue Stand erst geprüft
(`selftrain.gen_cycle`, aufgerufen nach jedem fertigen Versuch):

```mermaid
stateDiagram-v2
    [*] --> Champion: 6 Versuche
    Champion --> Herausforderer: Dauer-Stand wird als apex_vNNN gespeichert
    Herausforderer --> Bestätigung: Schnitt > 1,10 × Champion
    Herausforderer --> Champion: sonst verworfen, Fahrer zurück auf Champion
    Bestätigung --> NeuerChampion: beide Runden zusammen > 1,10 × Champion<br/>und Bestätigung allein besser
    Bestätigung --> Champion: sonst verworfen
    NeuerChampion --> Champion: neue Generation
```

- Jede Phase umfasst 6 Versuche (`GEN_RUNS`). Die Punkte je Versuch (`ep_score`) sind: Strecke + Tempo-Bonus
  − 60 × mittlerer Abstand zur Spurmitte − 400 × Lenkunruhe − 60 je Crash (+ Bonus für eine geschaffte Runde).
- Der Schnitt ist robust: bei 5 oder mehr Versuchen fallen der beste und der schlechteste weg.
- Versuche, die vom Kamera-Netz-Wechsel oder einer Kamera-Prüfung abgebrochen wurden, zählen nicht.
- Verliert der Herausforderer, fährt wieder der Champion. Der Kritiker behält sein Wissen.
- Jeder Champion wird nach `models/champions/` kopiert.

### Lehrplan (Tempostufen und Stützräder)

Am Ende jeder Generation passt `selftrain.curriculum` an:

- **Tempostufe:** Start 30 km/h. Nach 3 sauberen Fahrten in Folge (≥ 1500 m, 0 Crashs, im Schnitt ≤ 0,5 m neben der
  Spurmitte, ≥ 85 % der Zeit innerhalb 0,9 m) +10 km/h, bis 130 km/h. Nach 6 Fahrten unter 300 m eine Stufe zurück.
- **Stützräder:** gleitender Schnitt der Generations-Punkte (20 %) bestimmt `assist` zwischen 0,6 und 0,15, höchstens
  ±0,03 pro Generation.

## Netz erweitern

Alle Änderungen am Netz sind **verhaltenserhaltend**: das erweiterte Netz gibt zunächst exakt dieselben Ausgaben aus
(geprüft mit maximaler Abweichung ≈ 0), lernt die neuen Teile aber ab dem ersten Schritt.

| Skript | Was |
|---|---|
| `src/expand_v3.py` | 40 → 68 Eingänge (Fühler, Autos, letzte Aktion), neue Eingangsgewichte = 0 |
| `selftrain.upgrade_state` | 7 → 8 Ausgänge (Rückwärts), Gewichte 0, Bias −4 (≈ 2 %) |
| `src/expand_v5.py` | 68 → 100 Eingänge (Zwischen-Fühler, Radar) |
| `src/widen.py` | Breitere Schichten (Net2Net-artig): neue Neuronen bekommen frische Eingangsgewichte und Ausgangsgewichte 0 |

Der Kritiker wird beim Trainer-Start automatisch mitgezogen (`expand_critic_state`, `widen.widen_critic_state`).

## Gehirn-Fenster

`apex.brain(true)` zeigt im Spiel ein Fenster mit dem Netz: Je versteckter Schicht werden die wichtigsten Neuronen
(größter Einfluss auf die nächste Schicht) als Punkte gezeigt, ihre Aktivität leuchtet live, die Ausgänge stehen
rechts. Das Sensor-Netz rechnet immer mit, auch wenn gerade das Kamera-Netz fährt, damit das Fenster lebt.

## Stand (Dezember 2026)

- Champion `apex_v436` (Generation 156), im Schnitt 5214 Punkte je Versuch.
- Auf East Coast USA fährt APEX oft 4–5 km am Stück ohne Crash; Spurabweichung im Schnitt ~0,4–0,6 m.
- Tempostufe des Lehrplans: 30 km/h. Die 3 sauberen Fahrten in Folge fehlen noch.
