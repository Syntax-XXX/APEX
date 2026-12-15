# APEX – eine selbstlernende Fahr-KI für BeamNG.drive

APEX fährt in [BeamNG.drive](https://www.beamng.com/) einen Mazda RX-7 mit **manuellem Getriebe und Kupplung** –
lenken, Gas, bremsen, kuppeln, schalten und zur Not rückwärts aus einer Sackgasse. Es hat das Fahren erst von einem
Menschen abgeschaut und bringt es sich seitdem selbst bei, Tag und Nacht, mit Tausenden Versuchen auf einer offenen
Karte mit Verkehr.

Dazu gibt es **APEX Vision**: ein zweites Netz, das nur das Kamerabild sieht – wie ein Mensch am Bildschirm – und
vom ersten lernt.

> Ein Hobbyprojekt von **Syntax-XXX**. Code, Kommentare und Doku sind auf Deutsch.

## Was es kann

- **Fährt frei auf der Map** (East Coast USA): zufällige Startpunkte, eigene Routenplanung über das Straßennetz,
  Kreuzungen, Verkehr, Abstand zum Vordermann.
- **Echtes Schalten:** Die Gangwahl kommt vom Netz, ein Sequenzer tritt die Kupplung wie ein Mensch.
- **Befreit sich selbst:** Ein Crash beendet den Versuch nicht. APEX setzt zurück, lenkt gegen und fährt weiter –
  abgebrochen wird erst, wenn wirklich nichts mehr geht.
- **Lernt ohne Pause:** TD3+BC auf einer Tesla P100 aus allen bisherigen Fahrten, mit Generationen „Champion gegen
  Herausforderer“ und Bestätigungsrunde, damit nur echte Verbesserungen übernommen werden.
- **Fahrschul-Lehrplan:** Start mit 30 km/h, höhere Tempostufe erst nach drei sauberen Fahrten in Folge.
- **Wächst, ohne zu vergessen:** Neue Sensoren, Ausgänge und breitere Schichten werden so eingebaut, dass das Netz
  zunächst exakt gleich fährt und die neuen Teile dann dazulernt.
- **Läuft über Nacht allein:** Wächter starten abgestürzte Prozesse und sogar das Spiel neu und schreiben alle
  20 Minuten einen Bericht.
- **Man sieht ihm beim Denken zu:** Gehirn-Fenster im Spiel zeigen live, welche Neuronen feuern.

## So funktioniert es

```mermaid
flowchart LR
    M["Mensch fährt"] -->|Imitation Learning| N["Sensor-APEX<br/>100 Eingänge → 8 Ausgänge"]
    N -->|fährt im Spiel| R["Fahrten-Protokoll"]
    R -->|"TD3+BC auf der P100"| N
    N -.->|"Fahrlehrer-Labels<br/>(Spurmitte, Tempo)"| V["APEX Vision<br/>nur Kamerabild"]
    V -->|"fährt abwechselnd selbst<br/>(DAgger, Prüfungen)"| V
```

**Sensor-APEX** sieht die Welt als 100 Zahlen: Tempo, Gang, Drehzahl, den Straßenverlauf der nächsten 150 m,
32 Abstands-Fühler rundherum und ein Radar für andere Autos. Ein Netz mit 1024-1024-512 Neuronen rechnet daraus
direkt im Spiel (in Lua) die Steuerbefehle.

**APEX Vision** bekommt nur drei aufeinanderfolgende Bilder einer fest montierten Haubenkamera (320×160), den Tacho
und einen Navi-Hinweis („an der nächsten Kreuzung links“). Ein Fahrlehrer im Spiel, der die Karte kennt, liefert zu
jedem Bild die richtige Antwort. Im Wechsel fährt 20 Minuten der Sensor-APEX und 20 Minuten das Kamera-Netz ganz
allein; aus seinen eigenen Fehlern lernt es besonders viel.

## Stand (Dezember 2026)

| | |
|---|---|
| Sensor-APEX | Champion `apex_v436`, Generation 156, 78 Champion-Wechsel; fährt oft 4–5 km am Stück ohne Crash |
| APEX Vision | Stufe 30 km/h; fährt allein oft 4–8 km ohne Crash, im Schnitt 0,2–0,4 m neben der Spurmitte; Prüfungen (1500 m, 0 Crashs, ≤ 0,4 m, ≥ 95 % in der Spur) mehrfach bestanden, drei in Folge noch nicht |
| Tests | 123 (pytest), inkl. Ende-zu-Ende-Test mit nachgebautem Spiel |

## Dokumentation

| Dokument | Inhalt |
|---|---|
| [docs/architektur.md](docs/architektur.md) | Wie Spiel, Trainer, Kamera-Fahrer und Wächter zusammenspielen (Datenflüsse, Ports, Dateien) |
| [docs/sensor-apex.md](docs/sensor-apex.md) | Eingänge, Netz, Regeln, Belohnung, TD3+BC, Generationen, Lehrplan, Startpunkte |
| [docs/vision.md](docs/vision.md) | Kamera, Bildaufnahme, Protokoll, Fahrlehrer, Netz, Training, Wechsel-Modus, Prüfungen |
| [docs/betrieb.md](docs/betrieb.md) | Installation, Lua-Befehle, Prozesse starten, Tests, typische Probleme |

## Ordner

```
src/
  apex.lua            APEX im Spiel: Merkmale, Netz, Regeln, Versuche, Kamera, Overlay, Gehirn
  dauertrain.py       TD3+BC-Dauertrainer (P100) + Generationen
  selftrain.py        Netz, Export, Protokoll lesen, Punkte, Generationen, Lehrplan
  prep.py, train.py   Imitation Learning aus menschlichen Fahrten
  expand_v3.py, expand_v5.py, widen.py   Netz erweitern ohne Verhaltensänderung
  build_route.py      feste Runde aus einer Aufnahme (erste Strecke)
  watch.py            Spiel-Wächter (Neustart von APEX/BeamNG)
  stream_text.py      Status-Text für OBS
  bericht.py          Morgenbericht aus den Logs
  hermesRec.lua       Fahrtenschreiber (50 Hz)
  hermesDriver.lua    alter regelbasierter Fahrer
  hermesCine.lua      Kamerafahrten
  vision/             APEX Vision: drive.py, train.py, net.py, proto.py, store.py, xcap.py, …
tools/                bmcp.py (MCP-Client), vision_watch.py, luacheck.py, Benchmarks
tests/                pytest
data/                 Merkmals-Beschreibung, Navgraph/Route der ersten Strecke, Imitations-Datensatz
recordings/           menschliche Fahrten (CSV)
models/               Netze; models/champions/ = alle Champions
```

Nicht im Repo: Kamera-Daten (`vision/`, bis 25 GB), Logs und Fahrten-Protokolle.

## Schnellstart

Kurzfassung – Details in [docs/betrieb.md](docs/betrieb.md):

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q

# BeamNG: MCP-Server einschalten (enableMcp), Map + RX-7 laden, dann:
cp src/apex.lua ~/.local/share/BeamNG/BeamNG.drive/current/lua/ge/extensions/
python3 tools/bmcp.py load_extension '{"name":"apex"}'
python3 tools/bmcp.py run_lua '{"code":"return apex.start({free=true})"}'
.venv/bin/python -u src/dauertrain.py
```

## Hardware

- Spiel: NVIDIA RTX 2060
- Training: NVIDIA Tesla P100 16 GB
- CPU: Intel i5-12400, 16 GB RAM, Linux (X11)

## Hinweise

- BeamNG.drive ist ein Produkt der BeamNG GmbH. Dieses Projekt ist inoffiziell. Es enthält keine Spieldateien,
  nur einen aus der Karte ausgelesenen Straßengraphen der ersten Strecke (`data/`).
- Eine Lizenz ist noch nicht festgelegt.
