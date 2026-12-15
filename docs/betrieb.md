# Installation und Betrieb

Diese Anleitung beschreibt, wie APEX auf dem Entwicklungsrechner läuft. Pfade und Hardware sind darauf
zugeschnitten (Linux, zwei GPUs); für andere Rechner müssen sie angepasst werden.

## Voraussetzungen

| Was | Getestet mit |
|---|---|
| Betriebssystem | Debian 13, KDE Plasma unter **X11** (die Bildaufnahme für Vision braucht X11/XComposite) |
| Spiel | BeamNG.drive 0.40 (Steam, native Linux-Version), Auto Mazda RX-7 (`rx7`, Konfiguration `spirit-r_M`) |
| Map | East Coast USA (vorher West Coast USA und Hirochi Raceway) |
| GPU für das Spiel | NVIDIA RTX 2060 |
| GPU fürs Training | NVIDIA Tesla P100 16 GB (`cuda:1`); ohne zweite GPU nehmen die Skripte `cuda` bzw. die CPU |
| Python | 3.13 mit PyTorch 2.6 (CUDA 12.4) |

### Python-Umgebung

```bash
cd beamng-ai
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r requirements.txt
```

### BeamNG vorbereiten

1. **MCP-Server im Spiel einschalten:** BeamNG 0.40 bringt einen MCP-Server mit (Einstellung `enableMcp`, Port
   29292). Darüber laden die Wächter Erweiterungen und führen Lua aus (`tools/bmcp.py`).
2. **APEX ins Spiel kopieren:**
   ```bash
   G=~/.local/share/BeamNG/BeamNG.drive/current
   mkdir -p $G/lua/ge/extensions $G/apex
   cp src/apex.lua $G/lua/ge/extensions/apex.lua
   # optional: Fahrtenschreiber, alter Regel-Fahrer, Kamerafahrten
   cp src/hermesRec.lua src/hermesDriver.lua src/hermesCine.lua $G/lua/ge/extensions/
   ```
3. **Ein Netz bereitstellen:** Das Spiel lädt Netze als JSON aus `$G/apex/<name>.json`.
   `selftrain.export()` schreibt sie automatisch dorthin. Von Hand für einen Champion:
   ```bash
   .venv/bin/python -c "
   import sys; sys.argv=['x','--once']; sys.path.insert(0,'src')
   import torch, selftrain as S
   name='apex_v436'; ck=torch.load(f'models/champions/{name}.pt', weights_only=False)
   net=S.Net(S.NF, ck['H']); net.load_state_dict(S.upgrade_state(ck['state'])); net.eval()
   S.export(net, ck['mu'], ck['sd'], name); S.set_current(name)"
   ```
4. **Lua-Syntax prüfen** vor jedem Kopieren: `.venv/bin/python tools/luacheck.py src/apex.lua`.

## APEX im Spiel steuern

Befehle laufen in der Lua-Konsole des Spiels (Taste `~`) oder von außen:

```bash
python3 tools/bmcp.py load_extension '{"name":"apex"}'
python3 tools/bmcp.py run_lua '{"code":"return apex.start({free=true})"}'
```

| Befehl | Wirkung |
|---|---|
| `apex.start({free=true})` | Training: freie Fahrt auf der Map, mit Erkundung und Protokoll. Setzt `autopilot.txt` = `an` (Wächter darf neu starten) und merkt sich die Map |
| `apex.start()` | Fahrt auf der festen Runde (`apex/route_<map>.json`, aus `build_route.py`) |
| `apex.test()` | Champion fährt in Echtzeit, ohne Zufall, ohne Protokoll (zum Zuschauen) |
| `apex.stop()` | Anhalten. Setzt `autopilot.txt` = `aus` (außer `apex._keepAutopilot = true`) |
| `apex.reset("Grund")` | Versuch beenden und am nächsten Startpunkt neu beginnen |
| `apex.newStarts()` | Neue Startpunkte würfeln |
| `apex.shadow()` | Du fährst, APEX rechnet mit und vergleicht |
| `apex.mensch()` | Du fährst, das Kamera-Netz schaut zu und lernt deine Eingaben |
| `apex.vision("zuschauen")` | Kamera-Netz lernt mit, Sensor-APEX fährt (UDP-Verbindung öffnen) |
| `apex.vision(true)` / `apex.vision(false)` | Kamera-Netz fährt selbst / Vision aus |
| `apex.brain(true)` | Gehirn-Fenster(n) zeigen |
| `apex.overlay(true)` | Status-Overlay zeigen |
| `apex.camPos(x, y)` | Fenster der APEX-Kamera verschieben |
| `apex.set({...})` | Parameter aus `P` ändern, z. B. `apex.set({maxTime=600})` |
| `apex.stats()` / `apex.lite()` | Status als JSON (ausführlich / leichtgewichtig) |
| `apex.visionInfo()` | Vision-Status als JSON |
| `apex.nacht(true)` | „Nachtmodus“: Kamera in den Himmel, spart GPU (nicht beim Streamen) |
| `apex.rate()` | Spielzeit und Echtzeit seit Start (zum Messen des Zeitraffers) |
| `apex.noPolice()` | Polizeiautos entfernen |

Nach einer Änderung an `apex.lua` sauber neu laden:

```bash
B="python3 tools/bmcp.py"
$B run_lua '{"code":"apex._keepAutopilot=true return apex.stop()"}'
$B unload_extension '{"name":"apex"}'
$B load_extension '{"name":"apex"}'
$B run_lua '{"code":"local r = apex.start({free=true}) r = r .. \" | \" .. apex.vision(\"zuschauen\") apex.brain(true) return r"}'
```

Danach die neuen Zeilen in `beamng.log` auf Fehler prüfen: `grep -a 'apex\.lua'`.

## Prozesse starten

Alle Befehle aus dem Projektordner. Die Trainer setzen sich selbst auf niedrige Priorität.

| Prozess | Befehl | Log |
|---|---|---|
| Sensor-Trainer (TD3+BC + Generationen) | `.venv/bin/python -u src/dauertrain.py` | `logs/selftrain.log` |
| Spiel-Wächter | `/usr/bin/python3 -u src/watch.py` | `logs/watch.log` |
| Kamera-Trainer | `.venv/bin/python -u src/vision/train.py` | `logs/vision.log` |
| Kamera-Fahrer | `.venv/bin/python -u src/vision/drive.py` | `logs/vision.log` |
| Vision-Wächter | `python3 -u tools/vision_watch.py` | `logs/vision_watch.log` |
| Stream-Text für OBS | `/usr/bin/python3 -u src/stream_text.py` | schreibt `logs/stream.txt` |

**Reihenfolge für eine Trainingsnacht:** Spiel mit Map und RX-7 laden → `apex.start({free=true})` und
`apex.vision("zuschauen")` → `dauertrain.py` → `vision/train.py` → `vision/drive.py` → `watch.py` →
`vision_watch.py`.

**Beenden:** jeden Prozess einzeln mit `kill -TERM <PID>`. Die Trainer speichern vorher (`DAUER-TRAINER beendet
(Kritiker gespeichert …)`). `drive.py` braucht bis zu 10 s, um die laufende Fahrt abzuschließen. Wichtig: erst die
Wächter beenden, sonst starten sie die anderen Prozesse wieder.

### Nützliche Umgebungsvariablen (Vision)

| Variable | Standard | Bedeutung |
|---|---|---|
| `APEX_VISION_DIR` | `vision/` | Daten-Ordner |
| `APEX_VISION_H` / `APEX_VISION_W` | 160 / 320 | Bildgröße des Netzes |
| `APEX_VISION_BATCH` | 128 | Batchgröße |
| `APEX_VISION_MAX_RATE` | 6 | Max. Lernschritte pro Sekunde |
| `APEX_VISION_ROLL` | 1800 | Bilder je Abschnitt bei langen Fahrten |
| `APEX_VISION_ROT_MIN_FRAMES` | 8000 | Lernbilder, bevor das Kamera-Netz im Wechsel-Modus fährt |
| `APEX_VISION_ROTATE` | 0 | Wechsel-Intervall in s, falls nicht in `vision/exam.json` gesetzt |
| `APEX_VISION_GAME_PORT` / `APEX_VISION_MY_PORT` | 47801 / 47802 | UDP-Ports |

## Tests

```bash
.venv/bin/python -m pytest -q          # 123 Tests, ~2–3 min
.venv/bin/python -m pytest tests/vision -q
```

- `tests/` prüft die Python-Seite des Sensor-APEX: Protokoll lesen, Auffüllen alter Zeilen, Erweitern und Verbreitern
  der Netze (Ausgaben bleiben gleich), Lehrplan, Rückwärts-Ausgang, Selbstbefreiung, Morgenbericht.
- `tests/vision/` prüft Protokoll, Speicher, Augmentierung, Netz, Fahrlehrer-Plan, Prüfungs-Loop, Gehirn und einen
  **Ende-zu-Ende-Test** (`test_e2e.py`): ein nachgebautes Spiel spricht über dasselbe UDP-Protokoll mit `drive.py`
  (Abschnitte, Wechsel, Mensch fährt).
- Lua wird nicht automatisch getestet; `tools/luacheck.py` prüft nur die Syntax. Verhalten wird live im Spiel geprüft.

## Status ansehen

```bash
tail -f logs/selftrain.log                       # Versuche, Generationen, neue Champions
grep -a 'NEUER CHAMPION' logs/selftrain.log | tail
grep -aE 'PRUEFUNG #' logs/vision.log | tail -3  # Prüfungen des Kamera-Netzes mit Urteil
cat vision/state.json                            # Tempostufe (cap) und Serie (pass_streak)
tail -40 logs/vision_watch.log                   # letzter 20-min-Bericht
```

Im Spiel zeigt das Overlay Versuch, Tempo, Strecke, Stützräder, Tempolimit, Generation und Trainer-Status.

## Typische Probleme

| Problem | Ursache | Lösung |
|---|---|---|
| Auto steht, `apex` ist `nil` | Syntaxfehler in `apex.lua` | `tools/luacheck.py`, Fehler in `beamng.log` suchen, neu laden |
| MCP antwortet gar nicht mehr | Ein Fehler in `onUpdate` in jedem Frame blockiert die Lua-Hooks | Im Spielfenster `Strg+L` (Lua neu laden); danach kann das Bild 1–2 min schwarz bleiben |
| „address already in use“ für UDP 47801 | Alte APEX-Instanz hält den Port | `apex.lua` schließt ihn beim Entladen und versucht es erneut; prüfen mit `ss -uapn \| grep 4780` |
| Kamera-Netz bekommt keine Bilder | Keine `K`-Pakete (Fehler in der Kamera) | `grep -a 'APEX-Kamera' beamng.log`, neueste Episode in `vision/episodes` muss wachsen |
| Grauer Streifen in den Lernbildern | Ein Fenster verdeckt das Kamerabild | Kamera wird in die Vordergrund-Ebene gezeichnet; nach Spielneustart Bilder prüfen |
| Spiel abgestürzt („GPU device lost“) | Meist Überhitzung der Spiel-GPU | `watch.py` startet BeamNG über Steam neu; hängt Steam bei „Processing Vulkan shaders“, auf „Skip“ klicken |
| `watch.py` meldet „Map laedt nicht“ | Map-Laden dauert länger als erwartet | Map von Hand laden: `freeroam_freeroam.startFreeroam("levels/east_coast_usa/main.level.json")` |
| TD3-Trainer sehr langsam | Kamera-Trainer belegt die P100 | Beide Trainer laufen mit `nice 10`; `APEX_VISION_MAX_RATE` begrenzt den Kamera-Trainer |
| Replay-Neuaufbau dauert Minuten | Kamera-Daten verdrängen den Datei-Cache | Normal; den Sensor-Trainer möglichst nicht neu starten (der erste Aufbau dauert am längsten) |
| Spiel ruckelt beim Training | RAM voll (Swap) oder Spiel-GPU zu heiß | Andere große Programme (z. B. lokale KI-Modelle) beenden, auf freien RAM und GPU-Temperatur achten |
