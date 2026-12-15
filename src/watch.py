#!/usr/bin/env python3
"""APEX-Waechter: prueft alle 30 s Spiel + APEX, schreibt Log, meldet Probleme mit 'PROBLEM:'.
Selbstheilung (nur wenn apex/autopilot.txt = "an", also im Training - nicht bei Elias' Tests):
  - APEX haengt 60 s          -> APEX neu starten
  - APEX ist aus              -> Training starten
  - BeamNG abgestuerzt/haengt -> BeamNG neu starten, West Coast + RX-7 laden, APEX starten
"""
import json, time, subprocess, datetime, os
B = ["python3", "/mnt/daten/beamng-ai/tools/bmcp.py"]
LOG = "/mnt/daten/beamng-ai/logs/watch.log"
GAME = "/home/elias/.local/share/BeamNG/BeamNG.drive/current/apex"
INTERVAL = 30
LEVEL_DEFAULT = "levels/west_coast_usa/main.level.json"

def level():
    """zuletzt von apex.start() benutzte Map (apex/level.txt), sonst West Coast"""
    try:
        lv = open(f"{GAME}/level.txt").read().strip().lstrip("/")
        return lv if lv.startswith("levels/") else LEVEL_DEFAULT
    except Exception:
        return LEVEL_DEFAULT
CAR, CFG = "rx7", "vehicles/rx7/spirit-r_M.pc"
MAX_GAME_RESTARTS = 6           # pro Waechter-Lauf (Schutz vor Endlosschleife)


def call(tool, args="{}", timeout=25):
    try:
        r = subprocess.run(B + [tool, args, "200000"], capture_output=True, text=True, timeout=timeout)
        out = r.stdout.strip()
        # Spiel nicht erreichbar (Verbindung abgelehnt) -> None, nicht "" (sonst hielt der Waechter es fuer "geht")
        return out if r.returncode == 0 and out else None
    except subprocess.TimeoutExpired:
        return None


def lua(code, timeout=25):
    return call("run_lua", json.dumps({"code": code}), timeout)


def log(msg):
    line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def autopilot():
    try:
        return open(f"{GAME}/autopilot.txt").read().strip() == "an"
    except Exception:
        return False


def game_running():
    return bool(subprocess.run(["pgrep", "-f", "BeamNG.drive.x64"], capture_output=True).stdout)


def start_lua():
    """APEX starten; im Kamera-Modus (apex/vision.txt = an) zusaetzlich die Vision-Verbindung oeffnen"""
    try:
        vis = open(f"{GAME}/vision.txt").read().strip()
    except Exception:
        vis = "aus"
    extra = {"an": "r = r .. ' | ' .. apex.vision(true) ", "zuschauen": "r = r .. ' | ' .. apex.vision('zuschauen') "}.get(vis, "")
    return "local r = apex.start({free=true}) " + extra + "return r"


def start_training():
    call("load_extension", json.dumps({"name": "apex"}))
    time.sleep(1)
    return lua(start_lua())


def restart_game(reason):
    log(f"BEAMNG-NEUSTART ({reason})")
    if game_running():
        subprocess.run(["pkill", "-9", "-f", "BeamNG.drive.x64"])
        time.sleep(10)
    env = dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0"))
    subprocess.Popen(["steam", "steam://rungameid/284160"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 420:                      # bis 7 min auf MCP warten
        time.sleep(10)
        if game_running() and lua("return 1", 10) is not None:
            break
    else:
        log("PROBLEM: BeamNG startet nicht (kein MCP nach 7 min)")
        return False
    time.sleep(20)
    LEVEL = level(); lvid = LEVEL.split("/")[1]
    log(f"lade Map {lvid}")
    lua(f'freeroam_freeroam.startFreeroam("{LEVEL}") return 1', 30)
    t0 = time.time()
    while time.time() - t0 < 300:
        time.sleep(10)
        r = lua("local v=be:getPlayerVehicle(0) return tostring(getCurrentLevelIdentifier())..' '..tostring(v and v.JBeam)", 15)
        if r and lvid in r and "nil" not in r:
            break
    else:
        log("PROBLEM: Map laedt nicht")
        return False
    time.sleep(10)
    lua(f'core_vehicles.replaceVehicle("{CAR}", {{config="{CFG}"}}) return 1', 30)
    time.sleep(15)
    r = start_training()
    log(f"BeamNG wieder da, Training gestartet: {r}")
    return True


last = {"attempt": None, "dist": None, "stuck": 0}
attempt_times = []
warned = set()
hang = 0
gone = 0
game_restarts = 0


def problem(key, msg):
    if key not in warned:
        warned.add(key)
        log("PROBLEM: " + msg)


def ok(key):
    if key in warned:
        warned.discard(key)
        log(f"OK wieder: {key}")


last_report = 0
while True:
    if time.time() - last_report > 1800:              # Morgenbericht alle 30 min auffrischen
        last_report = time.time()
        subprocess.run(["/mnt/daten/beamng-ai/.venv/bin/python", "src/bericht.py"], cwd="/mnt/daten/beamng-ai",
                       capture_output=True, timeout=120)
    try:
        # Stream-Schutz: laeuft OBS -> FPS-Limit 45 (Luft fuer OBS), keine Himmelskamera; sonst 60
        obs = bool(subprocess.run(["pgrep", "-x", "obs"], capture_output=True).stdout)
        if game_running():
            want = 45 if obs else 60
            lua(f'if settings.getValue("fpsLimit") ~= {want} then settings.setValue("fpsLimit",{want}) settings.save() end '
                + ('if apex and commands.isFreeCamera() then apex.nacht(false) end ' if obs else '') + 'return 1', 10)
        ap = autopilot()
        if not game_running():
            gone += 1
            problem("spiel", "BeamNG laeuft nicht mehr (abgestuerzt oder beendet)")
            if ap and gone >= 2 and game_restarts < MAX_GAME_RESTARTS:
                game_restarts += 1
                restart_game("abgestuerzt"); gone = 0
            time.sleep(INTERVAL); continue
        gone = 0
        ok("spiel")
        r = lua("return apex and apex.stats() or 'APEX nicht geladen'")
        if r is None:
            hang += 1
            problem("haengt", "Spiel antwortet nicht (MCP-Timeout) - laedt es gerade oder haengt es?")
            if ap and hang >= 8 and game_restarts < MAX_GAME_RESTARTS:   # ~4 min keine Antwort
                game_restarts += 1
                restart_game("haengt"); hang = 0
            time.sleep(INTERVAL); continue
        hang = 0
        ok("haengt")
        try:
            d = json.loads(r)
        except Exception:
            problem("apex", f"APEX-Status unlesbar: {r[:120]}")
            if ap and "nicht geladen" in r:
                log(f"AUTO-START APEX: {start_training()}")
            time.sleep(INTERVAL); continue
        ok("apex")
        if d.get("mode") == "aus":
            problem("aus", "APEX ist aus (gestoppt)")
            if ap:
                log(f"AUTO-START APEX: {start_training()}")
            time.sleep(INTERVAL); continue
        ok("aus")
        perf = call("get_performance_metrics")
        fps = None
        try:
            pm = json.loads(perf)
            tot = sum(v for k, v in pm.items() if isinstance(v, float) and v < 1000 and k != "FPSLimiter")
            fps = round(1000 / tot) if tot > 0 else None
        except Exception:
            pass
        att, dist = d.get("attempt"), d.get("dist", 0)
        best = d.get("best") or {}
        log(f"Versuch #{att} | {d.get('v') or 0:.0f} km/h G{d.get('gear')} | Strecke {dist:.0f} m | "
            f"Bester #{best.get('nr','-')} {best.get('strecke','-')} m | Modell {d.get('model')} | FPS {fps}")
        if last["attempt"] == att and last["dist"] is not None and dist - last["dist"] < 5:
            problem("steht", f"Versuch #{att} kommt seit {INTERVAL}s nicht vorwaerts ({dist:.0f} m)")
            last["stuck"] += 1
            if ap and last["stuck"] >= 2:
                # erst Auto-Reset (neuer Startpunkt), nur wenn das nicht geht: APEX komplett neu starten
                r = lua('return apex.reset("steht (Waechter)")')
                if r and str(r).startswith("Reset"):
                    log(f"AUTO-RESET: {r}")
                else:
                    lua("return apex.stop()"); time.sleep(1)
                    log(f"AUTO-NEUSTART von APEX: {lua(start_lua())}")
                last["stuck"] = 0
        else:
            ok("steht"); last["stuck"] = 0
        if att != last["attempt"]:
            attempt_times.append(time.time())
        attempt_times[:] = [t for t in attempt_times if time.time() - t < 120]
        if len(attempt_times) >= 12:
            problem("crashschleife", f"{len(attempt_times)} Neustarts in 2 min - crasht staendig")
        else:
            ok("crashschleife")
        if fps is not None and fps < 12:
            problem("fps", f"FPS nur {fps}")
        else:
            ok("fps")
        last.update(attempt=att, dist=dist)
    except Exception as e:
        log(f"Waechter-Fehler: {e}")
    time.sleep(INTERVAL)
