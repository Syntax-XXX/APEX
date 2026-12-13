#!/usr/bin/env python3
"""APEX-Waechter: prueft alle 30 s Spiel + APEX, schreibt Log, meldet Probleme mit 'PROBLEM:'."""
import json, time, subprocess, datetime, os
B = ["python3", "/home/elias/.hermes/profiles/devteam/cache/scratch/bmcp.py"]
LOG = "/mnt/daten/beamng-ai/logs/watch.log"
INTERVAL = 30

def call(tool, args="{}"):
    try:
        r = subprocess.run(B + [tool, args, "200000"], capture_output=True, text=True, timeout=25)
        return r.stdout.strip()
    except subprocess.TimeoutExpired:
        return None

def log(msg):
    line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

last = {"attempt": None, "dist": None, "t": None}
attempt_times = []
warned = set()
def problem(key, msg):
    if key not in warned:
        warned.add(key)
        log("PROBLEM: " + msg)
def ok(key):
    if key in warned:
        warned.discard(key)
        log(f"OK wieder: {key}")

while True:
    try:
        if not subprocess.run(["pgrep", "-f", "BeamNG.drive.x64"], capture_output=True).stdout:
            problem("spiel", "BeamNG laeuft nicht mehr (abgestuerzt oder beendet)")
            time.sleep(INTERVAL); continue
        ok("spiel")
        r = call("run_lua", json.dumps({"code": "return apex and apex.stats() or 'APEX nicht geladen'"}))
        if r is None:
            problem("haengt", "Spiel antwortet nicht (MCP-Timeout) - laedt es gerade oder haengt es?")
            time.sleep(INTERVAL); continue
        ok("haengt")
        try:
            d = json.loads(r)
        except Exception:
            problem("apex", f"APEX-Status unlesbar: {r[:120]}")
            time.sleep(INTERVAL); continue
        ok("apex")
        if d.get("mode") == "aus":
            problem("aus", "APEX ist aus (gestoppt)")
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
            f"Bester #{best.get('nr','-')} {best.get('strecke','-')} m | Schalten Netz/Regel {d.get('netShifts',0)}/{d.get('ruleShifts',0)} | FPS {fps}")
        # Pruefungen
        if last["attempt"] == att and last["dist"] is not None and dist - last["dist"] < 5:
            problem("steht", f"Versuch #{att} kommt seit {INTERVAL}s nicht vorwaerts ({dist:.0f} m)")
            last["stuck"] = last.get("stuck", 0) + 1
            if last["stuck"] >= 2:   # ~60 s eingefroren -> APEX automatisch neu starten
                cur = open("/home/elias/.local/share/BeamNG/BeamNG.drive/current/apex/current.txt").read().strip()
                call("run_lua", json.dumps({"code": "return apex.stop()"}))
                time.sleep(1)
                r2 = call("run_lua", json.dumps({"code": f"return apex.start({{model='{cur}', free=true}})"}))
                log(f"AUTO-NEUSTART von APEX: {r2}")
                last["stuck"] = 0
        else:
            ok("steht"); last["stuck"] = 0
        if att != last["attempt"]:
            attempt_times.append(time.time())
        attempt_times[:] = [t for t in attempt_times if time.time() - t < 120]
        if len(attempt_times) >= 6:
            problem("crashschleife", f"{len(attempt_times)} Neustarts in 2 min - crasht staendig")
        else:
            ok("crashschleife")
        if fps is not None and fps < 12:
            problem("fps", f"FPS nur {fps} (Limit 30)")
        else:
            ok("fps")
        last.update(attempt=att, dist=dist)
    except Exception as e:
        log(f"Waechter-Fehler: {e}")
    time.sleep(INTERVAL)
