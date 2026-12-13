#!/usr/bin/env python3
"""Schreibt APEX-Status fuer OBS (Textquelle 'aus Datei lesen') alle 2 s nach logs/stream.txt"""
import json, subprocess, time
B = ["python3", "/home/elias/.hermes/profiles/devteam/cache/scratch/bmcp.py"]
OUT = "/mnt/daten/beamng-ai/logs/stream.txt"
STATE = "/mnt/daten/beamng-ai/models/selftrain_state.json"
while True:
    try:
        r = subprocess.run(B + ["run_lua", json.dumps({"code": "return apex.stats()"}), "500000"], capture_output=True, text=True, timeout=10).stdout
        d = json.loads(r)
        st = json.load(open(STATE))
        best = d.get("best") or {}
        bm = max(best.get("strecke", 0), int(d.get("prog") or 0))
        txt = (f"🤖 APEX  ·  Versuch #{d.get('attempt')}  ·  Modell {d.get('model')}\n"
               f"🏆 Champion {st['champion']}  ·  Bestmarke {bm} m / 2114 m (eine Runde)\n"
               f"⚡ {d.get('v') or 0:.0f} km/h  ·  Gang {d.get('gear')}  ·  Elias' Rundenzeit: 84,2 s")
        open(OUT + ".tmp", "w").write(txt)
        subprocess.run(["mv", OUT + ".tmp", OUT])
    except Exception:
        pass
    time.sleep(2)
