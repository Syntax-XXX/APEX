#!/bin/bash
# Zeigt APEX-Status alle 3 s (N Mal)
B="python3 /mnt/daten/beamng-ai/tools/bmcp.py"
for i in $(seq 1 ${1:-15}); do sleep 3; $B run_lua '{"code":"return apex.stats()"}' | python3 -c "
import json,sys
r=sys.stdin.read().strip()
try: d=json.loads(r)
except Exception: print(r[:300]); sys.exit()
b=d.get('best') or {}
print(f\"#{d.get('attempt')} t={d.get('t',0):5.1f}s {d.get('v') or 0:5.0f} km/h G{d.get('gear')} {d.get('rpm') or 0:5.0f}rpm st={d.get('st') or 0:+.2f} gas={d.get('th') or 0:.2f} br={d.get('br') or 0:.2f} kp={d.get('cl') or 0:.2f} netz/regel={d.get('netShifts',0)}/{d.get('ruleShifts',0)} weg={d.get('dist',0):.0f}m | best #{b.get('nr','-')} {b.get('strecke','-')}m\")"; done
