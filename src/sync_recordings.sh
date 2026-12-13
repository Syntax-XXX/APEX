#!/bin/bash
# Holt neue Aufnahmen aus dem BeamNG-Userfolder ins Projekt
SRC="$HOME/.local/share/BeamNG/BeamNG.drive/current/hermes_rec"
DST="/mnt/daten/beamng-ai/recordings"
mkdir -p "$DST"
rsync -a --ignore-existing "$SRC"/*.csv "$DST"/ 2>/dev/null
ls -la "$DST"
