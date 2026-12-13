# APEX – eigener KI-Fahrer fuer BeamNG, der aus Elias' Fahrten lernt

Ziel: Ein kleines neuronales Netz faehrt BeamNG selbst (Lenkung, Gas, Bremse, **manuelles Schalten**),
lernt zuerst aus Elias' Runden und wird danach auf derselben Strecke durch Selbsttraining immer schneller.
Spaeter: weitere Maps.

## Ordner
- `recordings/` – Rohdaten aus dem Spiel (CSV, 50 Hz) von `hermesRec`
- `data/`       – aufbereitete Trainingsdaten (Features + Ziele)
- `models/`     – trainierte Netze (Checkpoints)
- `src/`        – Python-Code (Aufbereitung, Training, Auswertung)
- `logs/`       – Trainings- und Rundenzeit-Logs

## Bausteine im Spiel (Userfolder `.../current/lua/ge/extensions/`)
- `hermesRec.lua`    – Fahrtenschreiber: Position, Geschwindigkeit, Richtung, Gier, Lenkung/Gas/Bremse/Kupplung,
                       Gang, Drehzahl, Getriebemodus, Schaden (50 Hz)
- `hermesDriver.lua` – regelbasierter Fahrer (Route aus Navgraph, Tempo-Plan, Pure Pursuit) – Basis/Fallback
- `hermesCine.lua`   – Kamerafahrten fuer Videos

## Ablauf
1. **Aufnehmen** (Hirochi Raceway, manuelles Getriebe "realistic"): 10–20 min saubere Runden.
2. **Referenzlinie** aus den Runden bauen (Mittelwert der schnellsten Runden) → Streckenfortschritt,
   Kurvenvorschau (Kruemmung der naechsten 20–200 m), Abstand zur Linie.
3. **Imitation Learning**: Netz lernt Eingaben (Lenkung, Gas, Bremse) + Schalt-Entscheidung (hoch/halten/runter).
4. **Im Spiel testen**: Netz faehrt ueber `apex.lua`, Rundenzeit + Unfaelle messen.
5. **Selbsttraining**: Reinforcement Learning ab dem Imitations-Netz (Belohnung = Fortschritt/Zeit, Strafe = Abflug/Schaden).
6. **Weitere Maps**: Features sind streckenrelativ → uebertragbar.

## Hardware
- Spiel: RTX 2060
- Training: Tesla P100 (16 GB) – LLM-Server dafuer pausieren
