"""Pruefungs-Loop: APEX faehrt mit Sensoren und trainiert, das Kamera-Netz lernt mit (Phase "watch").
Alle 40 min faehrt das Kamera-Netz pur (Phase "exam", 2 Fahrten, ohne Stuetzraeder/Fahrlehrer, wird nicht aufgezeichnet).
Bestanden = beide Fahrten >= 1500 m, kein Crash, Spur im Schnitt <= 0.5 m neben der Mitte, >= 85 % in der Spur.
Nicht bestanden -> zurueck zu "watch", naechste Pruefung in 40 min. Bestanden -> Phase "drive" fuer immer
(ab da faehrt das Kamera-Netz und lernt weiter, Fahrlehrer nur noch anteilig)."""
import os

EVERY = float(os.environ.get("APEX_VISION_EXAM_EVERY", 40 * 60))
RUNS = 2
PASS = {"dist": 1500, "lat": 0.5, "lane": 0.85}
MAX_CLOCK = 360            # s Spielzeit: wer bis dahin keine 1500 m schafft, faellt durch (bei 30 km/h ~3 min noetig)
# Wechsel-Modus (rotate > 0 s, steht in exam.json): abwechselnd "drive" (Kamera-Netz faehrt + lernt, Fahrlehrer-Plan)
# und "watch" (APEX faehrt mit Sensoren + trainiert, Kamera-Netz lernt mit), je rotate Sekunden - statt Pruefungen
ROTATE = float(os.environ.get("APEX_VISION_ROTATE", 0))


class ExamLoop:
    def __init__(self, state=None, now=0.0):
        st = state or {}
        self.phase = st.get("phase", "watch")
        self.next_exam = st.get("next_exam", now + EVERY)
        self.runs = list(st.get("runs", []))
        self.history = list(st.get("history", []))
        self.passed_at = st.get("passed_at")
        self.rotate = float(st.get("rotate", ROTATE) or 0)
        self.switch_at = st.get("switch_at", now + self.rotate)

    def passed(self, e):
        return (e["crashes"] == 0 and e["dist"] >= PASS["dist"] and e["lat_mean"] <= PASS["lat"]
                and e["lane_frac"] >= PASS["lane"])

    def tick(self, now, model_ready):
        if self.rotate > 0:
            if self.phase in ("watch", "drive") and now >= self.switch_at and (self.phase == "drive" or model_ready):
                self.phase = "drive" if self.phase == "watch" else "watch"
                self.switch_at = now + self.rotate
                return "switch"
            return None
        if self.phase == "watch" and model_ready and now >= self.next_exam:
            self.phase, self.runs = "exam", []
            return "exam"
        return None

    def abort(self, t):
        """waehrend einer Pruefungsfahrt: sofort beenden? (Grund) - spart Zeit, Ergebnis steht fest"""
        if t.get("crash", 0) > 0:
            return "Pruefung nicht bestanden (Crash)"
        if t.get("prog", 0) >= PASS["dist"]:
            return "Pruefung bestanden"
        if t.get("clock", 0) > MAX_CLOCK:
            return "Pruefung nicht bestanden (zu langsam)"
        return None

    def report(self, e, now):
        if self.phase != "exam":
            return None
        ok = self.passed(e)
        self.runs.append({"dist": round(float(e["dist"])), "crashes": int(e["crashes"]), "lat": round(float(e["lat_mean"]), 2),
                          "lane": round(float(e["lane_frac"]), 2), "passed": ok, "reason": e.get("reason", "")})
        if not ok:
            self.history = (self.history + [{"time": now, "passed": False, "runs": self.runs}])[-30:]
            self.phase, self.next_exam = "watch", now + EVERY
            return "watch"
        if len(self.runs) >= RUNS:
            self.history = (self.history + [{"time": now, "passed": True, "runs": self.runs}])[-30:]
            self.phase, self.passed_at = "drive", now
            return "drive"
        return None

    def to_dict(self):
        return {"phase": self.phase, "next_exam": self.next_exam, "runs": list(self.runs),
                "history": list(self.history), "passed_at": self.passed_at, "rotate": self.rotate,
                "switch_at": self.switch_at}

    def status(self, now, wait=None):
        if self.rotate > 0 and self.phase in ("watch", "drive"):
            m = max(0, round((self.switch_at - now) / 60))
            if self.phase == "watch" and wait and now >= self.switch_at:
                return f"Wechsel-Modus: APEX faehrt, Kamera-Netz faehrt sobald bereit ({wait})"
            if self.phase == "drive":
                return f"Wechsel-Modus: Kamera-Netz faehrt + lernt | APEX wieder in {m} min"
            return f"Wechsel-Modus: APEX faehrt, Kamera-Netz lernt mit | Kamera-Netz wieder in {m} min"
        if self.phase == "exam":
            return f"PRUEFUNG laeuft: Fahrt {len(self.runs) + 1}/{RUNS} (Kamera-Netz faehrt allein)"
        if self.phase == "drive":
            return "Pruefung bestanden - das Kamera-Netz faehrt selbst"
        n = len(self.history)
        return f"naechste Pruefung in {max(0, round((self.next_exam - now) / 60))} min" + (f" ({n} bisher)" if n else "")
