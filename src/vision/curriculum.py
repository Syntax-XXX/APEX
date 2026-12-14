"""Fahrlehrer-Plan (Curriculum) wie in der Fahrschule:

- Start mit Tempolimit 30 km/h, Fahrlehrer faehrt anfangs alles (beta = 1.0 = Anteil der Zeit, die der Lehrer faehrt).
- Saubere Uebungsfahrt (kein Crash, nicht von der Strasse, >= 90 % in der Spur) -> Lehrer-Anteil -10 %, sonst +10 % (max 90 %).
- Pruefungsfahrten (Lehrer 0 %) erst wenn der Schueler mind. die Haelfte selbst faehrt, dann nach je 2 Uebungsfahrten.
- Bestanden: 1500 m ohne Crash, Spur im Schnitt <= 0.4 m genau, >= 95 % der Zeit in der Spur.
- 3 bestandene Pruefungen in Folge -> +10 km/h (bis 130), Lehrer wieder 30 %.
- 6 Pruefungen in Folge unter 300 m -> eine Stufe zurueck, Lehrer 50 %.
"""

MAX_CAP = 130
MIN_CAP = 30
STEP = 10
EVAL_DIST = 1500
FAIL_PREFIXES = ("Crash", "Abflug", "von der Strasse", "weit weg", "falsche", "Wrack", "Ueberschlag",
                 "festgefahren", "festgesteckt", "steht", "zu langsam")
DEFAULTS = {"cap": MIN_CAP, "beta": 1.0, "since_eval": 0, "pass_streak": 0, "bad_evals": 0, "episodes": 0, "evals": [],
            "pure": False}
# pure = True: der Fahrlehrer greift NIE ein (beta immer 0) - das Kamera-Netz faehrt allein und lernt aus den
# Lehrer-Vorgaben fuer genau die Situationen, in die es sich selbst gebracht hat (DAgger)


class Coach:
    def __init__(self, state=None):
        st = dict(DEFAULTS)
        st["evals"] = []
        st.update(state or {})
        self.cap = st["cap"]
        self.beta = st["beta"]
        self.since_eval = st["since_eval"]
        self.pass_streak = st["pass_streak"]
        self.bad_evals = st["bad_evals"]
        self.episodes = st["episodes"]
        self.evals = list(st["evals"])
        self.pure = bool(st.get("pure", False))
        if self.pure:
            self.beta = 0.0

    def eval_dist(self):
        return EVAL_DIST

    def next_episode(self):
        if self.pure:
            return {"cap": self.cap, "beta": 0.0, "eval": self.since_eval >= 2}
        ev = self.beta <= 0.5 and self.since_eval >= 2
        return {"cap": self.cap, "beta": 0.0 if ev else self.beta, "eval": ev}

    def passed(self, ep):
        return (ep["crashes"] == 0 and ep["lat_mean"] <= 0.4 and ep["lane_frac"] >= 0.95
                and ep["dist"] >= self.eval_dist())

    def report(self, ep):
        self.episodes += 1
        if ep["eval"]:
            self.since_eval = 0
            ok = self.passed(ep)
            self.evals = (self.evals + [{"cap": self.cap, "dist": ep["dist"], "passed": ok}])[-50:]
            if ok:
                self.pass_streak += 1
                self.bad_evals = 0
                if self.pass_streak >= 3 and self.cap < MAX_CAP:
                    self.cap = min(MAX_CAP, self.cap + STEP)
                    self.beta = 0.0 if self.pure else 0.3
                    self.pass_streak = 0
                    return f"Stufe hoch: {self.cap} km/h"
            else:
                self.pass_streak = 0
                self.bad_evals = self.bad_evals + 1 if ep["dist"] < 300 else 0
                if self.bad_evals >= 6 and self.cap > MIN_CAP:
                    self.cap = max(MIN_CAP, self.cap - STEP)
                    self.beta = 0.0 if self.pure else 0.5
                    self.bad_evals = 0
                    return f"Stufe zurueck auf {self.cap} km/h"
            return None
        self.since_eval += 1
        clean = (ep["crashes"] == 0 and ep["lane_frac"] >= 0.9
                 and not str(ep.get("reason", "")).startswith(FAIL_PREFIXES))
        self.beta = 0.0 if self.pure else round(max(0.0, self.beta - 0.1) if clean else min(0.9, self.beta + 0.1), 2)
        return None

    def to_dict(self):
        return {"cap": self.cap, "beta": self.beta, "since_eval": self.since_eval, "pass_streak": self.pass_streak,
                "bad_evals": self.bad_evals, "episodes": self.episodes, "evals": list(self.evals), "pure": self.pure}

    def status(self):
        if self.pure:
            return f"Stufe {self.cap} km/h | Pruefungen {self.pass_streak}/3 | PUR: faehrt allein, Lehrer greift nie ein"
        return f"Stufe {self.cap} km/h | Pruefungen {self.pass_streak}/3 | Lehrer {round(self.beta * 100)}%"
