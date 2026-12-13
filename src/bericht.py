"""Modul für den Morgenbericht aus Logs."""
from collections import Counter
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Regex‑Patterns (in dieser Reihenfolge ausprobiert)
# ---------------------------------------------------------------------------
RE_ATTEMPT = re.compile(
    r"^(\d{2}:\d{2}:\d{2}) Versuch fertig: (.+?) \((.+?)\) \| (\d+) m in (\d+) s \| (.+?) \| Punkte (-?\d+)$"
)
RE_CHAMPION = re.compile(
    r"^(\d{2}:\d{2}:\d{2}) NEUER CHAMPION (.+?): (\d+) vs \d+ \(alt (.+?)\)$"
)
RE_REJECTED = re.compile(
    r"^(\d{2}:\d{2}:\d{2}) Herausforderer (.+?) verworfen: (-?\d+) vs Champion (-?\d+)$"
)
RE_SPEED = re.compile(
    r"^(\d{2}:\d{2}:\d{2}) Lehrplan: Tempolimit jetzt (\d+) km/h$"
)


def parse_log(lines: list[str]) -> dict:
    """Log‑Zeilen parsen und ein Dict mit den Schlüsseln attempts, champions,
    rejected, speed_limits zurückliefern.

    Geforderte Formate (exakt):
      HH:MM:SS Versuch fertig: <model> (<role>) | <dist> m in <secs> s | <reason> | Punkte <score>
      HH:MM:SS NEUER CHAMPION <model>: <score> vs <x> (alt <old>)
      HH:MM:SS Herausforderer <model> verworfen: <score> vs Champion <champ_score>
      HH:MM:SS Lehrplan: Tempolimit jetzt <kmh> km/h
    Alle anderen Zeilen werden ignoriert.
    """
    attempts = []
    champions = []
    rejected = []
    speed_limits = []

    for line in lines:
        m = RE_ATTEMPT.match(line)
        if m:
            attempts.append(
                {
                    "time": m.group(1),
                    "model": m.group(2).strip(),
                    "role": m.group(3).strip(),
                    "dist": int(m.group(4)),
                    "secs": int(m.group(5)),
                    "reason": m.group(6).strip(),
                    "score": int(m.group(7)),
                }
            )
            continue
        m = RE_CHAMPION.match(line)
        if m:
            champions.append(
                {
                    "time": m.group(1),
                    "model": m.group(2).strip(),
                    "score": int(m.group(3)),
                    "old": m.group(4).strip(),
                }
            )
            continue
        m = RE_REJECTED.match(line)
        if m:
            rejected.append(
                {
                    "time": m.group(1),
                    "model": m.group(2).strip(),
                    "score": int(m.group(3)),
                    "champ_score": int(m.group(4)),
                }
            )
            continue
        m = RE_SPEED.match(line)
        if m:
            speed_limits.append(
                {"time": m.group(1), "kmh": int(m.group(2))}
            )
            continue
        # alle anderen Zeilen werden einfach ignoriert

    return {
        "attempts": attempts,
        "champions": champions,
        "rejected": rejected,
        "speed_limits": speed_limits,
    }


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def summary(d: dict) -> dict:
    """Aus dem Log‑Dict ein kurzes Statistik‑Dict errechnen."""
    attempts = d["attempts"]
    n_attempts = len(attempts)

    # beste Distanz und zugehöriges Modell
    if attempts:
        best = max(attempts, key=lambda a: a["dist"])
        best_dist = best["dist"]
        best_model = best["model"]
    else:
        best_dist = 0
        best_model = None

    # Gründe zählen
    reasons: dict[str, int] = {}
    if attempts:
        reasons = dict(Counter(a["reason"] for a in attempts))

    n_new_champions = len(d["champions"])
    n_rejected = len(d["rejected"])
    last_champion = d["champions"][-1]["model"] if d["champions"] else None

    # Durchschnittliche Distanz erste vs zweite Hälfte
    half = n_attempts // 2
    firstHalf = attempts[:half]
    secondHalf = attempts[half:]

    def mean_dist(lst):
        if not lst:
            return 0.0
        return sum(a["dist"] for a in lst) / len(lst)

    avg_first = mean_dist(firstHalf)
    avg_second = mean_dist(secondHalf)

    return {
        "n_attempts": n_attempts,
        "best_dist": best_dist,
        "best_model": best_model,
        "reasons": reasons,
        "n_new_champions": n_new_champions,
        "n_rejected": n_rejected,
        "last_champion": last_champion,
        "avg_dist_first_half": avg_first,
        "avg_dist_second_half": avg_second,
    }


# ---------------------------------------------------------------------------
# write_report
# ---------------------------------------------------------------------------
def write_report(log_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """Log‑Datei lesen, Grafik und Markdown‑Report erzeugen.

    Gibt (md_path, png_path) zurück.
    """
    lines = log_path.read_text(encoding="utf-8").splitlines()
    # nur ab der letzten Nacht-Startmarke auswerten (falls vorhanden)
    marks = [i for i, l in enumerate(lines) if "=== NACHT-START ===" in l]
    if marks:
        lines = lines[marks[-1]:]
    log = parse_log(lines)
    s = summary(log)

    # ---------------------------------------------------------------
    # Grafik erzeugen
    # ---------------------------------------------------------------
    n = s["n_attempts"]
    dists = [a["dist"] for a in log["attempts"]]

    # Rolling mean (Fenster 20)
    if n >= 20:
        # numpy convolve für gleichmäßiges Moving average
        window = np.ones(20) / 20
        roll = np.convolve(dists, window, mode="valid")
        roll_x = np.arange(20, n + 1)  # start bei Versuch 20
    else:
        roll = np.array(dists)
        roll_x = np.arange(1, n + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Links: Distanz pro Versuch (Scatter) + Rolling Mean
    ax1.scatter(range(1, n + 1), dists, s=20, label="Distanz")
    if n >= 20:
        ax1.plot(roll_x, roll, color="orange", label="Rolling mean (20)")
    else:
        # wenn zu wenig Daten, Linie durch Punkte ziehen
        ax1.plot(range(1, n + 1), dists, color="orange", label="Daten zu wenig")
    ax1.set_xlabel("Versuchs‑Index")
    ax1.set_ylabel("Distanz (m)")
    ax1.set_title("Distanz pro Versuch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Rechts: horizontales Balkendiagramm der Gründe
    reasons = s["reasons"]
    if reasons:
        labels = list(reasons.keys())
        values = list(reasons.values())
        ax2.barh(labels, values, color="steelblue")
    ax2.set_xlabel("Anzahl")
    ax2.set_title("Häufigkeit der Gründe")
    # Ensure layout fits
    fig.tight_layout()

    png_path = out_dir / "bericht.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=100)
    plt.close(fig)

    # ---------------------------------------------------------------
    # Markdown‑Report schreiben
    # ---------------------------------------------------------------
    md_lines = [
        "# Morgenbericht",
        "",
        f"- Anzahl Versuche: {s['n_attempts']}",
        f"- Beste Distanz: {s['best_dist']} m (Modell: {s['best_model']})",
        "",
        "- Neue Champions:",
    ]
    for ch in log["champions"]:
        md_lines.append(f"  - {ch['time']}: {ch['model']} (Score {ch['score']})")
    md_lines += [
        "",
        "- Verworfene Herausforderer:",
        f"  - Anzahl: {s['n_rejected']}",
        "",
        "- Gründe (Versuche):",
    ]
    for reason, count in s["reasons"].items():
        md_lines.append(f"  - {reason}: {count}")
    md_lines += [
        "",
        "- Durchschnittliche Distanz",
        f"  - Erste Hälfte (erste {s['n_attempts'] // 2} Versuche): {s['avg_dist_first_half']:.1f} m",
        f"  - Zweite Hälfte (restliche Versuche): {s['avg_dist_second_half']:.1f} m",
    ]

    md_text = "\n".join(md_lines)
    md_path = out_dir / "bericht.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    return md_path, png_path


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path

    md, png = write_report(Path("logs/selftrain.log"), Path("logs"))
    print(md)
    print(png)