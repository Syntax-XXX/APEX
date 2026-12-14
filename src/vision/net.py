"""APEX Vision - Schueler-Netz (sieht nur Kamerabild + Tacho, wie ein Mensch; laeuft in jedem Spiel).

Eingang: K=3 aufeinanderfolgende Kamerabilder 128x64 RGB (Bewegung sichtbar) + NS Tacho-Werte:
  Tempo, Drehzahl-Anteil, Gang (one-hot R,N,1..6), Tempolimit, Navi-Befehl (folgen/links/geradeaus/rechts).
Bewusst KEINE vorige Aktion als Eingang (sonst lernt das Netz 'mach weiter wie eben' statt hinzuschauen).
Ausgang: 8 Werte wie APEX: Lenkung (tanh), Gas/Bremse/Kupplung (sigmoid), Runter/Halten/Hoch (Klassen), Rueckwaerts (sigmoid).
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K, H, W = 3, 64, 128
NS = 15
GEARS = 8            # -1 (R), 0 (N), 1..6
CMDS = 4             # 0 folgen, 1 links, 2 geradeaus, 3 rechts


class Student(nn.Module):
    def __init__(self, k=K, ns=NS, width=512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3 * k, 32, 5, 2, 2), nn.ELU(),      # 32x64
            nn.Conv2d(32, 48, 3, 2, 1), nn.ELU(),         # 16x32
            nn.Conv2d(48, 64, 3, 2, 1), nn.ELU(),         # 8x16
            nn.Conv2d(64, 96, 3, 2, 1), nn.ELU(),         # 4x8
            nn.Flatten())
        n_img = 96 * (H // 16) * (W // 16)
        self.img_fc = nn.Sequential(nn.Linear(n_img, width), nn.ELU())
        self.sc_fc = nn.Sequential(nn.Linear(ns, 64), nn.ELU())
        self.head = nn.Sequential(nn.Linear(width + 64, width), nn.ELU(),
                                  nn.Linear(width, 256), nn.ELU(), nn.Linear(256, 8))
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[5] = 2.0     # Gang halten ist der Normalfall
            self.head[-1].bias[7] = -4.0    # rueckwaerts nur selten
        self.cfg = {"k": k, "ns": ns, "width": width}

    def forward(self, x, scal):
        z = torch.cat([self.img_fc(self.enc(x)), self.sc_fc(scal)], dim=1)
        return self.head(z)


def to_input(img):
    """uint8 (B, K, H, W, 3) -> float (B, 3K, H, W) in [0,1], Bildreihenfolge bleibt (aelteste zuerst)."""
    b, k, h, w, c = img.shape
    return img.permute(0, 1, 4, 2, 3).reshape(b, k * c, h, w).float() / 255.0


def scalars(t):
    s = np.zeros(NS, np.float32)
    s[0] = float(t.get("v", 0)) / 30.0
    mr = float(t.get("maxrpm", 0)) or 8000.0
    s[1] = float(t.get("rpm", 0)) / mr
    g = int(round(float(t.get("gear", 0)))) + 1
    s[2 + min(max(g, 0), GEARS - 1)] = 1.0
    s[10] = float(t.get("cap", 30)) / 100.0
    c = int(round(float(t.get("cmd", 0))))
    s[11 + (c if 0 <= c < CMDS else 0)] = 1.0
    return s


def label(t):
    sh = int(round(float(t.get("t_sh", 0))))
    oh = [0.0, 0.0, 0.0]
    oh[min(max(sh, -1), 1) + 1] = 1.0
    return np.array([t["t_st"], t["t_th"], t["t_br"], t["t_cl"], *oh, t["t_rv"]], np.float32)


def label_exec(t):
    """Label = was APEX (Sensor-Netz + Regeln) in diesem Moment tatsaechlich gemacht hat (Mitlern-Modus)."""
    return label({"t_st": t["x_st"], "t_th": t["x_th"], "t_br": t["x_br"], "t_cl": t["x_cl"],
                  "t_sh": t["x_sh"], "t_rv": t["x_rv"]})


def act(o):
    o = torch.as_tensor(np.asarray(o, np.float32) if not torch.is_tensor(o) else o).float().reshape(-1)
    return {"st": float(torch.tanh(o[0])), "th": float(torch.sigmoid(o[1])), "br": float(torch.sigmoid(o[2])),
            "cl": float(torch.sigmoid(o[3])), "sh": int(torch.argmax(o[4:7])) - 1, "rv": float(torch.sigmoid(o[7]))}


ST_W = 20.0                                   # Lenkung zaehlt am meisten (so genau wie moeglich)
SH_W = torch.tensor([5.0, 1.0, 5.0])          # Schalten ist selten -> hoeher gewichten


def bc_loss(o, lab, w=None):
    """Nachahmung des Fahrlehrers. o: (B,8) roh, lab: (B,8) wie label(). w: Gewicht je Beispiel."""
    def red(x):
        return (x * w).sum() / w.sum() if w is not None else x.mean()
    parts = {
        "st": red((torch.tanh(o[:, 0]) - lab[:, 0]) ** 2) * ST_W,
        "th": red(F.binary_cross_entropy_with_logits(o[:, 1], lab[:, 1], reduction="none")),
        "br": red(F.binary_cross_entropy_with_logits(o[:, 2], lab[:, 2], reduction="none")),
        "cl": red(F.binary_cross_entropy_with_logits(o[:, 3], lab[:, 3], reduction="none")),
        "sh": red(F.cross_entropy(o[:, 4:7], lab[:, 4:7].argmax(1), weight=SH_W.to(o.device), reduction="none")),
        "rv": red(F.binary_cross_entropy_with_logits(o[:, 7], lab[:, 7], reduction="none",
                                                     pos_weight=torch.tensor(5.0, device=o.device))),
    }
    return sum(parts.values()), {k: float(v) for k, v in parts.items()}


def save(model, path, meta=None):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "meta": meta or {}}, tmp)
    os.replace(tmp, path)                      # atomar: der Fahrer liest nie eine halbe Datei


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    m = Student(**d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    m.eval()
    return m, d.get("meta", {})
