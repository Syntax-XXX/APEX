"""APEX Vision Trainer: lernt dauerhaft aus allen aufgezeichneten Fahrten.

DAgger ("Fahrlehrer sitzt daneben"): an JEDEM Bild steht, was der Fahrlehrer (privilegiert, kennt Karte/Spur)
gemacht haette - auch an Stellen, an die nur der Schueler selbst geraten ist (Fehler -> wie komme ich zurueck).
Momente, in denen der Schueler selbst gefahren ist, zaehlen doppelt (genau dort lernt er am meisten).
Start:  .venv/bin/python -u src/vision/train.py
"""
import json
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import augment, net, store  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VD = Path(os.environ.get("APEX_VISION_DIR", ROOT / "vision"))
EPS = VD / "episodes"
MD = VD / "models"
LOGF = Path(os.environ.get("APEX_VISION_LOG", ROOT / "logs" / "vision.log"))
DEV = os.environ.get("APEX_VISION_DEV") or ("cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))
BATCH = int(os.environ.get("APEX_VISION_BATCH", 128))      # 320x160-Bilder: 128 je Schritt (P100 teilt mit APEX)
LR = 3e-4
MIN_SAMPLES = int(os.environ.get("APEX_VISION_MIN", 1500))   # erst ab ~2 min Fahrt trainieren
SAVE_EVERY = float(os.environ.get("APEX_VISION_SAVE", 90))  # s: neues Modell fuer den Fahrer
SNAP_EVERY = 1800           # s: Sicherung
KEEP_SNAPS = 8
MAX_BYTES = 25_000_000_000   # Bildspeicher max. 25 GB (~3 h Fahrt bei 320x160), aelteste Fahrten zuerst weg
SHIFT = max(4, round(4 * net.W / 128))                  # Verschiebung beim Verfremden mit der Bildgroesse skalieren
WARM = VD / "models_128x64" / "student_latest.pt"       # altes kleines Netz: Faltungs-Filter als Startwert
STUDENT_W = 2.0
# Lernschritte/s begrenzen: die P100 teilt sich mit dem TD3-Trainer; ungebremst bekam der nur noch 2 Schritte/s.
# 6 x 128 Bilder/s = jedes neue Kamerabild wird im Schnitt trotzdem ~50x gelernt
MAX_RATE = float(os.environ.get("APEX_VISION_MAX_RATE", 6))
STOP = False


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOGF.parent.mkdir(exist_ok=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


DSH = {}                    # aktueller Datensatz (wird nach dem Aufraeumen ersetzt)


def batches(rng, q):
    while not STOP:
        ds = DSH.get("ds")
        if ds is None or ds.n_samples < MIN_SAMPLES:
            time.sleep(1.0)
            continue
        try:
            q.put(ds.sample(BATCH, rng), timeout=1.0)
        except queue.Full:
            pass


@torch.no_grad()
def check(model, ds, n=512):
    """Uebereinstimmung mit dem Fahrlehrer auf der neuesten Fahrt (ohne Verfremdung)."""
    if not ds.episodes:
        return None
    e = ds.episodes[-1]
    T = len(e["scal"])
    if T < net.K + 10:
        return None
    ts = np.linspace(net.K - 1, T - 1, min(n, T - net.K + 1)).astype(int)
    outs = []
    for i in range(0, len(ts), 64):        # in Haeppchen: 512 Bilder 320x160 auf einmal = 0,9 GB (GPU teilt mit APEX)
        tt = ts[i:i + 64]
        img = np.stack([e["frames"][t - net.K + 1:t + 1] for t in tt])
        x = net.to_input(torch.from_numpy(img).to(DEV))
        outs.append(model(x, torch.from_numpy(e["scal"][tt]).to(DEV)).cpu())
    o = torch.cat(outs)
    lab = torch.from_numpy(e["label"][ts])
    st = (torch.tanh(o[:, 0]) - lab[:, 0]).abs().mean().item()
    th = (torch.sigmoid(o[:, 1]) - lab[:, 1]).abs().mean().item()
    br = (torch.sigmoid(o[:, 2]) - lab[:, 2]).abs().mean().item()
    sh = (o[:, 4:7].argmax(1) == lab[:, 4:7].argmax(1)).float().mean().item()
    return {"st": st, "th": th, "br": br, "sh": sh, "ep": e["name"]}


def main():
    global STOP
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 10)     # wie der Dauer-Trainer: Spiel + Kamera-Fahrer haben Vorrang,
    except OSError:                                # und beide Trainer teilen sich die CPU fair
        pass
    signal.signal(signal.SIGTERM, lambda *a: globals().__setitem__("STOP", True))
    EPS.mkdir(parents=True, exist_ok=True)
    MD.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    latest = MD / "student_latest.pt"
    if latest.exists():
        model, meta = net.load(latest, DEV)
        step = int(meta.get("step", 0))
        log(f"VISION-TRAINER: Schueler geladen (Schritt {step})")
    else:
        model, step = net.Student().to(DEV), 0
        log(f"VISION-TRAINER: neuer Schueler ({net.W}x{net.H})")
        if WARM.exists():
            try:
                old = torch.load(WARM, map_location=DEV, weights_only=False)["state"]
                own = model.state_dict()
                take = {k: v for k, v in old.items() if k.startswith("enc.") and k in own and own[k].shape == v.shape}
                model.load_state_dict(take, strict=False)
                log(f"Startwerte: {len(take) // 2} Faltungs-Schichten vom alten 128x64-Netz uebernommen")
            except Exception as ex:
                log(f"WARNUNG: alte Startwerte nicht ladbar: {ex!r}")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    ds = store.Dataset(EPS, K=net.K, H=net.H, W=net.W)
    ds.refresh()
    DSH["ds"] = ds
    log(f"Daten: {len(ds.episodes)} Fahrten, {ds.n_samples} Bilder | Geraet {DEV}")
    q = queue.Queue(maxsize=6)
    for i in range(2):
        threading.Thread(target=batches, args=(np.random.default_rng(1000 + i), q), daemon=True).start()
    gen = torch.Generator().manual_seed(int(time.time()))
    t_save = t_snap = t_ref = t_rep = time.time()
    t_prune = 0.0
    acc, n_acc, t_rate, s_rate = {}, 0, time.time(), step
    t_pace = time.time()
    while not STOP:
        if MAX_RATE > 0:                             # Tempo-Bremse (GPU fuer den Dauer-Trainer frei lassen)
            t_pace += 1.0 / MAX_RATE
            wait = t_pace - time.time()
            if wait > 0:
                time.sleep(wait)
            else:
                t_pace = time.time()
        now = time.time()
        if now - t_ref > 20:
            t_ref = now
            n0 = len(ds.episodes)
            ds.refresh()
            if len(ds.episodes) > n0:
                log(f"neue Fahrten: {len(ds.episodes) - n0} -> {len(ds.episodes)} Fahrten, {ds.n_samples} Bilder")
        if now - t_prune > 600:
            t_prune = now
            gone = store.prune(EPS, MAX_BYTES)
            if gone:
                log(f"Speicher: {len(gone)} alte Fahrten geloescht (max {MAX_BYTES / 1e9:.0f} GB)")
                ds = store.Dataset(EPS, K=net.K, H=net.H, W=net.W)
                ds.refresh()
                DSH["ds"] = ds
        try:
            b = q.get(timeout=2.0)
        except queue.Empty:
            continue
        x = net.to_input(torch.from_numpy(b["img"]).to(DEV, non_blocking=True))
        x = augment.augment(x, gen, max_shift=SHIFT)
        s = torch.from_numpy(b["scal"]).to(DEV)
        lab = torch.from_numpy(b["label"]).to(DEV)
        w = torch.from_numpy(np.where(b["teacher"] > 0, 1.0, STUDENT_W).astype(np.float32)).to(DEV)
        loss, parts = net.bc_loss(model(x, s), lab, w)
        if not torch.isfinite(loss):
            log("WARNUNG: Verlust nicht endlich - Schritt uebersprungen")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v
        n_acc += 1
        if now - t_save > SAVE_EVERY:
            t_save = now
            model.eval()
            try:
                c = check(model, ds)
            except torch.OutOfMemoryError:            # Kontrolle ist Nebensache - Training laeuft weiter
                torch.cuda.empty_cache()
                c = None
                log("WARNUNG: Kontrolle uebersprungen (GPU-Speicher knapp)")
            model.train()
            rate = (step - s_rate) / max(1e-6, now - t_rate)
            t_rate, s_rate = now, step
            avg = {k: v / max(1, n_acc) for k, v in acc.items()}
            acc, n_acc = {}, 0
            meta = {"step": step, "time": now, "check": c, "loss": avg, "samples": ds.n_samples}
            net.save(model, MD / "student_latest.pt", meta)
            (VD / "train_status.json").write_text(json.dumps({**meta, "rate": rate}))
            cs = (f" | Lehrer-Abweichung Lenkung {c['st']:.3f}, Gas {c['th']:.2f}, Bremse {c['br']:.2f}, Gang {c['sh']:.0%}"
                  if c else "")
            log(f"Schritt {step} ({rate:.0f}/s) Verlust " + " ".join(f"{k} {v:.3f}" for k, v in avg.items()) + cs)
        if now - t_snap > SNAP_EVERY:
            t_snap = now
            net.save(model, MD / f"student_{step:08d}.pt", {"step": step})
            snaps = sorted(MD.glob("student_0*.pt"))
            for p in snaps[:-KEEP_SNAPS]:
                p.unlink()
    net.save(model, MD / "student_latest.pt", {"step": step, "time": time.time()})
    log(f"VISION-TRAINER beendet (gespeichert, Schritt {step})")


if __name__ == "__main__":
    main()
