"""Gehirn-Anzeige fuer das Kamera-Netz: misst die Aktivitaet der Neuronen bei jedem Bild und schickt sie ans Spiel
(Fenster "APEX Vision Gehirn"), im selben Stil wie das Sensor-Gehirn.

Schichten: Bildmerkmale (96 Kanaele der letzten Faltung) -> Sehen (512) -> Denken 1 (512) -> Denken 2 (256) -> 8 Ausgaenge.
Je Schicht werden die wichtigsten Neuronen gezeigt (groesstes Ausgangsgewicht), dazu die Gewichte zwischen ihnen.
Pakete:  W|{json: Namen, Groessen, Gewichte zwischen den gezeigten Neuronen}   (bei jedem Modellwechsel + alle 10 s)
         N|{json: Aktivitaet 0..1 je gezeigtem Neuron, Anzahl aktiver Neuronen je Schicht, Ausgaenge, Kamerabild 32x16}
"""
import json

import cv2
import numpy as np
import torch

NAMES = ["Bildmerkmale", "Sehen", "Denken 1", "Denken 2"]
OUT_LABELS = ["Lenkung", "Gas", "Bremse", "Kupplung", "Runter", "Halten", "Hoch", "Rueckwaerts"]
N_SEL = (16, 24, 24, 24)
THUMB = (32, 16)


class BrainTap:
    def __init__(self, model, n_sel=N_SEL):
        self.m = model
        self.acts = {}
        last = max(i for i, mod in enumerate(model.enc) if isinstance(mod, torch.nn.Conv2d))   # letzte Faltung
        self.hooks = [
            model.enc[last + 1].register_forward_hook(self._hook("conv")),   # ELU nach der letzten Faltung (B, C, h, w)
            model.img_fc.register_forward_hook(self._hook("img")),       # (B, 512)
            model.head[1].register_forward_hook(self._hook("h1")),       # (B, 512)
            model.head[3].register_forward_hook(self._hook("h2")),       # (B, 256)
        ]
        with torch.no_grad():
            W_img = model.img_fc[0].weight.detach().float().cpu()                     # (512, 96*4*8)
            n_img, n_ch = W_img.shape[0], model.enc[last].out_channels
            W_img_c = W_img.view(n_img, n_ch, -1).sum(-1)                              # (512, 96) je Kanal
            W_h0 = model.head[0].weight.detach().float().cpu()[:, :n_img]              # (512, 512) Sehen -> Denken 1
            W_h2 = model.head[2].weight.detach().float().cpu()                         # (256, 512)
            W_o = model.head[4].weight.detach().float().cpu()                          # (8, 256)
            imp = [W_img_c.abs().sum(0), W_h0.abs().sum(0), W_h2.abs().sum(0), W_o.abs().sum(0)]
            self.sel = [torch.argsort(v, descending=True)[:n].sort().values for v, n in zip(imp, n_sel)]
            s = self.sel
            mats = [W_img_c[s[1]][:, s[0]].T, W_h0[s[2]][:, s[1]].T, W_h2[s[3]][:, s[2]].T, W_o[:, s[3]].T]
            self.w = [(m / max(1e-6, float(m.abs().max()))).numpy() for m in mats]       # je Matrix auf +-1 normiert
        self.sizes = [n_ch, n_img, W_h0.shape[0], W_h2.shape[0], W_o.shape[0]]
        self.runmax = [1e-3] * 4

    def _hook(self, key):
        def f(_mod, _inp, out):
            self.acts[key] = out.detach()
        return f

    def close(self):
        for h in self.hooks:
            h.remove()

    def weights_packet(self):
        # Gewichte als ganze Zahlen -9..9 (LuaSocket liest UDP-Pakete nur bis 8192 Bytes)
        d = {"names": NAMES, "out": OUT_LABELS, "sizes": self.sizes, "n": [len(s) for s in self.sel], "q": 9,
             "w": [np.round(m * 9).astype(int).tolist() for m in self.w]}
        return ("W|" + json.dumps(d, separators=(",", ":"))).encode()

    def acts_packet(self, out_act, img_rgb):
        """nach model(x, s) aufrufen. out_act: dict aus net.act(); img_rgb: (H, W, 3) uint8 Kamerabild."""
        if not all(k in self.acts for k in ("conv", "img", "h1", "h2")):
            return None
        layers = [self.acts["conv"][0].mean(dim=(1, 2)), self.acts["img"][0], self.acts["h1"][0], self.acts["h2"][0]]
        a, on = [], []
        for i, (v, s) in enumerate(zip(layers, self.sel)):
            v = v.float().cpu()
            on.append(int((v > 0).sum()))
            x = v[s].clamp(min=0)
            self.runmax[i] = max(self.runmax[i] * 0.995, float(x.max()), 1e-3)
            a.append(np.round((x / self.runmax[i]).numpy(), 2).tolist())
        o = [out_act["st"], out_act["th"], out_act["br"], out_act["cl"],
             1.0 if out_act["sh"] < 0 else 0.0, 1.0 if out_act["sh"] == 0 else 0.0, 1.0 if out_act["sh"] > 0 else 0.0,
             out_act["rv"]]
        th = cv2.resize(img_rgb, THUMB, interpolation=cv2.INTER_AREA)
        d = {"a": a, "on": on, "o": [round(float(v), 2) for v in o], "img": th.tobytes().hex(), "iw": THUMB[0], "ih": THUMB[1]}
        return ("N|" + json.dumps(d, separators=(",", ":"))).encode()
