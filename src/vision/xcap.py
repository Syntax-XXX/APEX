"""Video-Aufnahme eines Spielfensters direkt von der Grafikkarte (wie OBS): XComposite liefert das Fensterbild als
Pixmap, XRender schneidet aus und verkleinert auf der GPU, gelesen wird nur das kleine Bild (~5 ms statt 45-60 ms
fuer einen Bildschirmfoto-Grab). Spielunabhaengig: funktioniert mit jedem X11-Fenster (BeamNG, Assetto via Proton ...).

    cap = WindowCapture(window_id, crop=(top, bottom, left, right), mid=(256, 128), out=(128, 64))
    rgb = cap.grab(masks=[(x, y, w, h), ...])     # Fenster-Pixel; Bereiche (z.B. UI-Fenster) werden grau abgedeckt
"""
import io
import struct

import cv2
import numpy as np
import xcffib
import xcffib.composite
import xcffib.render
import xcffib.xproto


def _fx(v):
    return int(round(v * 65536))


class WindowCapture:
    def __init__(self, wid, crop=(0.28, 0.80, 0.08, 0.92), mid=(256, 128), out=(128, 64), filt="good"):
        self.wid, self.crop, self.mid, self.out, self.filt = int(wid), crop, mid, out, filt
        self.conn = xcffib.connect()
        self.comp = self.conn(xcffib.composite.key)
        self.render = self.conn(xcffib.render.key)
        self.comp.QueryVersion(0, 4).reply()
        self.render.QueryVersion(0, 11).reply()
        self.root = self.conn.get_setup().roots[0].root
        fmts = self.render.QueryPictFormats().reply()
        self.fmt24 = [f.id for f in fmts.formats if f.depth == 24 and f.type == xcffib.render.PictType.Direct][0]
        self.fmts = fmts
        self.pix = self.src = None
        self.geo = None
        self.rect = None                     # Pixel-Rechteck (x, y, w, h) statt Anteil-Ausschnitt (APEX-Kamera-Fenster)
        W2, H2 = mid
        self.dpix = self.conn.generate_id()
        self.conn.core.CreatePixmap(24, self.dpix, self.root, W2, H2, is_checked=True).check()
        self.dst = self.conn.generate_id()
        self.render.CreatePicture(self.dst, self.dpix, self.fmt24, 0, [], is_checked=True).check()
        self._bind()

    def _visual_format(self, visual):
        for sc in self.fmts.screens:
            for d in sc.depths:
                for v in d.visuals:
                    if v.visual == visual:
                        return v.format
        return self.fmt24

    def _set_filter(self, pict, name):
        # eigene Anfrage: xcffib haengt nach dem Namen immer 4 Fuellbytes an (Server liest sie als Parameter -> BadMatch)
        nb = name.encode()
        buf = io.BytesIO()
        buf.write(struct.pack("=xx2xIH2x", pict, len(nb)))
        buf.write(nb + b"\0" * (-len(nb) % 4))
        self.render.send_request(30, buf, is_checked=True).check()

    def _bind(self):
        """Fenster-Pixmap (neu) holen - auch nach Groessenaenderung oder wenn das Fenster neu gemappt wurde."""
        if self.src:
            self.render.FreePicture(self.src)
        if self.pix:
            self.conn.core.FreePixmap(self.pix)
        self.geo = self.conn.core.GetGeometry(self.wid).reply()
        attrs = self.conn.core.GetWindowAttributes(self.wid).reply()
        self.comp.RedirectWindow(self.wid, xcffib.composite.Redirect.Automatic, is_checked=True).check()
        self.pix = self.conn.generate_id()
        self.comp.NameWindowPixmap(self.wid, self.pix, is_checked=True).check()
        self.src = self.conn.generate_id()
        self.render.CreatePicture(self.src, self.pix, self._visual_format(attrs.visual), 0, [], is_checked=True).check()
        W, H = self.geo.width, self.geo.height
        if self.rect:
            x, y, w, h = self.rect
            self.x0, self.y0 = max(0, int(x)), max(0, int(y))
            self.cw, self.ch = max(1, min(int(w), W - self.x0)), max(1, min(int(h), H - self.y0))
        else:
            top, bottom, left, right = self.crop
            self.x0, self.y0 = int(left * W), int(top * H)
            self.cw, self.ch = int(right * W) - self.x0, int(bottom * H) - self.y0
        W2, H2 = self.mid
        sx, sy = self.cw / W2, self.ch / H2
        # Ziel-Pixel (u, v) -> Quelle (x0 + sx*u, y0 + sy*v): Ausschnitt + Verkleinern in einem Schritt auf der GPU
        t = xcffib.render.TRANSFORM.synthetic(_fx(sx), 0, _fx(self.x0), 0, _fx(sy), _fx(self.y0), 0, 0, _fx(1))
        self.render.SetPictureTransform(self.src, t, is_checked=True).check()
        self._set_filter(self.src, self.filt)

    def set_rect(self, rect):
        """genau dieses Rechteck des Fensters aufnehmen (z.B. das Bild im Fenster "APEX Kamera")."""
        rect = tuple(int(round(v)) for v in rect[:4])
        if rect != self.rect:
            self.rect = rect
            self._bind()

    def size(self):
        return self.geo.width, self.geo.height

    def grab_mid(self):
        W2, H2 = self.mid
        try:
            self.render.Composite(xcffib.render.PictOp.Src, self.src, 0, self.dst, 0, 0, 0, 0, 0, 0, W2, H2)
            img = self.conn.core.GetImage(xcffib.xproto.ImageFormat.ZPixmap, self.dpix, 0, 0, W2, H2, 0xFFFFFFFF).reply()
        except xcffib.XcffibException:
            self._bind()                      # Fenster neu/anders gross -> Pixmap neu holen, naechster Versuch
            return None
        g = self.conn.core.GetGeometry(self.wid).reply()
        if (g.width, g.height) != (self.geo.width, self.geo.height):
            self._bind()
        return np.frombuffer(img.data.buf() if hasattr(img.data, "buf") else bytes(img.data), np.uint8).reshape(H2, W2, 4)

    def to_mid(self, rect):
        """Fenster-Rechteck (x, y, w, h) -> Rechteck im mittleren Bild (fuer Abdeckungen)."""
        W2, H2 = self.mid
        x, y, w, h = rect
        u0 = (x - self.x0) * W2 / self.cw
        v0 = (y - self.y0) * H2 / self.ch
        u1 = (x + w - self.x0) * W2 / self.cw
        v1 = (y + h - self.y0) * H2 / self.ch
        return int(np.floor(u0)), int(np.floor(v0)), int(np.ceil(u1)), int(np.ceil(v1))

    def grab(self, masks=()):
        a = self.grab_mid()
        if a is None:
            return None
        bgr = np.ascontiguousarray(a[:, :, :3])
        W2, H2 = self.mid
        for r in masks:
            u0, v0, u1, v1 = self.to_mid(r)
            u0, v0, u1, v1 = max(0, u0), max(0, v0), min(W2, u1), min(H2, v1)
            if u1 > u0 and v1 > v0:
                bgr[v0:v1, u0:u1] = 128
        small = cv2.resize(bgr, self.out, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(small[:, :, ::-1])

    def close(self):
        try:
            self.conn.disconnect()
        except Exception:
            pass
