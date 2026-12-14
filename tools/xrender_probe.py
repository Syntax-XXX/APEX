"""Machbarkeitstest: Fensterbild per XComposite holen, per XRender auf der GPU verkleinern, nur das kleine Bild lesen."""
import subprocess
import sys
import time

import numpy as np
import xcffib
import xcffib.composite
import xcffib.render
import xcffib.xproto

wid = int(subprocess.run(["xdotool", "search", "--name", "^BeamNG.drive - "], capture_output=True, text=True).stdout.split()[0])
conn = xcffib.connect()
comp = conn(xcffib.composite.key)
render = conn(xcffib.render.key)
print("Composite", comp.QueryVersion(0, 4).reply().minor_version, "Render", render.QueryVersion(0, 11).reply().minor_version)
geo = conn.core.GetGeometry(wid).reply()
print("Fenster", wid, geo.width, geo.height, "Tiefe", geo.depth)
attrs = conn.core.GetWindowAttributes(wid).reply()
comp.RedirectWindow(wid, xcffib.composite.Redirect.Automatic, is_checked=True).check()
pix = conn.generate_id()
comp.NameWindowPixmap(wid, pix, is_checked=True).check()
fmts = render.QueryPictFormats().reply()
vis_fmt = None
for sc in fmts.screens:
    for d in sc.depths:
        for v in d.visuals:
            if v.visual == attrs.visual:
                vis_fmt = v.format
fmt24 = [f.id for f in fmts.formats if f.depth == 24 and f.type == xcffib.render.PictType.Direct][0]
print("Format Fenster", vis_fmt, "24bit", fmt24)
src = conn.generate_id()
render.CreatePicture(src, pix, vis_fmt or fmt24, 0, [], is_checked=True).check()
W2, H2 = int(sys.argv[1]) if len(sys.argv) > 1 else 512, int(sys.argv[2]) if len(sys.argv) > 2 else 256
root = conn.get_setup().roots[0].root
dpix = conn.generate_id()
conn.core.CreatePixmap(24, dpix, root, W2, H2, is_checked=True).check()
dst = conn.generate_id()
render.CreatePicture(dst, dpix, fmt24, 0, [], is_checked=True).check()
def fx(v):
    return int(round(v * 65536))
sx, sy = geo.width / W2, geo.height / H2
render.SetPictureTransform(src, xcffib.render.TRANSFORM.synthetic(fx(sx), 0, 0, 0, fx(sy), 0, 0, 0, fx(1)), is_checked=True).check()
qf = render.QueryFilters(pix).reply()
names = [s.name.to_string() if hasattr(s.name, "to_string") else bytes(s.name).decode() for s in qf.filters]
print("Filter:", names)
filt = sys.argv[3] if len(sys.argv) > 3 else "bilinear"
import io, struct
def set_filter(pict, name):
    # eigene Anfrage: xcffib haengt immer 4 Fuellbytes an (werden als Filter-Parameter gelesen -> BadMatch)
    nb = name.encode()
    buf = io.BytesIO()
    buf.write(struct.pack("=xx2xIH2x", pict, len(nb)))
    buf.write(nb + b"\0" * (-len(nb) % 4))
    return render.send_request(30, buf, is_checked=True)
set_filter(src, filt).check()
ts = []
for i in range(60):
    t = time.perf_counter()
    render.Composite(xcffib.render.PictOp.Src, src, 0, dst, 0, 0, 0, 0, 0, 0, W2, H2)
    img = conn.core.GetImage(xcffib.xproto.ImageFormat.ZPixmap, dpix, 0, 0, W2, H2, 0xFFFFFFFF).reply()
    a = np.frombuffer(bytes(img.data.buf()) if hasattr(img.data, "buf") else bytes(img.data), np.uint8).reshape(H2, W2, 4)
    ts.append(time.perf_counter() - t)
print(f"pro Bild: Median {np.median(ts) * 1000:.2f} ms, max {max(ts) * 1000:.2f} ms | Mittelwert Pixel {a[:, :, :3].mean():.1f}, Streuung {a[:, :, :3].std():.1f}")
import cv2
cv2.imwrite("/home/elias/.hermes/profiles/devteam/cache/scratch/xr.png", a[:, :, :3])
