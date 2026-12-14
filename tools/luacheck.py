#!/usr/bin/env python3
"""Lua-Syntaxpruefung mit LuaJIT (wie BeamNG) ohne Ausfuehren: tools/luacheck.py datei.lua [...]"""
import sys
try:
    from lupa import luajit21 as lupa
except ImportError:
    import lupa
rt = lupa.LuaRuntime()
chk = rt.eval("function(src, name) local f, err = loadstring(src, name) if f then return 'ok' end return err end")
bad = 0
for p in sys.argv[1:]:
    r = chk(open(p, encoding="utf-8", errors="replace").read(), "@" + p)
    print(("OK   " if r == "ok" else "FEHLER ") + (p if r == "ok" else r))
    bad += r != "ok"
sys.exit(1 if bad else 0)
