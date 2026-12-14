#!/usr/bin/env python3
"""Baut APEX Vision in apex.lua ein (Fahrlehrer-Labels + UDP zum Kamera-Schueler). Idempotent-Pruefung: bricht ab,
wenn schon eingebaut. Aufruf: python3 tools/patch_vision_lua.py <apex.lua>"""
import sys

p = sys.argv[1]
s = open(p).read()
if "APEX Vision" in s:
    print("schon eingebaut"); sys.exit(0)

R = []
# 1) Zustand + Funk (oben, damit newAttempt/checkNewModel es sehen)
R.append(("-- ---------- Lernprotokoll ----------", '''-- ---------- APEX Vision: Kamera-Schueler (Python) faehrt, Fahrlehrer hier (kennt Karte/Spur) liefert Labels ----------
local VIS = { on = false, port = 47801, peer = 47802, act = nil, actT = -1, lab = nil, cap = 30, eval = false, model = "vision" }
local VIS_NULL = { 0, 0, 0, 0, 0, 1, 0, -4 }
local function visNow() return VIS.socket and VIS.socket.gettime() or os.clock() end
local function visSend(msg) if VIS.sock then VIS.sock:sendto(msg, "127.0.0.1", VIS.peer) end end
local function visOpen()
  if VIS.sock then return true end
  local ok, socket = pcall(require, "socket")
  if not ok or not socket then log("E", "apex", "Vision: kein socket") return false end
  local s = socket.udp()
  s:settimeout(0)
  local okb, err = s:setsockname("127.0.0.1", VIS.port)
  if not okb then log("E", "apex", "Vision: Port " .. tostring(err)) s:close() return false end
  VIS.sock, VIS.socket = s, socket
  return true
end
local function visClose() if VIS.sock then VIS.sock:close() VIS.sock = nil end end
local function visPoll()
  if not VIS.sock then return end
  for _ = 1, 50 do
    local msg = VIS.sock:receive()
    if not msg then break end
    local t = msg:sub(1, 1)
    if t == "A" then
      local q = {}
      for x in msg:gmatch("[^|]+") do q[#q + 1] = x end
      if #q >= 9 then
        VIS.act = { st = tonumber(q[3]) or 0, th = tonumber(q[4]) or 0, br = tonumber(q[5]) or 0, cl = tonumber(q[6]) or 0,
                    sh = tonumber(q[7]) or 0, rv = tonumber(q[8]) or 0, teacher = (tonumber(q[9]) or 0) > 0.5 }
        VIS.actT = visNow()
      end
    elseif t == "C" then
      local cap, ev = msg:match("^C|([%d%.]+)|(%d)")
      if cap then VIS.cap = tonumber(cap); VIS.eval = ev == "1"; P.maxKmh = VIS.cap end
    elseif t == "R" then
      VIS.resetWhy = msg:sub(3)
    end
  end
end
-- ---------- Lernprotokoll ----------'''))
# 2) Versuchsende melden + abwechslungsreiche Startpunkte
R.append(('''local function newAttempt(reason)
''', '''local function newAttempt(reason)
  if VIS.on and A.n > 0 then
    visSend(string.format("E|%d|%s|%.1f|%.1f|%d", A.n, (tostring(reason or ""):gsub("|", "/")), S.prog or 0, S.t or 0, S.crashes or 0))
  end
'''))
R.append(('''    if gen ~= O.startGen or not O.starts then
      O.startGen = gen
      O.starts = pickGoodStarts(gen, 6)
    end''', '''    if gen ~= O.startGen or not O.starts then
      O.startGen = gen
      O.starts = pickGoodStarts(gen, 6)
    end
    if VIS.on and (A.n % 3 == 0 or #O.starts == 0) then O.starts = pickGoodStarts(5000 + A.n, 6) end  -- Vision: viele Orte sehen'''))
# 3) Lehrplan-Dateien duerfen Vision nicht ueberschreiben (Tempo kommt vom Fahrlehrer-Plan, Echtzeit fuer die Kamera)
R.append(('''  if P.learn and not O.testMode then be:setSimulationTimeScale(''', '''  if VIS.on then P.assist = 0; P.maxKmh = VIS.cap or 30; P.timeScale = 1; P.night = false end
  if P.learn and not O.testMode then be:setSimulationTimeScale('''))
# 4) Route: Knoten merken (fuer Navi-Befehle an Kreuzungen)
R.append(('''  if not best then return false end
  local raw, rr = {}, {}''', '''  if not best then return false end
  O.routeKeys = best
  local raw, rr = {}, {}'''))
# 5) Fahrlehrer + Telemetrie (vor onUpdate)
R.append(('''local function onUpdate(dtReal, dtSim)''', '''-- Kreuzungen der aktuellen Route (Strecke ab Routenbeginn), fuer den Navi-Befehl
local function visJunctions()
  if VIS.keysRef == O.routeKeys and VIS.pathRef == path then return end
  VIS.keysRef, VIS.pathRef, VIS.junc = O.routeKeys, path, {}
  if not O.routeKeys or ROUTE then return end
  local m = map.getMap()
  local adj = adjacency(m)
  local j0 = 1
  for _, k in ipairs(O.routeKeys) do
    local nb = 0
    for _ in pairs(adj[k] or {}) do nb = nb + 1 end
    if nb >= 3 and m.nodes[k] then
      local np = m.nodes[k].pos
      local best, bi = 1e18, nil
      for i = j0, math.min(#path, j0 + 2500) do
        local dd = (path[i] - np):squaredLength()
        if dd < best then best, bi = dd, i end
      end
      if bi and best < 100 then VIS.junc[#VIS.junc + 1] = cum[bi]; j0 = bi end
    end
  end
end
-- Navi wie im echten Auto: 0 Spur folgen, 1 links, 2 geradeaus, 3 rechts (naechste Kreuzung <= 40 m)
local function visCmd()
  visJunctions()
  if not VIS.junc then return 0 end
  local here = cum[idx] or 0
  for _, cj in ipairs(VIS.junc) do
    local d = cj - here
    if d >= 40 then break end
    if d > 0 then
      local a1, a2 = atDist(math.max(0, d - 15)), atDist(math.max(0, d - 4))
      local b1, b2 = atDist(d + 4), atDist(d + 15)
      local h1 = math.atan2(a2.y - a1.y, a2.x - a1.x)
      local h2 = math.atan2(b2.y - b1.y, b2.x - b1.x)
      local dh = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
      if dh > 0.5 then return 1 elseif dh < -0.5 then return 3 else return 2 end
    end
  end
  return 0
end
-- Aktion des Kamera-Schuelers (oder Fahrlehrer, wenn Python das will). Kein frisches Paket -> bremsen.
local function visAction()
  visPoll()
  local a = VIS.act
  if not a or visNow() - VIS.actT > 0.5 then VIS.stale, VIS.byTeacher = true, false return 0, 0, 0.6, 0, 0, 0 end
  VIS.stale = false
  if a.teacher and VIS.lab then
    VIS.byTeacher = true
    local l = VIS.lab
    return l.st, l.th, l.br, l.cl, l.sh, l.rv
  end
  VIS.byTeacher = a.teacher
  return a.st, a.th, a.br, a.cl, (a.sh > 0.5 and 1 or (a.sh < -0.5 and -1 or 0)), a.rv
end
-- Fahrlehrer: Spurmitte (Pure Pursuit + Gierdaempfung), Tempo aus Kurve/Limit/Vordermann, sanft, Schalten nach Drehzahl
local function visAfter(f, latE, v, yaw, gear, xst, xth, xbr, xcl, xsh, xrv, lat)
  local smax = clamp(7 / (v + 3), 0.25, 1)
  local tSt = clamp((O.pp or 0) + 0.08 * yaw, -smax, smax)
  local vT = (O.vlim or 30) / 3.6
  if O.lead then
    local gap = O.lead.d - 6
    if gap < math.max(4, v * 1.5) then vT = math.min(vT, math.max(0, gap * 0.5)) end
  end
  local e = vT - v
  local tTh, tBr = 0, 0
  if e > 0 then tTh = clamp(0.1 + 0.12 * e, 0, 0.7)
  elseif e > -0.8 then tTh = 0.03
  else tBr = clamp(-0.15 * (e + 0.8), 0.05, 1) end
  local rpm = E.rpm or 0
  local tSh = 0
  if not SQ and not O.launch then
    if gear >= 1 and gear < 6 and rpm > P.maxRpm * P.ruleShiftUp and v * 3.6 > 25 then tSh = 1
    elseif gear > 1 and v > 3 and rpm < 1700 then tSh = -1 end
  end
  local tCl, tRv = xcl, 0
  if O.rev then tSt, tTh, tBr, tRv = xst, xth, xbr, (O.rev.by == "Regel") and 1 or 0 end   -- Befreiung wie die Regel
  if O.launch then tTh = math.max(tTh, xth) end
  VIS.lab = { st = tSt, th = tTh, br = tBr, cl = tCl, sh = tSh, rv = tRv }
  local offLim = P.laneKeep and math.max(4, (rad[idx] or 4) + 1.5) or 10
  VIS.cmd = visCmd()
  local nums = { A.n, clock, v, rpm, P.maxRpm, gear, P.maxKmh or 0, VIS.cmd, tSt, tTh, tBr, tCl, tSh, tRv,
                 xst, xth, xbr, xcl, xsh, xrv, latE or 0, f[39] or 0, S.prog or 0, S.crashes or 0,
                 (lat or 0) > offLim and 1 or 0, VIS.byTeacher and 1 or 0 }
  local q = {}
  for i = 1, #nums do q[i] = string.format("%.4f", nums[i]) end
  local fs = {}
  for i = 1, #f do fs[i] = string.format("%.5f", f[i]) end
  visSend("T|" .. table.concat(q, ",") .. "|" .. table.concat(fs, ","))
end

local function onUpdate(dtReal, dtSim)'''))
# 6) Netz-Ausgabe durch Schueler ersetzen
R.append(('''  local f, latE = features(pos, fx, fy, vel, yaw)
  local o = forward(f)''', '''  local f, latE = features(pos, fx, fy, vel, yaw)
  local o = VIS.on and VIS_NULL or forward(f)'''))
R.append(('''  O.rvNet, O.thNet = rv, th
''', '''  if VIS.on then
    st, th, br, cl, sh, rv = visAction()
    if VIS.resetWhy and mode == "fahrt" then          -- Python: Pruefung bestanden o. ae. -> neuer Versuch
      local why = VIS.resetWhy
      VIS.resetWhy = nil
      slowT, offT, O.wrongT, O.flipT, O.wrongLaneT, O.standT = 0, 0, 0, 0, 0, 0
      O.rev, O.revN, O.stuckOut, O.blockT, O.engineDead, O.crankN = nil, 0, false, 0, false, 0
      newAttempt(why)
      O.lastReason = why
      return
    end
  end
  O.rvNet, O.thNet = rv, th
'''))
# 7) keine Zufalls-Erkundung / Gierdaempfung im Vision-Modus (der Schueler soll es selbst koennen)
R.append(('''    if not O.slide then st = st + P.yawDamp * yaw end''', '''    if not O.slide and not VIS.on then st = st + P.yawDamp * yaw end'''))
R.append(('''    if P.learn and not isEval then st = st + NZ.st end''', '''    if P.learn and not isEval and not VIS.on then st = st + NZ.st end'''))
R.append(('''    if P.learn and not isEval and not O.rev then   -- kein Zufallsgas beim Zuruecksetzen''', '''    if P.learn and not isEval and not O.rev and not VIS.on then   -- kein Zufallsgas beim Zuruecksetzen'''))
# 8) Fahrlehrer-Label + Telemetrie nach der Aktion
R.append(('''        if dlt > -5 and dlt < 30 then S.prog = (S.prog or 0) + dlt end
      end
      prevCum = c
    end
''', '''        if dlt > -5 and dlt < 30 then S.prog = (S.prog or 0) + dlt end
      end
      prevCum = c
    end
    if VIS.on then visAfter(f, latE, v, yaw, gear, st, th, br, cl, sh, O.rev and 1 or 0, lat) end
'''))
# 9) Protokoll unter eigenem Namen (nicht als Champion zaehlen)
R.append(('''(O.vlim or 999) > 15 then th = math.max(th, 0.4) end''',
          '''(O.vlim or 999) > 15 and not VIS.on then th = math.max(th, 0.4) end'''))   # kein Zwangsgas: Schueler gibt selbst Gas
R.append(('''        logLine(string.format("S,%d,%s,%.2f,%.1f,%.2f,%d,%.3f,%.3f,%.3f,%.3f,%d,", A.n, modelName, clock''',
          '''        logLine(string.format("S,%d,%s,%.2f,%.1f,%.2f,%d,%.3f,%.3f,%.3f,%.3f,%d,", A.n, VIS.on and VIS.model or modelName, clock'''))
R.append(('''    logLine(string.format("END,%d,%s,%.2f,%.1f,%s,%d", A.n, modelName,''', '''    logLine(string.format("END,%d,%s,%.2f,%.1f,%s,%d", A.n, VIS.on and VIS.model or modelName,'''))
# 10b) Kurzstatus fuers Stream-Overlay
R.append(('''    dist = S.dist, prog = S.prog, t = S.t, best = A.best and A.best.strecke or 0, night = P.night and true or false })''',
          '''    dist = S.dist, prog = S.prog, t = S.t, best = A.best and A.best.strecke or 0, night = P.night and true or false,
    vis = VIS.on and { teacher = VIS.byTeacher and true or false, stale = VIS.stale and true or false, cap = P.maxKmh, eval = VIS.eval } or nil })'''))
# 11) eigenes kompaktes Overlay oben links (ausserhalb des Kamera-Ausschnitts), statt des grossen APEX-Fensters
R.append(('''local function drawOverlay()
  if not showOverlay or mode == "aus" or not im then return end''', '''local VSF, VST = nil, -99
local CMDN = { [0] = "Spur folgen", "links", "geradeaus", "rechts" }
local function visOverlay()
  local now = os.clock()
  if now - VST > 2 then
    VST = now
    local fh = io.open("apex/vision_status.json", "r")
    if fh then local ok, d = pcall(jsonDecode, fh:read("*a")); fh:close(); if ok and d then VSF = d end end
  end
  local G, Y, Rd, Gr, C = im.ImVec4(0.3, 1, 0.4, 1), im.ImVec4(1, 0.85, 0.2, 1), im.ImVec4(1, 0.3, 0.3, 1), im.ImVec4(0.7, 0.7, 0.7, 1), im.ImVec4(0.45, 0.85, 1, 1)
  im.SetNextWindowBgAlpha(0.7)
  im.SetNextWindowPos(im.ImVec2(10, 10), im.Cond_Always)
  if im.Begin("APEX Vision", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing + im.WindowFlags_NoTitleBar) then
    local co = VSF and VSF.coach or {}
    im.TextColored(C, string.format("APEX VISION  |  lernt nur mit Kamera  |  %s Uhr", os.date("%H:%M")))
    im.Text(string.format("Stufe %d km/h   Pruefungen %d/3   Fahrlehrer-Anteil %d %%", math.floor(P.maxKmh or 0),
      co.pass_streak or 0, math.floor((co.beta or 1) * 100 + 0.5)))
    if VIS.stale then im.TextColored(Rd, "keine Verbindung zum Kamera-Fahrer (Python) - Auto bremst")
    elseif VIS.eval then im.TextColored(Y, "PRUEFUNGSFAHRT - APEX faehrt allein")
    elseif VIS.byTeacher then im.TextColored(Gr, "Fahrlehrer faehrt - APEX schaut zu und lernt")
    else im.TextColored(G, "APEX faehrt selbst (Fahrlehrer sagt nur, was er tun wuerde)") end
    im.Text(string.format("Versuch #%d   %3.0f km/h  Gang %s   %4.0f m   Crashs %d", A.n, O.v or 0, tostring(E.gear or "-"),
      S.prog or 0, S.crashes or 0))
    local l, a = VIS.lab, VIS.act
    if l and a then
      im.TextColored(Gr, string.format("Lenkung  Lehrer %+.2f  APEX %+.2f   Gas %.2f/%.2f   Bremse %.2f/%.2f", l.st, a.st, l.th, a.th, l.br, a.br))
    end
    im.TextColored(Gr, string.format("Spur %.2f m neben der Mitte   Navi: %s", math.abs(O.lat or 0), CMDN[VIS.cmd or 0] or "-"))
    local tr = VSF and VSF.train or {}
    local ck = tr.check or {}
    if tr.step then
      im.TextColored(Gr, string.format("Netz: %d Lernschritte, %d Bilder gesehen, Lenk-Abweichung zum Lehrer %.3f",
        tr.step or 0, tr.samples or 0, ck.st or 0))
    else im.TextColored(Gr, "Netz: sammelt erste Bilder (Fahrlehrer faehrt)") end
    local ls = VSF and VSF.last
    if ls then
      im.TextColored(Gr, string.format("Letzte %s: %.0f m, %s, Spur %.2f m (%d %% drin)", ls.eval and "Pruefung" or "Uebung",
        ls.dist or 0, ls.reason or "-", ls.lat_mean or 0, math.floor((ls.lane_frac or 0) * 100)))
    end
  end
  im.End()
end

local function drawOverlay()
  if not showOverlay or mode == "aus" or not im then return end
  if VIS.on then return visOverlay() end'''))
R.append(('''function M.nacht(on)
''', '''function M.nacht(on)
  if on and VIS.on then return "Vision: kein Nachtmodus (die Kamera braucht die Strasse)" end
'''))
# 10) Ein/Aus
R.append(('''function M.overlay(on)''', '''-- APEX Vision ein/aus: apex.vision(true) nach apex.start({free=true})
function M.vision(on)
  if on == false then
    VIS.on = false
    visClose()
    if VIS.oldAssist then P.assist = VIS.oldAssist end
    return "Vision aus"
  end
  if not visOpen() then return "Vision: Socket-Fehler" end
  VIS.on, VIS.act, VIS.lab, VIS.resetWhy = true, nil, nil, nil
  VIS.oldAssist = VIS.oldAssist or P.assist
  P.assist, P.maxKmh, P.timeScale, P.night = 0, VIS.cap or 30, 1, false
  be:setSimulationTimeScale(1)
  showBrain = false
  return "Vision an (UDP " .. VIS.port .. " <-> " .. VIS.peer .. ")"
end
function M.visionInfo()
  return jsonEncode({ on = VIS.on, stale = VIS.stale, teacher = VIS.byTeacher, cap = P.maxKmh, eval = VIS.eval,
                      lab = VIS.lab, act = VIS.act, junc = VIS.junc and #VIS.junc or 0 })
end
function M.overlay(on)'''))

for a, b in R:
    n = s.count(a)
    assert n == 1, f"FEHLT/MEHRFACH ({n}): {a[:80]}"
    s = s.replace(a, b, 1)
open(p, "w").write(s)
print("Vision eingebaut:", len(R), "Stellen")
