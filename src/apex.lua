-- APEX: KI-Fahrer (neuronales Netz aus /mnt/daten/beamng-ai). Laeuft im GE-Lua jeden Frame.
-- apex.start({model="apex_v1"})   -> APEX faehrt
-- apex.shadow({model="apex_v1"})  -> Du faehrst, APEX rechnet mit und vergleicht (Overlay: richtig/falsch)
-- apex.stop() / apex.stats() / apex.overlay(true|false)
-- Features MUESSEN exakt wie src/prep.py berechnet werden (Version 1).
local M = {}
local im = ui_imgui
local imUtils = require('ui/imguiUtils')

local NET, spec, modelName = nil, nil, "-"
local mode = "aus"          -- "fahrt" | "schatten" | "aus"
local veh = nil
local path, rad, cum = {}, {}, {}
local idx = 1
local E = {}
local lastDir, lastShift = nil, -10
local S = {}
local offT, stuckT, clock = 0, 0, 0
local showOverlay = true
local O = {}                -- Werte fuer Overlay
local P = { minDist = 400, shiftCooldown = 0.6, steerRate = 8, thrScale = 1.0, launchSpeed = 4.2,
            maxRpm = 8000, ruleShiftUp = 0.80, crashDamage = 1000, restartOnCrash = true,
            slowKmh = 10, slowTime = 20, standTime = 25, maxTime = 480,
            dayTime = 0.1, noPolice = true,
            camFwd = -0.14, camRight = 0, camUp = 0.83, camFov = 65,          -- APEX-Kamera: Motorhaube, mittig
            camW = 640, camH = 320, camShowW = 640, camShowH = 320,           -- 640x320 (1280x640 kostete 1/3 der FPS)       -- Tageszeit fest auf Tag (core_environment: 0 = Mittag, 0.5 = Mitternacht); nil = nicht anfassen
            recover = true, wreckDamage = 60000, offTime = 10, wrongTime = 15, wrongLaneTime = 6, flipTime = 4, noProgTime = 45, revMax = 8, maxGearWear = 0.30, varyStart = true, laneKeep = false, maxKmh = 999,
            learn = true, noiseSt = 0.04, noiseTh = 0.18, evalEvery = 3,
            assist = 0.5, steerSmooth = 0.3, ppGain = 1.3, yawDamp = 0.08, aLat = 8.0, aBrake = 7.0 }
-- ---------- APEX Vision: Kamera-Schueler (Python) faehrt, Fahrlehrer hier (kennt Karte/Spur) liefert Labels ----------
local VIS = { on = false, port = 47801, peer = 47802, act = nil, actT = -1, lab = nil, cap = 30, eval = false, model = "vision" }
local VIS_NULL = { 0, 0, 0, 0, 0, 1, 0, -4 }
VIS.rects = {}
-- Position/Groesse des gerade gezeichneten ImGui-Fensters merken (Python deckt diese Flaechen im Kamerabild ab)
local function visRect(key)
  local ok, p, s = pcall(function() return im.GetWindowPos(), im.GetWindowSize() end)
  if ok and p and s then VIS.rects[key] = { p.x, p.y, s.x, s.y, os.clock() } end
end
local function visNow() return VIS.socket and VIS.socket.gettime() or os.clock() end
local function visSend(msg) if VIS.sock then VIS.sock:sendto(msg, "127.0.0.1", VIS.peer) end end
local function visOpen()
  if VIS.sock then return true end
  local ok, socket = pcall(require, "socket")
  if not ok or not socket then log("E", "apex", "Vision: kein socket") return false end
  local s = socket.udp()
  s:settimeout(0)
  pcall(function() s:setoption("reuseaddr", true) end)
  local okb, err = s:setsockname("127.0.0.1", VIS.port)
  if not okb then                                   -- alter Socket einer entladenen Instanz? -> einsammeln, nochmal
    s:close()
    collectgarbage("collect"); collectgarbage("collect")
    s = socket.udp()
    s:settimeout(0)
    pcall(function() s:setoption("reuseaddr", true) end)
    okb, err = s:setsockname("127.0.0.1", VIS.port)
  end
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
    elseif t == "M" then                                   -- Python schaltet um: Kamera-Netz faehrt / schaut zu
      local m = msg:sub(3)
      if m == "fahren" and not VIS.on then M.vision(true)
      elseif m == "zuschauen" and VIS.on then M.vision("zuschauen") end
    elseif t == "N" then                                   -- Aktivitaet des Kamera-Netzes (Gehirn-Anzeige)
      local ok, d = pcall(jsonDecode, msg:sub(3))
      if ok and d then VIS.vbA, VIS.vbT = d, visNow() end
    elseif t == "W" then                                   -- Gewichte zwischen den gezeigten Neuronen
      local ok, d = pcall(jsonDecode, msg:sub(3))
      if ok and d then VIS.vbW = d end
    end
  end
end
-- ---------- Lernprotokoll ----------
local LOG, logAcc, NZ = nil, 0, { st = 0, th = 0, t = 9 }
local prevCum, isEval = nil, false
local function gauss() return math.sqrt(-2 * math.log(math.random() + 1e-9)) * math.cos(2 * math.pi * math.random()) end
local function logOpen()
  if LOG then LOG:close() end
  if FS and FS.directoryCreate then FS:directoryCreate("apex/runs") end
  LOG = io.open("apex/runs/run_" .. os.date("%Y%m%d_%H%M%S") .. ".csv", "w")
end
local function logLine(t) if LOG then LOG:write(t, "\n") end end
local slowT = 0
local startPose = nil          -- {pos, rot} beim Start -> Neustartpunkt
local A = { n = 0, list = {}, best = nil }  -- Versuche

local VEH_QUERY = [[
local e = electrics.values
local gb = powertrain.getDevice("gearbox")
local wmax, wg = 0, 0
if gb and gb.synchroWear then for k, w in pairs(gb.synchroWear) do if (tonumber(w) or 0) > wmax then wmax, wg = w, k end end end
local broken = gb and gb.isBroken and 1 or 0
obj:queueGameEngineLua(string.format("apex.e(%d,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d)", e.gearIndex or 0, e.rpm or 0, e.engineLoad or 0,
  e.steering_input or 0, e.throttle_input or 0, e.brake_input or 0, e.clutch_input or 0, wmax, tonumber(wg) or 0, broken))
]]
function M.e(g, rpm, load, st, th, br, cl, wear, wearGear, broken)
  E.gear, E.rpm, E.load, E.st, E.th, E.br, E.cl = g, rpm, load, st, th, br, cl
  E.wear, E.wearGear, E.gbBroken = wear or 0, wearGear or 0, broken == 1
end

local function clamp(x, a, b) return math.max(a, math.min(b, x)) end
local function V(x) return vec3(x.x, x.y, x.z) end

-- ---------- Netz ----------
local ACT = {}            -- Aktivierungen je Schicht (fuers Gehirn-Fenster)
local BRAIN = nil         -- ausgewaehlte Neuronen je Schicht
local function loadNet(name)
  local d = jsonReadFile("apex/" .. name .. ".json")
  if not d then return false end
  NET, spec, modelName = d, d.spec, name
  BRAIN = nil
  return true
end

local function forward(x)
  local h = {}
  for i = 1, #NET.mu do h[i] = clamp(((x[i] or 0) - NET.mu[i]) / NET.sd[i], -10, 10) end
  ACT[0] = h
  local L = #NET.layers
  for li = 1, L do
    local W, b = NET.layers[li].W, NET.layers[li].b
    local o = {}
    for r = 1, #W do
      local row, s = W[r], b[r]
      for c = 1, #row do s = s + row[c] * h[c] end
      if li < L and s < 0 then s = 0 end
      o[r] = s
    end
    h = o
    ACT[li] = h
  end
  return h
end

-- wichtigste Neuronen je versteckter Schicht (nach Einfluss auf die naechste Schicht), fest pro Modell
local function buildBrain(nShow)
  BRAIN = {}
  local L = #NET.layers
  for li = 1, L - 1 do
    local Wn = NET.layers[li + 1].W
    local n = #NET.layers[li].W
    local imp = {}
    for j = 1, n do
      local sum = 0
      for r = 1, #Wn do sum = sum + math.abs(Wn[r][j]) end
      imp[#imp + 1] = { j = j, v = sum }
    end
    table.sort(imp, function(a, b) return a.v > b.v end)
    local sel = {}
    for k = 1, math.min(nShow, #imp) do sel[k] = imp[k].j end
    local used = 0
    for _, e in ipairs(imp) do if e.v > 1e-6 then used = used + 1 end end
    BRAIN.used = BRAIN.used or {}
    BRAIN.used[li] = used
    table.sort(sel)
    BRAIN[li] = sel
  end
end

-- ---------- Feste Strecke (Elias' Runde, aus build_route.py) ----------
local ROUTE, N = nil, 0
local lapStart, lapIdxBase = 0, 0
local function loadRoute()
  local lvl = getCurrentLevelIdentifier and getCurrentLevelIdentifier() or ""
  ROUTE = jsonReadFile("apex/route_" .. lvl .. ".json")
  N = ROUTE and #ROUTE.points or 0
  return ROUTE ~= nil
end

local function buildLoop(pos)
  path, rad, cum = {}, {}, {}
  for rep = 1, 3 do
    for _, q in ipairs(ROUTE.points) do
      path[#path + 1] = vec3(q[1], q[2], q[3]); rad[#rad + 1] = q[4]
    end
  end
  cum[1] = 0
  for i = 2, #path do cum[i] = cum[i - 1] + (path[i] - path[i - 1]):length() end
  local best, bi = 1e18, 1
  for i = 1, N do
    local d = (path[i] - pos):squaredLength()
    if d < best then best, bi = d, i end
  end
  idx = bi
  return true
end

-- ---------- Route (Mittellinie, ohne Spurversatz – wie Training) ----------
-- Route mit Wende-Knick (spitzes Y, Sackgasse, Hin-und-zurueck) erkennen: Richtungswechsel > 140 Grad
local function sharpTurn(m, p)
  -- liefert den Index (in p) des ersten Wende-Knicks oder false
  local pts, pix = {}, {}
  for j, k in ipairs(p) do
    local np = m.nodes[k] and m.nodes[k].pos
    if np and (#pts == 0 or (np - pts[#pts]):length() > 3) then pts[#pts + 1] = np; pix[#pix + 1] = j end
  end
  for i = 2, #pts - 1 do
    local d1 = vec3(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y, 0):normalized()
    local d2 = vec3(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y, 0):normalized()
    if d1:dot(d2) < -0.77 then return pix[i] end   -- > 140 Grad = Wende (spitzes Y, hin und zurueck)
  end
  return false
end
-- Route bis kurz vor die erste Wende (statt sie ganz zu verwerfen; unterwegs wird neu geplant)
local function cutAtTurn(m, p)
  if not p then return nil end
  local cut = sharpTurn(m, p)
  if not cut then return p end
  local q = {}
  for j = 1, cut do q[j] = p[j] end
  return q
end
local function pathLen(m, p)
  local L = 0
  for j = 2, #p do
    local a, b = m.nodes[p[j - 1]], m.nodes[p[j]]
    if a and b then L = L + (b.pos - a.pos):length() end
  end
  return L
end
M._sharpTurn = sharpTurn

local function planRoute()
  if ROUTE then return buildLoop(V(veh:getPosition())) end
  local m = map.getMap()
  local pos, dir = V(veh:getPosition()), V(veh:getDirectionVector())
  local n1, n2 = map.findBestRoad(pos, dir)
  if not n1 then n1, n2 = map.findClosestRoad(pos) end
  if not n1 then return false end
  local start = n1
  if n2 and (m.nodes[n2].pos - pos):dot(dir) > (m.nodes[n1].pos - pos):dot(dir) then start = n2 end
  local keys = {}
  for k, nd in pairs(m.nodes) do if (nd.pos - pos):length() > P.minDist then keys[#keys + 1] = k end end
  if #keys == 0 then for k in pairs(m.nodes) do keys[#keys + 1] = k end end
  local best, fallback
  local fwd = vec3(dir.x, dir.y, 0):normalized()
  for _ = 1, 30 do
    local p = cutAtTurn(m, map.getPath(start, keys[math.random(#keys)], 0.7))
    if p and #p > 5 and pathLen(m, p) > 80 then
      fallback = fallback or p
      -- nur Routen, die nach vorne losgehen (max. 50 Grad Abweichung in den ersten ~20 m)
      local a0 = m.nodes[p[1]].pos
      local j = 2
      while j < #p and (m.nodes[p[j]].pos - pos):length() < 20 do j = j + 1 end
      local d1 = vec3(m.nodes[p[j]].pos.x - pos.x, m.nodes[p[j]].pos.y - pos.y, 0):normalized()
      if d1:dot(fwd) > 0.64 then best = p break end
    end
  end
  -- unterwegs (in Fahrt) lieber irgendeine Route als gar keine (notfalls auch mit Wende)
  if not best and veh and V(veh:getVelocity()):length() > 3 then
    best = fallback
    if not best then
      for _ = 1, 10 do local p = map.getPath(start, keys[math.random(#keys)], 0.7) if p and #p > 5 then best = p break end end
    end
  end
  if not best then return false end
  O.routeKeys = best
  local raw, rr = {}, {}
  if not ROUTE then
    -- Route beginnt direkt am Auto (sonst liegt der erste Knoten oft 10-20 m voraus)
    local n0 = m.nodes[best[1]]
    local r0 = n0 and n0.radius or 4
    local off = (P.laneKeep and r0 >= 3.5) and math.min(r0 * 0.45, 2.2) or 0
    raw[1] = pos - vec3(fwd.y, -fwd.x, 0) * off   -- wird spaeter um 'off' nach rechts geschoben -> landet am Auto
    rr[1] = r0
  end
  for _, k in ipairs(best) do
    local np = V(m.nodes[k].pos)
    local first = ROUTE and 0 or 1
    local ahead = (np - pos):dot(dir) > (ROUTE and -5 or 3)
    if #raw > first or ahead then raw[#raw + 1] = np; rr[#rr + 1] = m.nodes[k].radius or 3 end
  end
  if #raw < 2 then return false end
  path, rad, cum = {}, {}, {}
  for i = 1, #raw - 1 do
    local a, b = raw[i], raw[i + 1]
    local n = math.max(1, math.floor((b - a):length()))
    for s = 0, n - 1 do
      local t = s / n
      path[#path + 1] = a + (b - a) * t
      rad[#rad + 1] = rr[i] * (1 - t) + rr[i + 1] * t
    end
  end
  path[#path + 1] = raw[#raw]; rad[#rad + 1] = rr[#rr]
  if P.laneKeep then
    -- rechte Fahrspur statt Mittellinie (Rechtsverkehr)
    local sh = {}
    for i = 1, #path do
      local a, b = path[math.max(1, i - 2)], path[math.min(#path, i + 2)]
      local d = vec3(b.x - a.x, b.y - a.y, 0)
      if d:length() > 0.1 then d = d:normalized() else d = vec3(1, 0, 0) end
      local off = (rad[i] >= 3.5) and math.min(rad[i] * 0.45, 2.2) or 0
      sh[i] = path[i] + vec3(d.y, -d.x, 0) * off
    end
    path = sh
  end
  cum[1] = 0
  for i = 2, #path do cum[i] = cum[i - 1] + (path[i] - path[i - 1]):length() end
  idx = 1
  S.routes = (S.routes or 0) + 1
  return true
end

local function closest(pos)
  local best, bi = 1e18, idx
  for i = math.max(1, idx - 10), math.min(#path, idx + 80) do
    local d = (path[i] - pos):squaredLength()
    if d < best then best, bi = d, i end
  end
  return bi, math.sqrt(best)
end

local function atDist(d)
  local target = cum[idx] + d
  if cum[#path] < target then return path[#path] end
  local lo, hi = idx, #path          -- binaere Suche statt linear (spart Lua-Zeit)
  while lo < hi do
    local mid = math.floor((lo + hi) / 2)
    if cum[mid] < target then lo = mid + 1 else hi = mid end
  end
  return path[lo]
end

local function toEgo(d, fx, fy) return d.x * fx + d.y * fy, -d.x * fy + d.y * fx end

-- ---------- Features (wie prep.py) ----------
local function features(pos, fx, fy, vel, yaw)
  local sp = vel:length()
  local _, vlat = toEgo(vel, fx, fy)
  local f = { sp / 30, vlat / 5, yaw, (E.rpm or 0) / 1000, E.load or 0 }
  for _, g in ipairs(spec.gears) do f[#f + 1] = (E.gear == g) and 1 or 0 end
  local road = {}
  for _, d in ipairs(spec.ahead) do
    local c = atDist(d)
    local ex, ey = toEgo(c - pos, fx, fy)
    road[#road + 1] = ex; road[#road + 1] = ey
    f[#f + 1] = ex / 50; f[#f + 1] = ey / 50
  end
  local _, lat = toEgo(path[idx] - pos, fx, fy)
  f[#f + 1] = lat / 5
  f[#f + 1] = math.atan2(road[4], road[3])
  f[#f + 1] = rad[idx] / 5
  -- v3: 16 Fuehler (Abstand zu Waenden/Leitplanken, 0..1 = 0..50 m)
  local o = pos + vec3(0, 0, 0.6)
  O.rays = O.rays or {}
  for i = 0, 15 do
    local a = i * math.pi / 8
    local ca, sa = math.cos(a), math.sin(a)
    local dir = vec3(fx * ca - fy * sa, fx * sa + fy * ca, 0)
    local dist = castRayStatic(o, dir, 50) or 50
    O.rays[i + 1] = dist
    f[#f + 1] = math.min(dist, 50) / 50
  end
  -- v3: 3 naechste Autos (vorne/seitlich, Ego-Koordinaten + Annaeherung)
  local cars = {}
  local myId = veh:getID()
  for i = 0, be:getObjectCount() - 1 do
    local ob = be:getObject(i)
    if ob and ob:getID() ~= myId then
      local op = V(ob:getPosition())
      local ex2, ey2 = toEgo(op - pos, fx, fy)
      local dd = math.sqrt(ex2 * ex2 + ey2 * ey2)
      if dd < 60 and ex2 > -10 then
        local ov = V(ob:getVelocity())
        local closing = sp - (ov.x * fx + ov.y * fy)
        cars[#cars + 1] = { d = dd, ex = ex2, ey = ey2, c = closing }
      end
    end
  end
  table.sort(cars, function(a, b) return a.d < b.d end)
  O.nCars, O.nearCar = #cars, cars[1]
  for k = 1, 3 do
    local c = cars[k]
    if c then f[#f + 1] = c.ex / 50; f[#f + 1] = clamp(c.ey / 20, -1, 1); f[#f + 1] = clamp(c.c / 20, -2, 2)
    else f[#f + 1] = 1; f[#f + 1] = 0; f[#f + 1] = 0 end
  end
  -- v3: Kurzzeitgedaechtnis = letzte ausgefuehrte Aktion
  f[#f + 1] = O.prevSt or 0; f[#f + 1] = O.prevTh or 0; f[#f + 1] = O.prevBr or 0
  -- v5: 16 weitere Fuehler genau zwischen den alten -> 32 rundherum (alle 11,25 Grad)
  O.rays2 = O.rays2 or {}
  for i = 0, 15 do
    local a = (i + 0.5) * math.pi / 8
    local ca, sa = math.cos(a), math.sin(a)
    local dir = vec3(fx * ca - fy * sa, fx * sa + fy * ca, 0)
    local dist = castRayStatic(o, dir, 50) or 50
    O.rays2[i + 1] = dist
    f[#f + 1] = math.min(dist, 50) / 50
  end
  -- v5: Auto-Radar rundherum: 16 Sektoren (1 = vorne, 5 = links, 9 = hinten, 13 = rechts), naechstes Fahrzeug 0..50 m
  local radar = {}
  for k = 1, 16 do radar[k] = 50 end
  for i = 0, be:getObjectCount() - 1 do
    local ob = be:getObject(i)
    if ob and ob:getID() ~= myId then
      local ex2, ey2 = toEgo(V(ob:getPosition()) - pos, fx, fy)
      local dd = math.sqrt(ex2 * ex2 + ey2 * ey2)
      if dd < 50 then
        local k = math.floor(math.atan2(ey2, ex2) / (math.pi / 8) + 0.5) % 16 + 1
        if dd < radar[k] then radar[k] = dd end
      end
    end
  end
  O.radar = radar
  for k = 1, 16 do f[#f + 1] = radar[k] / 50 end
  -- Kurve voraus (fuer Overlay): staerkster Querversatz-Winkel in 20..80 m
  local sharp = 0
  for k = 4, 9 do sharp = math.max(sharp, math.abs(math.atan2(road[2 * k], road[2 * k - 1]))) end
  O.curve = math.deg(sharp)
  return f, lat
end

local function send(st, th, br, cl)
  veh:queueLuaCommand(string.format(
    "input.event('steering',%.4f,2) input.event('throttle',%.4f,2) input.event('brake',%.4f,2) input.event('clutch',%.4f,2) input.event('parkingbrake',0,2)",
    st, th, br, cl or 0))
end

local SQ = nil  -- laufender Schaltvorgang {target, t}
local function shiftTo(g)
  if SQ then return end
  SQ = { target = g, t = 0, done = false }
end
local function rawShift(g)
  veh:queueLuaCommand(string.format("controller.mainController.shiftToGearIndex(%d)", g))
end

-- Einigkeit (Schattenmodus): gleitender Anteil "richtig"
local function agree(key, ok)
  local a = S.agree or {}; S.agree = a
  a[key] = (a[key] or 0.5) * 0.995 + (ok and 1 or 0) * 0.005
end

-- ---------- Overlay ----------
local GREEN, YELLOW, RED, GREY, WHITE, CYAN
local function col(v, good, warn) -- v klein = gut
  if v <= good then return GREEN elseif v <= warn then return YELLOW end
  return RED
end
local function bar(label, val, minv, maxv, c)
  im.TextColored(c or WHITE, string.format("%-8s", label))
  im.SameLine()
  im.ProgressBar(clamp((val - minv) / (maxv - minv), 0, 1), im.ImVec2(150, 13), string.format("%+.2f", val))
end
local SHN = { [-1] = "RUNTER", [0] = "halten", [1] = "HOCH" }

local TS, TS_T = nil, -99
local function readTrainStatus()
  local now = os.clock()
  if now - TS_T < 2 then return TS end
  TS_T = now
  local ok, d = pcall(jsonReadFile, "apex/train_status.json")
  if ok and type(d) == "table" then TS = d end
  return TS
end
local function fmtK(n)
  n = n or 0
  if n >= 1e6 then return string.format("%.2f Mio", n / 1e6) elseif n >= 1e3 then return string.format("%.0fk", n / 1e3) end
  return tostring(math.floor(n))
end
local function fmtDur(s) s = s or 0 return string.format("%dh %02dmin", math.floor(s / 3600), math.floor(s % 3600 / 60)) end
local function avgOf(t) if not t or #t == 0 then return nil end local s = 0 for _, x in ipairs(t) do s = s + x end return s / #t end
local function listOf(t) local p = {} for _, x in ipairs(t or {}) do p[#p + 1] = tostring(math.floor(x)) end return #p > 0 and table.concat(p, "  ") or "-" end
local function head(txt, c) im.Spacing(); im.TextColored(c or CYAN, txt); im.Separator() end
local function rayCol(d) return d < 3 and RED or (d < 8 and YELLOW or GREEN) end

local VSF, VST = nil, -99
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
  im.SetNextWindowPos(im.ImVec2(1300, 20), im.Cond_FirstUseEver)    -- frei verschiebbar (Position merkt sich das Spiel)
  if im.Begin("APEX Vision", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    visRect("vision")
    local co = VSF and VSF.coach or {}
    if VIS.watch and not VIS.on then
      local tr = VSF and VSF.train or {}
      local ck = tr.check or {}
      local du = mode == "schatten"
      im.TextColored(C, du and "VISION lernt von DIR  |  du faehrst, die Kamera schaut zu"
        or "VISION lernt zu  |  APEX faehrt mit Sensoren, die Kamera schaut mit")
      if VSF and VSF.live and VSF.live.n and VSF.live.n > 0 then
        im.Text(string.format(du and "Kamera-Netz lenkt wie du: %d %% der Momente (Abweichung %.3f)"
          or "Kamera-Netz lenkt wie APEX: %d %% der Momente (Abweichung %.3f)",
          math.floor((VSF.live.same or 0) * 100 + 0.5), VSF.live.st or 0))
      else im.TextColored(Gr, "Kamera-Netz: sammelt erste Bilder") end
      im.TextColored(Gr, string.format("%d Lernschritte  |  %d Bilder gesehen  |  Lenk-Abweichung (Test) %.3f",
        tr.step or 0, tr.samples or 0, ck.st or 0))
      im.TextColored(Gr, string.format("Navi: %s  |  Spur %.2f m neben der Mitte", CMDN[VIS.cmd or 0] or "-", math.abs(O.lat or 0)))
      if VSF and VSF.exam then im.TextColored(Y, VSF.exam) end
      im.End()
      return
    end
    im.TextColored(C, string.format("APEX VISION  |  faehrt nur mit Kamera  |  %s Uhr", os.date("%H:%M")))
    if VSF and VSF.exam then im.TextColored(Y, VSF.exam) end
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
  if VIS.on or VIS.watch then pcall(visOverlay) end
  GREEN = GREEN or im.ImVec4(0.3, 1, 0.4, 1); YELLOW = YELLOW or im.ImVec4(1, 0.85, 0.2, 1)
  RED = RED or im.ImVec4(1, 0.3, 0.3, 1); GREY = GREY or im.ImVec4(0.7, 0.7, 0.7, 1); WHITE = WHITE or im.ImVec4(1, 1, 1, 1)
  CYAN = CYAN or im.ImVec4(0.45, 0.85, 1, 1)
  im.SetNextWindowBgAlpha(0.75)
  im.SetNextWindowPos(im.ImVec2(20, 120), im.Cond_FirstUseEver)
  if im.Begin("APEX", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    if VIS.on or VIS.watch then visRect("apex") end
    local training = mode == "fahrt" and not O.testMode
    local ts = training and readTrainStatus() or nil
    -- ===== Kopf =====
    if mode == "schatten" then im.TextColored(YELLOW, "SCHATTEN  |  du faehrst, APEX rechnet mit")
    elseif O.testMode then im.TextColored(GREEN, "APEX TEST  |  Echtzeit, ohne Zufall")
    else im.TextColored(GREEN, string.format("APEX TRAINING  |  Zeitraffer x%.1f  |  %s Uhr", be:getSimulationTimeScale(), os.date("%H:%M"))) end
    local role = ""
    if ts then role = (modelName == ts.champion) and "   [CHAMPION]" or ((modelName == ts.candidate) and "   [HERAUSFORDERER]" or "") end
    local sizes = {}
    if NET and NET.layers then
      sizes[1] = tostring(#NET.mu)
      for li = 1, #NET.layers do sizes[#sizes + 1] = tostring(#NET.layers[li].W) end
    end
    im.TextColored(GREY, "Modell " .. modelName .. role .. ((#sizes > 0) and ("   |   Netz " .. table.concat(sizes, "-") .. " Neuronen") or ""))
    if O.newModel then im.TextColored(GREEN, "Neu geladen: " .. O.newModel) end

    -- ===== Fahrzeug =====
    head("FAHRZEUG")
    im.Text(string.format("%3.0f km/h", O.v or 0)); im.SameLine()
    im.TextColored(GREY, string.format("(Limit %d)", math.floor(P.maxKmh or 0))); im.SameLine()
    im.Text(string.format("  Gang %s   %4.0f U/min", tostring(E.gear or "-"), E.rpm or 0))
    if mode == "schatten" then
      local dSt, dTh, dBr = math.abs((O.st or 0) - (E.st or 0)), math.abs((O.th or 0) - (E.th or 0)), math.abs((O.br or 0) - (E.br or 0))
      im.TextColored(GREY, "             APEX            Du")
      bar("Lenkung", O.st or 0, -1, 1, col(dSt, 0.1, 0.25)); im.SameLine(); im.Text(string.format("%+.2f", E.st or 0))
      bar("Gas", O.th or 0, 0, 1, col(dTh, 0.15, 0.35)); im.SameLine(); im.Text(string.format("%.2f", E.th or 0))
      bar("Bremse", O.br or 0, 0, 1, col(dBr, 0.15, 0.35)); im.SameLine(); im.Text(string.format("%.2f", E.br or 0))
      bar("Kupplung", O.cl or 0, 0, 1, col(math.abs((O.cl or 0) - (E.cl or 0)), 0.2, 0.4)); im.SameLine(); im.Text(string.format("%.2f", E.cl or 0))
      im.TextColored(O.shOk and GREEN or RED, string.format("Schalten  APEX %s / du %s", SHN[O.sh] or "-", SHN[O.userSh] or "-"))
      local a = S.agree or {}
      local parts = {}
      for _, k in ipairs({ "Lenkung", "Gas", "Bremse", "Kupplung", "Schalten" }) do parts[#parts + 1] = string.format("%s %d%%", k, math.floor((a[k] or 0) * 100)) end
      im.Text("Einigkeit: " .. table.concat(parts, "  "))
    else
      bar("Lenkung", O.st or 0, -1, 1, WHITE)
      bar("Gas", O.th or 0, 0, 1, GREEN)
      bar("Bremse", O.br or 0, 0, 1, RED)
      bar("Kupplung", O.cl or 0, 0, 1, YELLOW)
      im.TextColored(O.sh ~= 0 and YELLOW or GREY, "Schalten: " .. (SHN[O.sh] or "-") .. (O.launch and "   [Anfahrhilfe]" or "")
        .. string.format("   Netz %d / Regel %d", S.netShifts or 0, S.ruleShifts or 0))
    end
    local w = (E.wear or 0) * 100
    im.TextColored(col(w, 10, 20), string.format("Getriebe-Verschleiss %.0f %%  (Gang %d, Reset ab %.0f %%)", w, E.wearGear or 0, P.maxGearWear * 100))
    if (O.starting or 0) > 0 then im.TextColored(RED, "Motor wird gestartet ...") end

    -- ===== Strasse + Umgebung =====
    head("STRASSE + UMGEBUNG")
    im.TextColored(col(math.abs(O.lat or 0), 1.5, 4), string.format("Abstand Mitte %+.1f m", O.lat or 0)); im.SameLine()
    im.TextColored(col(O.curve or 0, 15, 35), string.format("    Kurve voraus %.0f Grad", O.curve or 0))
    if mode == "fahrt" then
      im.TextColored((O.v or 0) > (O.vlim or 999) and RED or GREEN, string.format("Kurven-Limit %.0f km/h%s", math.min(O.vlim or 0, 999), O.slide and "    RUTSCHT!" or ""))
    end
    local r, r2 = O.rays, O.rays2
    if r and #r >= 16 then
      local function mn(a, b, c)
        local m = math.min(r[a], r[b], r[c])
        if r2 and #r2 >= 16 then m = math.min(m, r2[a], r2[b]) end   -- v5: auch Zwischen-Fuehler
        return m
      end
      local fv, lv, rv, hv = mn(16, 1, 2), mn(4, 5, 6), mn(12, 13, 14), mn(8, 9, 10)
      im.Text((r2 and #r2 >= 16) and "32 Fuehler:" or "Fuehler:"); im.SameLine()
      im.TextColored(rayCol(fv), string.format("vorne %2.0f m", fv)); im.SameLine()
      im.TextColored(rayCol(lv), string.format("  links %2.0f m", lv)); im.SameLine()
      im.TextColored(rayCol(rv), string.format("  rechts %2.0f m", rv)); im.SameLine()
      im.TextColored(rayCol(hv), string.format("  hinten %2.0f m", hv))
    end
    local rd = O.radar
    if rd and #rd >= 16 then
      local function rm(a, b, c) return math.min(rd[a], rd[b], rd[c]) end
      local q = { { "vorne", rm(16, 1, 2) }, { "links", rm(4, 5, 6) }, { "rechts", rm(12, 13, 14) }, { "hinten", rm(8, 9, 10) } }
      im.Text("Auto-Radar:"); im.SameLine()
      for qi, e in ipairs(q) do
        im.TextColored(e[2] < 10 and RED or (e[2] < 25 and YELLOW or GREY), e[2] < 50 and string.format("%s %2.0f m", e[1], e[2]) or (e[1] .. " frei"))
        if qi < 4 then im.SameLine() end
      end
    end
    local c = O.nearCar
    if c then
      local wo = c.ey > 2 and "links" or (c.ey < -2 and "rechts" or (c.ex > 0 and "vorne" or "hinten"))
      im.TextColored(c.d < 10 and RED or (c.d < 25 and YELLOW or GREY), string.format("Autos in 60 m: %d   |   naechstes %.0f m %s", O.nCars or 0, c.d, wo))
    else im.TextColored(GREY, "Keine Autos in der Naehe") end
    if O.lead then im.TextColored(YELLOW, string.format("Auto vor mir: %.0f m (naehert sich %.0f km/h)", O.lead.d, O.lead.c * 3.6)) end
    if O.wrongLane then im.TextColored(RED, string.format("FALSCHE SPUR! (%.1f s)", O.wrongLaneT or 0)) end
    if O.rev then im.TextColored(YELLOW, string.format("Rueckwaerts (%s) %d/%d", O.rev.by or "?", O.revN or 0, P.recover and P.revMax or 3)) end
    if P.recover and mode == "fahrt" then
      local pt = O.progT or 0
      im.TextColored(pt > P.noProgTime * 0.5 and YELLOW or GREY, string.format("Selbst befreien: Crashs %d | Schaden %.0f/%d | ohne Fortschritt %.0f/%d s",
        S.crashes or 0, O.totalDmg or 0, P.wreckDamage, pt, P.noProgTime))
    end
    if (O.rvNet or 0) > 0.2 and not O.rev then im.TextColored(GREY, string.format("Netz will rueckwaerts: %d %%", math.floor(O.rvNet * 100))) end

    -- ===== Versuch =====
    if mode == "fahrt" then
      head(string.format("VERSUCH #%d   %s", A.n, isEval and "[Bewertung, ohne Zufall]" or (P.learn and "[Lernen + Erkunden]" or "")), YELLOW)
      if O.free then im.Text(string.format("Startpunkt %d/6 (Gen %d)   |   Ziele erreicht %d", O.startSlot or 0, O.startGen or 0, math.max(0, (S.routes or 1) - 1)))
      else im.Text(string.format("Start bei %d %% der Runde", math.floor((O.startFrac or 0) * 100))) end
      im.Text(string.format("Zeit %3.0f s   Strecke %.2f km   Schnitt %d   Max %d km/h", S.t or 0, (S.dist or 0) / 1000,
        (S.t or 0) > 0 and math.floor((S.dist or 0) / S.t * 3.6) or 0, math.floor(S.vmax or 0)))
      im.TextColored((S.crashes or 0) > 0 and RED or GREEN, string.format("Unfaelle %d   Abfluege %d   Schaltungen %d", S.crashes or 0, S.offs or 0, S.shifts or 0))
      if (O.slowT or 0) > 2 then im.TextColored(RED, string.format("unter %d km/h seit %.0f s (Neustart bei %d s)", P.slowKmh, O.slowT, P.slowTime)) end
      if (O.standT or 0) > 3 then im.TextColored(RED, string.format("steht seit %.0f s (Reset bei %d s)", O.standT, P.standTime)) end
      if O.lastReason then im.TextColored(RED, "Letzter Versuch endete: " .. O.lastReason) end
      local n = #A.list
      if n > 0 then
        local p = {}
        for k = math.max(1, n - 5), n do p[#p + 1] = string.format("%d m", A.list[k].strecke) end
        im.TextColored(GREY, "Letzte Versuche: " .. table.concat(p, "  |  "))
      end
      if A.best then im.TextColored(GREEN, string.format("Bester heute: #%d   %d m in %.0f s   max %d km/h", A.best.nr, A.best.strecke, A.best.zeit, A.best.vmax)) end
      if ROUTE then
        im.Text(string.format("Runde laeuft %.1f s   Runden %d", clock - lapStart, S.laps or 0))
        im.TextColored(GREEN, string.format("Beste Runde APEX: %s   |   Elias: %.1f s", A.bestLap and string.format("%.1f s", A.bestLap) or "-", ROUTE.lapTime or 0))
      end
    else
      im.Spacing()
      im.Text(string.format("Zeit %4.0f s  Strecke %.2f km  Max %d km/h", S.t or 0, (S.dist or 0) / 1000, math.floor(S.vmax or 0)))
    end

    -- ===== Generation + Training (nur im Training) =====
    if training then
      if ts then
        local ca, ka = avgOf(ts.champRuns), avgOf(ts.candRuns)
        head(string.format("GENERATION %d   (Champion gegen Herausforderer, je %d Versuche)", ts.gen or 0, ts.genRuns or 6), CYAN)
        im.Text(string.format("Champion %s   %d/%d", tostring(ts.champion), #(ts.champRuns or {}), ts.genRuns or 6)); im.SameLine()
        im.TextColored(GREEN, ca and string.format("   Schnitt %.0f", ca) or "")
        im.TextColored(GREY, "    Punkte: " .. listOf(ts.champRuns))
        if ts.phase == "cand" then
          im.Text(string.format("Herausforderer %s   %d/%d", tostring(ts.candidate), #(ts.candRuns or {}), ts.genRuns or 6)); im.SameLine()
          im.TextColored((ka and ca and ka > ca * 1.1) and GREEN or YELLOW, ka and string.format("   Schnitt %.0f", ka) or "")
          im.TextColored(GREY, "    Punkte: " .. listOf(ts.candRuns))
          im.TextColored(GREY, string.format("    braucht Schnitt ueber %.0f zum Sieg (+10 %%)", (ca or 0) * 1.1))
        else
          im.TextColored(GREY, "Danach kommt ein frisch trainierter Herausforderer")
        end
        im.Text(string.format("Champions bisher %d   |   Rekord-Schnitt %s", ts.nChampions or 0, ts.bestScore and string.format("%.0f", ts.bestScore) or "-"))

        head("TRAINING  (Tesla P100)", CYAN)
        local gu, gt = tostring(ts.gpu or ""):match("(%d+)%s*,%s*(%d+)")
        im.TextColored(tonumber(gu or 0) > 50 and GREEN or YELLOW, string.format("GPU %s %%   %s Grad   |   %d Lernschritte/s", gu or "-", gt or "-", ts.rate or 0))
        im.Text(string.format("Lernschritte %s   |   Q-Fehler %.2f", fmtK(ts.steps), ts.qerr or 0))
        im.Text(string.format("Erfahrung: %s Momente aus %d Versuchen", fmtK(ts.moments), ts.episodes or 0))
        im.Text(string.format("Stuetzraeder %d %%   |   Tempolimit %d km/h   |   Unfallorte %d", math.floor(P.assist * 100), math.floor(P.maxKmh or 0), ts.hotspots or 0))
        local age = os.time() - (ts.ts or 0)
        if age > 90 then im.TextColored(RED, string.format("Trainer antwortet nicht (seit %d s)!", age))
        else im.TextColored(GREY, "Trainer laeuft seit " .. fmtDur(ts.uptime)) end
      else
        head("TRAINING", CYAN)
        im.TextColored(RED, "Kein Trainer-Status - laeuft dauertrain.py?")
      end
    end
  end
  im.End()
end

-- ---------- Versuche ----------
local function attemptSummary(reason)
  return { nr = A.n, grund = reason, zeit = math.floor((S.t or 0) * 10) / 10,
           strecke = math.floor(S.dist or 0), vmax = math.floor(S.vmax or 0),
           schnitt = (S.t or 0) > 0 and math.floor((S.dist or 0) / S.t * 3.6) or 0,
           netzSchalt = S.netShifts or 0, regelSchalt = S.ruleShifts or 0 }
end

-- ---------- gute Startpunkte ----------
-- ungerichtete Nachbarn (East Coast speichert Links nur in EINE Richtung, West Coast in beide)
local ADJ, ADJ_N = nil, -1
local function adjacency(m)
  local n = 0
  for _ in pairs(m.nodes) do n = n + 1 end
  if ADJ and ADJ_N == n then return ADJ end
  ADJ = {}
  for k, nd in pairs(m.nodes) do
    ADJ[k] = ADJ[k] or {}
    for j in pairs(nd.links or {}) do
      ADJ[k][j] = true
      ADJ[j] = ADJ[j] or {}
      ADJ[j][k] = true
    end
  end
  ADJ_N = n
  return ADJ
end
local function linkList(adj, k)
  local l = {}
  for j in pairs(adj[k] or {}) do l[#l + 1] = j end
  table.sort(l)
  return l
end
local function levelId() return (getCurrentLevelIdentifier and getCurrentLevelIdentifier()) or "west_coast_usa" end
-- Befahrbarkeit einer Kante (Links sind auf manchen Maps nur in eine Richtung gespeichert)
local function linkDriv(m, a, b)
  local na, nb = m.nodes[a], m.nodes[b]
  local l = (na and na.links and na.links[b]) or (nb and nb.links and nb.links[a])
  return l and l.drivability or 1
end
-- minDriv (optional): nur Startpunkte auf Strassen mit mind. dieser Befahrbarkeit (1 = Asphalt, 0 = Feldweg)
function pickGoodStarts(seed, n, minDriv)
  local m = map.getMap()
  local adj = adjacency(m)
  local cand = {}
  -- Kriterien stufenweise lockern (schmale Strassen z. B. East Coast: Radius meist 2,5)
  for _, lv in ipairs({ { 4, 0.97, true }, { 3, 0.96, false }, { 2.2, 0.94, false } }) do
    cand = {}
    for k, nd in pairs(m.nodes) do
      local l = linkList(adj, k)
      if #l == 2 and (nd.radius or 0) >= lv[1]
          and (not minDriv or (linkDriv(m, k, l[1]) >= minDriv and linkDriv(m, k, l[2]) >= minDriv)) then
        local a, b = m.nodes[l[1]], m.nodes[l[2]]
        if a and b and (not lv[3] or (#linkList(adj, l[1]) == 2 and #linkList(adj, l[2]) == 2)) then
          local d1 = vec3(nd.pos.x - a.pos.x, nd.pos.y - a.pos.y, 0)
          local d2 = vec3(b.pos.x - nd.pos.x, b.pos.y - nd.pos.y, 0)
          if d1:length() > 3 and d2:length() > 3 and d1:normalized():dot(d2:normalized()) > lv[2] then  -- gerade
            cand[#cand + 1] = { k = k, dir = d2:normalized(), pos = nd.pos }
          end
        end
      end
    end
    if #cand >= 40 then break end
  end
  table.sort(cand, function(x, y) return x.k < y.k end)
  math.randomseed(1000 + seed)
  -- Schwierige Stellen oefter ueben: Kandidaten 40-200 m vor/um letzte Unfallorte nach vorne sortieren
  local hs = {}
  local fh = io.open("apex/hotspots.csv", "r")
  local lvl = levelId()
  if fh then
    for line in fh:lines() do
      local x, y, rest = line:match("^([%-%d%.]+),([%-%d%.]+),?(.*)$")
      local lv = rest and rest:match(",([%w_]+)$") or "west_coast_usa"   -- alte Zeilen ohne Map = West Coast
      if x and lv == lvl then hs[#hs + 1] = { tonumber(x), tonumber(y) } end
    end
    fh:close()
  end
  local hard = {}
  if #hs > 0 then
    local recent = {}
    for i = math.max(1, #hs - 150), #hs do recent[#recent + 1] = hs[i] end
    for ci = #cand, 1, -1 do
      local c = cand[ci]
      for _, h in ipairs(recent) do
        local dx, dy = c.pos.x - h[1], c.pos.y - h[2]
        local d2 = dx * dx + dy * dy
        if d2 > 1600 and d2 < 40000 then table.insert(hard, table.remove(cand, ci)) break end
      end
    end
  end
  O.hardStarts = #hard
  local keys = {}
  for k in pairs(m.nodes) do keys[#keys + 1] = k end
  table.sort(keys)
  local out = {}
  local tries = 0
  while #out < n and (#cand > 0 or #hard > 0) and tries < 200 do
    if #cand == 0 then cand, hard = hard, {} end
    tries = tries + 1
    local useHard = (#out % 2 == 0) and #hard > 0      -- jeder 2. Start an schwieriger Stelle
    local c = useHard and table.remove(hard, math.random(#hard)) or table.remove(cand, math.random(#cand))
    -- Richtung = wohin eine echte Route von hier fuehrt (kein Wenden noetig)
    local p = cutAtTurn(m, map.getPath(c.k, keys[math.random(#keys)], 0.7))
    if p and #p > 6 and pathLen(m, p) > 80 then     -- Startrichtung nur aus wendefreiem Stueck (>= 80 m)
      local j = 2
      while j < #p and (m.nodes[p[j]].pos - c.pos):length() < 12 do j = j + 1 end
      local d = vec3(m.nodes[p[j]].pos.x - c.pos.x, m.nodes[p[j]].pos.y - c.pos.y, 0)
      if d:length() > 1 then
        d = d:normalized()
        -- auf die rechte Spur versetzen
        local r = m.nodes[c.k].radius or 4
        local off = (r >= 3.5) and math.min(r * 0.45, 2.2) or 0
        local right = vec3(d.y, -d.x, 0)
        local ps = c.pos + right * off
        out[#out + 1] = { pos = vec3(ps.x, ps.y, c.pos.z + 0.5), rot = quatFromDir(d, vec3(0, 0, 1)) }
      end
    end
  end
  math.randomseed(os.time())
  return out
end

local function checkNewModel()
  local fh = io.open("apex/current.txt", "r")
  if not fh then return end
  local name = (fh:read("*l") or ""):gsub("%s", ""); fh:close()
  if name ~= "" and name ~= modelName and loadNet(name) then O.newModel = name; logOpen() end
  local fa = io.open("apex/assist.txt", "r")
  if fa then local x = tonumber(fa:read("*l") or ""); fa:close(); if x then P.assist = clamp(x, 0, 1) end end
  local fk = io.open("apex/maxkmh.txt", "r")    -- Lehrplan: Tempolimit waechst mit dem Koennen
  if fk then local x = tonumber(fk:read("*l") or ""); fk:close(); if x and P.laneKeep then P.maxKmh = clamp(x, 30, 200) end end
  local ft = io.open("apex/timescale.txt", "r") -- Zeitraffer (nur Training)
  if ft then local x = tonumber(ft:read("*l") or ""); ft:close(); if x then P.timeScale = clamp(x, 1, 4) end end
  local fn = io.open("apex/nacht.txt", "r")       -- Nachtmodus: Himmelskamera + mehr Zeitraffer (niemand schaut zu)
  if fn then P.night = (fn:read("*l") or ""):find("an") ~= nil; fn:close() end
  if VIS.on then P.assist = 0; P.maxKmh = VIS.cap or 30; P.timeScale = 1; P.night = false end
  if P.learn and not O.testMode then be:setSimulationTimeScale(P.night and (P.nightScale or 3) or (P.timeScale or 1)) end
end

-- Polizei aus: keine Verfolgungen, Polizeiautos aus dem Verkehr entfernen (bei jedem Start + jedem Versuch)
local function noPolice()
  if not P.noPolice or not gameplay_police then return 0 end
  gameplay_police.enabled = false
  local n = 0
  local pv = gameplay_police.getPoliceVehicles and gameplay_police.getPoliceVehicles() or {}
  local me = be:getPlayerVehicle(0)
  for id, _ in pairs(pv) do
    if not (me and me:getID() == id) then
      if gameplay_traffic and gameplay_traffic.removeTraffic then pcall(gameplay_traffic.removeTraffic, id, true) end
      local o = be:getObjectByID(id)
      if o then o:delete(); n = n + 1 end
    end
  end
  return n
end
M.noPolice = function() local n = noPolice() return "Polizei aus (" .. n .. " Polizeiautos entfernt)" end

local function newAttempt(reason)
  pcall(noPolice)
  if (VIS.on or VIS.watch) and A.n > 0 then
    visSend(string.format("E|%d|%s|%.1f|%.1f|%d", A.n, (tostring(reason or ""):gsub("|", "/")), S.prog or 0, S.t or 0, S.crashes or 0))
  end
  if P.learn and O.free and reason and veh and (reason == "Crash" or reason == "von der Strasse" or reason == "Ueberschlag"
      or reason == "falsche Spur" or reason == "falsche Richtung") then
    local hp = veh:getPosition()
    local fh = io.open("apex/hotspots.csv", "a")
    if fh then fh:write(string.format("%.1f,%.1f,%s,%s\n", hp.x, hp.y, reason, levelId())); fh:close() end
  end
  if P.learn then
    logLine(string.format("END,%d,%s,%.2f,%.1f,%s,%d", A.n, VIS.on and VIS.model or modelName, S.t or 0, S.prog or 0, reason or "", isEval and 1 or 0))
    if LOG then LOG:flush() end
    checkNewModel()
  end
  if A.n > 0 then
    local r = attemptSummary(reason)
    A.list[#A.list + 1] = r
    if not A.best or r.strecke > A.best.strecke then A.best = r end
  end
  A.n = A.n + 1
  S = { t = 0, dist = 0, vmax = 0, offs = 0, crashes = 0, shifts = 0, routes = 0, netShifts = 0, ruleShifts = 0 }
  clock, lastShift, lastDir, lastSt = 0, -10, nil, 0
  if ROUTE and P.varyStart then
    -- wechselnde Startpunkte: 0 / 25 / 50 / 75 % der Runde
    local frac = ({ 0, 0.25, 0.5, 0.75 })[(A.n % 4) + 1]
    local i = math.max(1, math.floor(N * frac))
    local p1, p2 = ROUTE.points[i], ROUTE.points[math.min(N, i + 3)]
    local dir = vec3(p2[1] - p1[1], p2[2] - p1[2], 0):normalized()
    startPose = { pos = vec3(p1[1], p1[2], p1[3] + 0.5), rot = quatFromDir(dir, vec3(0, 0, 1)) }
    O.startFrac = frac
  end
  if O.free then
    -- feste, gute Startpunkte pro Generation (Champion + Herausforderer fahren dieselben)
    local gen = 0
    local fg = io.open("apex/gen.txt", "r")
    if fg then gen = tonumber(fg:read("*l") or "") or 0; fg:close() end
    if gen ~= O.startGen or not O.starts then
      O.startGen = gen
      O.starts = pickGoodStarts(gen, 6)
    end
    -- Kamera-Netz: eigene Startpunkte (viele Orte, nur Asphalt - auf Feldwegen ohne Markierung sieht es noch nichts);
    -- die Generations-Startpunkte von APEX bleiben unberuehrt (Champion + Herausforderer fahren dieselben)
    local starts = O.starts
    if VIS.on then
      if A.n % 3 == 0 or not O.visStarts or #O.visStarts == 0 then O.visStarts = pickGoodStarts(5000 + A.n, 6, 0.9) end
      if #O.visStarts > 0 then starts = O.visStarts end
    end
    if #starts > 0 then
      O.startSlot = (A.n % #starts) + 1
      local st0 = starts[O.startSlot]
      startPose = { pos = st0.pos, rot = st0.rot }
    end
  end
  if startPose and veh then
    veh:queueLuaCommand("obj:requestReset(RESET_PHYSICS)")
    spawn.safeTeleport(veh, startPose.pos, startPose.rot)
    veh:queueLuaCommand("controller.mainController.setGearboxMode('realistic') controller.mainController.shiftToGearIndex(0)")
    -- Batterie + Tank voll (Reset laedt die Starterbatterie nicht -> nach Stunden springt der Motor nicht mehr an)
    veh:queueLuaCommand("for _, n in ipairs({'starterBattery','mainTank'}) do local s = energyStorage.getStorage(n) if s and s.setRemainingRatio then s:setRemainingRatio(1) end end")
  end
  S.lastDmg = nil
  offT, stuckT = 0, 0
  path, rad, cum, idx = {}, {}, {}, 1   -- Route erst nach dem Teleport neu planen
  O.wait = 0
  lapStart = 0
  SQ = nil
  O.rev, O.revN, O.stuckOut, O.blockT, O.wrongLaneT, O.engineDead, O.crankN = nil, 0, false, 0, 0, false, 0
  O.standT, slowT = 0, 0
  O.progMark, O.progT, O.evCrash, O.totalDmg = nil, 0, 0, 0
  prevCum = nil
  isEval = P.evalEvery > 0 and (A.n % P.evalEvery == 0)
end

-- ---------- Gehirn-Fenster ----------
local showBrain = true
local IN_LABELS = { "Tempo", "Rutschen", "Drehen", "Drehzahl", "Last", "Gang", "Str 10m", "Str 20m", "Str 40m", "Str 80m", "Str 150m", "Mitte", "Winkel", "Breite" }
local OUT_LABELS = { "Lenkung", "Gas", "Bremse", "Kupplung", "Runter", "Halten", "Hoch", "Rueckwaerts" }
local BRAIN_N = 32           -- gezeigte Neuronen je Schicht (die wichtigsten)
local runMax = {}
local function bcol(r, g, b, a) return im.GetColorU322(im.ImVec4(r, g, b, a)) end
local function drawBrain()
  if not showBrain or mode == "aus" or not NET or not ACT[1] then return end
  if not BRAIN then buildBrain(BRAIN_N) end
  local gearIdx = 6
  for gi = 6, 13 do if (ACT[0][gi] or 0) > (ACT[0][gearIdx] or 0) then gearIdx = gi end end
  local inIdx = { 1, 2, 3, 4, 5, gearIdx, 17, 21, 25, 31, 37, 38, 39, 40 }
  local L = #NET.layers
  -- Spalten: Eingaenge, versteckte Schichten (Auswahl), Ausgaenge
  local cols = { inIdx }
  for li = 1, L - 1 do cols[#cols + 1] = BRAIN[li] end
  local nOut = #NET.layers[L].W
  local outs = {}
  for k = 1, math.min(nOut, 8) do outs[k] = k end
  cols[#cols + 1] = outs
  local W, H = 760, 560
  im.SetNextWindowBgAlpha(0.82)
  im.SetNextWindowPos(im.ImVec2(20, 560), im.Cond_FirstUseEver)
  if im.Begin("APEX Gehirn", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    if VIS.on or VIS.watch then visRect("brain") end
    local o = im.GetCursorScreenPos()
    local dl = im.GetWindowDrawList()
    im.Dummy(im.ImVec2(W, H))
    local x0, x1 = o.x + 80, o.x + W - 90
    local pos = {}
    for c = 1, #cols do
      pos[c] = {}
      local n = #cols[c]
      local x = x0 + (x1 - x0) * (c - 1) / (#cols - 1)
      for k = 1, n do pos[c][k] = { x = x, y = o.y + 14 + (H - 28) * (k - 0.5) / n } end
    end
    -- Aktivierungswert je Knoten (0..1 normiert ueber laufendes Maximum)
    local function val(c, k)
      local li = c - 1
      local a
      if c == 1 then a = ACT[0][cols[1][k]] or 0
      else a = ACT[li][cols[c][k]] or 0 end
      if c == #cols then
        if k == 1 then a = math.tanh(a) elseif k <= 4 or k == 8 then a = 1 / (1 + math.exp(-a)) end
      end
      local key = c * 1000 + k
      runMax[key] = math.max((runMax[key] or 0.5) * 0.999, math.abs(a), 0.3)
      return a / runMax[key]
    end
    -- Verbindungen (bei vielen Neuronen nur die staerksten zeichnen)
    for c = 1, #cols - 1 do
      local Wm = NET.layers[c].W
      local thr = 0.04 * math.max(1, math.sqrt(#cols[c] * #cols[c + 1] / 144))
      for k2 = 1, #cols[c + 1] do
        local row = Wm[cols[c + 1][k2]]
        for k1 = 1, #cols[c] do
          local w = row[cols[c][k1]] or 0
          local src = (c == 1) and (ACT[0][cols[1][k1]] or 0) or (ACT[c - 1][cols[c][k1]] or 0)
          local flow = w * src
          local a = math.min(1, math.abs(flow) * 1.5)
          if a > thr then
            local cc = flow > 0 and bcol(0.2, 0.9, 1.0, a * 0.8) or bcol(1.0, 0.35, 0.2, a * 0.8)
            im.ImDrawList_AddLine(dl, im.ImVec2(pos[c][k1].x, pos[c][k1].y), im.ImVec2(pos[c + 1][k2].x, pos[c + 1][k2].y), cc, 0.6 + a * 1.8)
          end
        end
      end
    end
    -- Knoten
    for c = 1, #cols do
      for k = 1, #cols[c] do
        local v = val(c, k)
        local g = math.min(1, math.abs(v))
        local p = im.ImVec2(pos[c][k].x, pos[c][k].y)
        if g > 0.5 then im.ImDrawList_AddCircleFilled(dl, p, 6 + g * 4, bcol(0.3, 0.9, 1.0, (g - 0.5) * 0.5), 16) end  -- Gluehen
        local cc = v >= 0 and bcol(0.15 + 0.85 * g, 0.6 + 0.4 * g, 1.0, 0.35 + 0.65 * g) or bcol(1.0, 0.35 + 0.3 * (1 - g), 0.2, 0.35 + 0.65 * g)
        im.ImDrawList_AddCircleFilled(dl, p, 3 + g * 3, cc, 12)
      end
    end
    -- Beschriftung
    local white = bcol(1, 1, 1, 0.9)
    for k = 1, #IN_LABELS do
      im.ImDrawList_AddText1(dl, im.ImVec2(o.x, pos[1][k].y - 7), white, IN_LABELS[k])
    end
    local sh = O.sh or 0
    for k = 1, #cols[#cols] do
      local txt = OUT_LABELS[k]
      if k == 1 then txt = string.format("Lenkung %s", (O.st or 0) > 0.05 and "R" or ((O.st or 0) < -0.05 and "L" or "|")) end
      if k == 2 then txt = string.format("Gas %d%%", math.floor((O.th or 0) * 100)) end
      if k == 3 then txt = string.format("Bremse %d%%", math.floor((O.br or 0) * 100)) end
      if k == 4 then txt = string.format("Kuppl %d%%", math.floor((O.cl or 0) * 100)) end
      if k == 8 then txt = string.format("Rueckw. %d%%", math.floor((O.rvNet or 0) * 100)) end
      local hl = (k == 5 and sh < 0) or (k == 6 and sh == 0) or (k == 7 and sh > 0) or (k == 8 and O.rev ~= nil)
      im.ImDrawList_AddText1(dl, im.ImVec2(pos[#cols][k].x + 14, pos[#cols][k].y - 7), hl and bcol(1, 0.9, 0.2, 1) or white, txt)
    end
    -- Kopfzeile: Groesse, aktiv (feuert gerade), genutzt (hat schon Ausgangsgewicht = gelernt)
    local parts = {}
    for li = 1, L - 1 do
      local n, act = #NET.layers[li].W, 0
      local A = ACT[li]
      if A then for j = 1, n do if (A[j] or 0) > 0 then act = act + 1 end end end
      parts[#parts + 1] = string.format("%d (aktiv %d, genutzt %d)", n, act, (BRAIN.used and BRAIN.used[li]) or 0)
    end
    im.ImDrawList_AddText1(dl, im.ImVec2(o.x + 80, o.y - 2), bcol(0.75, 0.75, 0.75, 1),
      string.format("je %d wichtigste von: %s", BRAIN_N, table.concat(parts, "  |  ")))
  end
  im.End()
end
-- Gehirn des Kamera-Netzes (Daten kommen von Python: N = Aktivitaet, W = Gewichte), frei verschiebbar
local VB_IMG, VB_IMG_FOR = nil, nil
local function drawVisionBrain()
  if not showBrain or mode == "aus" or not (VIS.on or VIS.watch) then return end
  local Wd, Ad = VIS.vbW, VIS.vbA
  if not Wd or not Ad or not Wd.n or not Ad.a or visNow() - (VIS.vbT or 0) > 3 then
    -- Fenster trotzdem zeigen (sonst sucht man es): Hinweis statt Neuronen
    im.SetNextWindowBgAlpha(0.82)
    im.SetNextWindowPos(im.ImVec2(800, 560), im.Cond_FirstUseEver)
    if im.Begin("APEX Vision Gehirn", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
      visRect("vbrain")
      im.TextColored(im.ImVec4(0.7, 0.7, 0.7, 1), "wartet auf das Kamera-Netz (Python-Fahrer laeuft ohne Netz oder startet gerade)")
    end
    im.End()
    return
  end
  local W, H = 760, 380
  im.SetNextWindowBgAlpha(0.82)
  im.SetNextWindowPos(im.ImVec2(800, 560), im.Cond_FirstUseEver)
  if im.Begin("APEX Vision Gehirn", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    visRect("vbrain")
    local o = im.GetCursorScreenPos()
    local dl = im.GetWindowDrawList()
    im.Dummy(im.ImVec2(W, H))
    local white, grey = bcol(1, 1, 1, 0.9), bcol(0.75, 0.75, 0.75, 1)
    -- was das Netz gerade sieht (verkleinertes Kamerabild)
    local iw, ih, cs = Ad.iw or 32, Ad.ih or 16, 5
    if VB_IMG_FOR ~= Ad then
      VB_IMG, VB_IMG_FOR = {}, Ad
      local hex = Ad.img or ""
      for k = 0, iw * ih - 1 do
        local p = k * 6 + 1
        VB_IMG[k] = bcol((tonumber(hex:sub(p, p + 1), 16) or 0) / 255, (tonumber(hex:sub(p + 2, p + 3), 16) or 0) / 255,
                         (tonumber(hex:sub(p + 4, p + 5), 16) or 0) / 255, 1)
      end
    end
    local ix, iy = o.x + 4, o.y + 40
    for yy = 0, ih - 1 do
      for xx = 0, iw - 1 do
        im.ImDrawList_AddRectFilled(dl, im.ImVec2(ix + xx * cs, iy + yy * cs), im.ImVec2(ix + (xx + 1) * cs, iy + (yy + 1) * cs), VB_IMG[yy * iw + xx] or white)
      end
    end
    im.ImDrawList_AddText1(dl, im.ImVec2(ix, iy - 18), grey, "Kamerabild")
    -- Spalten: 4 Schichten (Auswahl) + 8 Ausgaenge
    local cols = {}
    for c = 1, 4 do cols[c] = Wd.n[c] or 0 end
    cols[5] = 8
    local x0, x1 = o.x + 230, o.x + W - 120
    local pos = {}
    for c = 1, 5 do
      pos[c] = {}
      local x = x0 + (x1 - x0) * (c - 1) / 4
      for k = 1, cols[c] do pos[c][k] = { x = x, y = o.y + 40 + (H - 54) * (k - 0.5) / cols[c] } end
    end
    local function act(c, k)
      if c <= 4 then return (Ad.a[c] and Ad.a[c][k]) or 0 end
      local v = (Ad.o and Ad.o[k]) or 0
      return k == 1 and math.abs(v) or v
    end
    local q = Wd.q or 9
    for c = 1, 4 do
      local Wm = Wd.w and Wd.w[c]
      if Wm then
        for k1 = 1, cols[c] do
          local src = act(c, k1)
          if src > 0.05 then
            local row = Wm[k1] or {}
            for k2 = 1, cols[c + 1] do
              local flow = src * (row[k2] or 0) / q
              local a = math.min(1, math.abs(flow) * 1.3)
              if a > 0.1 then
                local cc = flow > 0 and bcol(0.2, 0.9, 1.0, a * 0.8) or bcol(1.0, 0.35, 0.2, a * 0.8)
                im.ImDrawList_AddLine(dl, im.ImVec2(pos[c][k1].x, pos[c][k1].y), im.ImVec2(pos[c + 1][k2].x, pos[c + 1][k2].y), cc, 0.6 + a * 1.6)
              end
            end
          end
        end
      end
    end
    for c = 1, 5 do
      for k = 1, cols[c] do
        local g = math.min(1, math.abs(act(c, k)))
        local p = im.ImVec2(pos[c][k].x, pos[c][k].y)
        if g > 0.5 then im.ImDrawList_AddCircleFilled(dl, p, 6 + g * 4, bcol(0.3, 0.9, 1.0, (g - 0.5) * 0.5), 16) end
        im.ImDrawList_AddCircleFilled(dl, p, 3 + g * 3, bcol(0.15 + 0.85 * g, 0.6 + 0.4 * g, 1.0, 0.35 + 0.65 * g), 12)
      end
    end
    local names = Wd.names or {}
    for c = 1, 4 do                                      -- Name + "aktiv/gesamt" in zwei Zeilen (ueberlappt sonst)
      im.ImDrawList_AddText1(dl, im.ImVec2(pos[c][1].x - 30, o.y + 2), grey, names[c] or "")
      im.ImDrawList_AddText1(dl, im.ImVec2(pos[c][1].x - 30, o.y + 17), grey,
        string.format("%d/%d", (Ad.on and Ad.on[c]) or 0, (Wd.sizes and Wd.sizes[c]) or 0))
    end
    local outs = Wd.out or {}
    for k = 1, 8 do
      local v = (Ad.o and Ad.o[k]) or 0
      local txt = (k == 1) and string.format("%s %+.2f", outs[k] or "", v) or string.format("%s %.2f", outs[k] or "", v)
      im.ImDrawList_AddText1(dl, im.ImVec2(pos[5][k].x + 10, pos[5][k].y - 7), white, txt)
    end
    im.ImDrawList_AddText1(dl, im.ImVec2(o.x + 4, o.y + 2), bcol(0.45, 0.85, 1, 1),
      VIS.on and "Kamera-Netz FAEHRT" or "Kamera-Netz lernt mit")
    im.ImDrawList_AddText1(dl, im.ImVec2(o.x + 4, iy + ih * cs + 8), grey, "aktiv = feuert gerade")
  end
  im.End()
end

function M.brain(on) showBrain = on ~= false return "Gehirn " .. tostring(showBrain) end

-- ---------- Hauptschleife ----------
local lastSt, lastUserGear = 0, nil
-- APEX-Kamera: eigene Render-Ansicht fest an der Motorhaube, OHNE UI (Overlay, Apps, Fenster). Das Bild erscheint im
-- verschiebbaren Fenster "APEX Kamera" und genau dieses Bild nimmt Python auf -> die Spielkamera/UI ist frei waehlbar.
local CAM = { name = "apexKamera" }
-- APEX-Kamera-Fenster verschieben (es darf von keinem anderen Fenster verdeckt sein, sonst wird das Lernbild grau)
M.camPos = function(x, y) CAM.place = { x or 600, y or 20 } return "APEX Kamera -> " .. CAM.place[1] .. "," .. CAM.place[2] end
-- Kamera FEST am Auto montiert: Lage aus den Referenz-Knoten des Fahrzeugs (wie BeamNGs Onboard-Kamera), gesetzt
-- direkt vor dem Rendern -> kein Nachziehen/Zittern, keine Kamera-Effekte (kein Wackeln, kein Zoom, kein Glaetten)
local camV = {}
local function camPose()
  if not CAM.rv or not veh then return end
  local id = veh:getID()
  if CAM.rnVeh ~= id then
    local vd = core_vehicle_manager and core_vehicle_manager.getVehicleData(id)
    CAM.rn = vd and vd.vdata and vd.vdata.refNodes and vd.vdata.refNodes[0]
    CAM.rnVeh = id
  end
  local rn = CAM.rn
  local base = vec3(veh:getPositionXYZ())
  local d, u, o
  if rn and rn.ref and rn.back and rn.left then
    local ref = vec3(veh:getNodePositionXYZ(rn.ref))
    d = ref - vec3(veh:getNodePositionXYZ(rn.back)); d:normalize()
    local lf = ref - vec3(veh:getNodePositionXYZ(rn.left)); lf:normalize()
    u = -(d:cross(lf)); u:normalize()
    o = base + ref
  else
    d, u, o = V(veh:getDirectionVector()), V(veh:getDirectionVectorUp()), base
  end
  local rgt = d:cross(u)
  local mat = MatrixF(true)
  mat:createOrientFromDirUp(d, u)
  mat:setPosition(o + d * P.camFwd + rgt * P.camRight + u * P.camUp)
  CAM.rv.cameraMatrix = mat
end
M.onPreRender = function()
  local ok, err = pcall(camPose)
  if not ok and not O.camPoseErr then O.camPoseErr = true; log("E", "apex", "APEX-Kamera Lage: " .. tostring(err)) end
end
local function camDestroy()
  if CAM.rv then pcall(function() RenderViewManagerInstance:destroyView(CAM.rv) end) end
  CAM.rv, CAM.rect = nil, nil
end
local function camUpdate()
  if not (VIS.on or VIS.watch) or not veh or not im or not RenderViewManagerInstance then return end
  local w, h = P.camW, P.camH
  if CAM.rv and CAM.res ~= w * 10000 + h then camDestroy() end     -- Aufloesung geaendert -> neu anlegen
  if not CAM.rv then
    CAM.res = w * 10000 + h
    CAM.rv = RenderViewManagerInstance:getOrCreateView(CAM.name)
    CAM.rv.luaOwned = true
    CAM.rv.renderCubemap = false
    CAM.rv.resolution = Point2I(w, h)
    CAM.rv.viewPort = RectI(0, 0, w, h)
    CAM.rv.namedTexTargetColor = CAM.name
    CAM.rv.frustum = Frustum.construct(false, math.rad(P.camFov), w / h, 0.1, 1500)
    CAM.rv.fov = P.camFov
    CAM.rv.renderEditorIcons = false
  end
  -- Lage wird in onPreRender gesetzt (camPose), damit Kamera und Auto im selben Bild-Zeitpunkt sind
  if CAM.place then im.SetNextWindowPos(im.ImVec2(CAM.place[1], CAM.place[2]), im.Cond_Always); CAM.place = nil
  else im.SetNextWindowPos(im.ImVec2(600, 20), im.Cond_FirstUseEver) end
  if im.Begin("APEX Kamera", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    local cp = im.GetCursorScreenPos()
    local tex = imUtils.texObj("#" .. CAM.name)
    local sw, sh = P.camShowW or w, P.camShowH or h      -- exakt halbe Groesse = 2x2-Mittelung (glatte Linien)
    if tex and tex.tex then
      im.Image(tex.tex:getID(), im.ImVec2(sw, sh))
      -- dasselbe Bild zusaetzlich in der Vordergrund-Ebene: kein anderes Fenster kann das Lernbild verdecken
      im.ImDrawList_AddImage(im.GetForegroundDrawList1(), tex.tex:getID(), im.ImVec2(cp.x, cp.y), im.ImVec2(cp.x + sw, cp.y + sh),
        im.ImVec2(0, 0), im.ImVec2(1, 1), 0xFFFFFFFF)
    end
    CAM.rect = { cp.x, cp.y, sw, sh, os.clock() }
  end
  im.End()
end

-- Kreuzungen der aktuellen Route (Strecke ab Routenbeginn), fuer den Navi-Befehl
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
local function visAfter(f, latE, v, yaw, gear, xst, xth, xbr, xcl, xsh, xrv, lat, human)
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
  local n = A.n
  if human then
    -- Elias faehrt: Lehrer = seine Eingaben; Navi unbekannt (er faehrt, wohin er will) -> "Spur folgen";
    -- alle 60 s ein neuer Abschnitt (n), damit der Trainer die Bilder laufend bekommt; teacher = 2 heisst "Mensch"
    tSt, tTh, tBr, tCl, tSh, tRv = xst, xth, xbr, xcl, xsh, xrv
    VIS.hseg = VIS.hseg or 1
    if clock - (VIS.hsegT or 0) > 60 or clock < (VIS.hsegT or 0) then VIS.hseg, VIS.hsegT = VIS.hseg + 1, clock end
    n = 100000 + VIS.hseg
  end
  VIS.lab = { st = tSt, th = tTh, br = tBr, cl = tCl, sh = tSh, rv = tRv }
  local offLim = P.laneKeep and math.max(4, (rad[idx] or 4) + 1.5) or 10
  VIS.cmd = human and 0 or visCmd()
  local nums = { n, clock, v, rpm, P.maxRpm, gear, P.maxKmh or 0, VIS.cmd, tSt, tTh, tBr, tCl, tSh, tRv,
                 xst, xth, xbr, xcl, xsh, xrv, latE or 0, f[39] or 0, S.prog or 0, S.crashes or 0,
                 (lat or 0) > offLim and 1 or 0, human and 2 or (VIS.byTeacher and 1 or 0) }
  local q = {}
  for i = 1, #nums do q[i] = string.format("%.4f", nums[i]) end
  local fs = {}
  for i = 1, #f do fs[i] = string.format("%.5f", f[i]) end
  visSend("T|" .. table.concat(q, ",") .. "|" .. table.concat(fs, ","))
  -- sichtbare APEX-Fenster (zuletzt vor < 1 s gezeichnet) -> Python deckt sie im Lernbild grau ab
  local nowc = os.clock()
  if nowc - (VIS.rectT or 0) > 0.5 then
    VIS.rectT = nowc
    local rs = {}
    for _, w in pairs(VIS.rects) do
      if nowc - w[5] < 1 then rs[#rs + 1] = string.format("%.0f,%.0f,%.0f,%.0f", w[1], w[2], w[3], w[4]) end
    end
    visSend("U|" .. table.concat(rs, "|"))
    if CAM.rect and nowc - CAM.rect[5] < 1 then
      visSend(string.format("K|%.0f,%.0f,%.0f,%.0f", CAM.rect[1], CAM.rect[2], CAM.rect[3], CAM.rect[4]))
    end
  end
end

local function onUpdate(dtReal, dtSim)
  M.simTotal = (M.simTotal or 0) + (dtSim or 0); M.realTotal = (M.realTotal or 0) + (dtReal or 0)
  if mode == "aus" then return end
  if P.night and mode == "fahrt" and not O.testMode then
    O.camT = (O.camT or 0) + (dtReal or 0)
    if O.camT > 5 then O.camT = 0; M._skyCam() end
  end
  veh = be:getPlayerVehicle(0)
  if not veh then return end
  veh:queueLuaCommand(VEH_QUERY)
  local okO, errO = pcall(drawOverlay)                 -- ein Anzeigefehler darf nie das Fahren/Lernen stoppen
  if not okO then
    if not O.ovErr then O.ovErr = true; log("E", "apex", "Overlay: " .. tostring(errO)) end
  end
  local okC, errC = pcall(camUpdate)
  if not okC and not O.camErr then O.camErr = true; log("E", "apex", "APEX-Kamera: " .. tostring(errC)) end
  local okV, errV = pcall(drawVisionBrain)
  if not okV and not O.vbErr then O.vbErr = true; log("E", "apex", "Vision-Gehirn: " .. tostring(errV)) end
  local okB, errB = pcall(drawBrain)
  if not okB and not O.brainErr then O.brainErr = true; log("E", "apex", "Gehirn: " .. tostring(errB)) end
  local dt = dtSim or 0
  if #path < 2 then
    O.wait = (O.wait or 0) + dt
    if O.wait > 0.8 then
      O.wait = 0
      if planRoute() then O.planFails = 0; if clock == 0 then O.noRouteRow = 0 end
      else
        O.planFails = (O.planFails or 0) + 1
        if O.planFails >= 3 and mode == "fahrt" then
          O.planFails = 0
          -- Startpunkt ohne brauchbare Route: fuer diese Generation streichen (sonst kostet er jeden 6. Start)
          if O.free and O.starts and O.startSlot and clock == 0 then
            table.remove(O.starts, O.startSlot); O.droppedStarts = (O.droppedStarts or 0) + 1
            O.noRouteRow = (O.noRouteRow or 0) + 1
            -- zu wenige oder dauernd schlechte Startpunkte -> komplett neue wuerfeln (nie mehr Endlos-Schleife)
            if #O.starts < 2 or O.noRouteRow >= 4 then
              O.startSeed = (O.startSeed or 0) + 1
              O.starts = pickGoodStarts((O.startGen or 0) * 100 + O.startSeed, 6)
              O.noRouteRow = 0
              log("I", "apex", "neue Startpunkte gewuerfelt: " .. #O.starts)
            end
          end
          newAttempt("keine Route")
        end
      end
    end
    if mode == "fahrt" then send(0, 0, 1, 1) end
    return
  end
  if dt <= 0 then return end
  clock = clock + dt
  local pos, d = V(veh:getPosition()), V(veh:getDirectionVector())
  local h = math.sqrt(d.x * d.x + d.y * d.y)
  local fx, fy = d.x / h, d.y / h
  local yaw = 0
  if lastDir then
    local da = math.atan2(fy, fx) - math.atan2(lastDir.y, lastDir.x)
    if da > math.pi then da = da - 2 * math.pi elseif da < -math.pi then da = da + 2 * math.pi end
    yaw = da / dt
  end
  lastDir = { x = fx, y = fy }
  local vel = V(veh:getVelocity())
  local v = vel:length()
  local lat
  idx, lat = closest(pos)
  if ROUTE then
    if (S.prog or 0) >= ROUTE.length - 5 and clock > 20 then
      -- volle Rundenlaenge gefahren (egal ab welchem Startpunkt)
      do
        local lt = clock - lapStart
        S.laps = (S.laps or 0) + 1
        S.lastLap = lt
        if not S.bestLap or lt < S.bestLap then S.bestLap = lt end
        A.bestLap = (not A.bestLap or lt < A.bestLap) and lt or A.bestLap
        A.laps = A.laps or {}
        A.laps[#A.laps + 1] = { versuch = A.n, zeit = math.floor(lt * 10) / 10 }
        if mode == "fahrt" then
          O.lastReason = string.format("RUNDE GESCHAFFT (%.1f s)", lt)
          newAttempt(string.format("Runde %.1f", lt))
          return
        end
      end
    end
    if idx > 2 * N then idx = idx - N end
    if lat > 25 then buildLoop(pos); idx, lat = closest(pos) end
  elseif cum[#cum] - cum[idx] < 170 or lat > 25 then
    if not planRoute() then
      if mode == "fahrt" and (cum[#cum] - cum[idx] < 20 or lat > 25) then newAttempt("keine Route") return end
      if cum[#cum] - cum[idx] < 20 or lat > 25 then return end
    end
    prevCum = nil; S.routes = (S.routes or 0)
    idx, lat = closest(pos)
  end
  local f, latE = features(pos, fx, fy, vel, yaw)
  local o = forward(f)                              -- immer: das Sensor-Gehirn zeigt auch dann Aktivitaet, wenn Vision faehrt
  local st = math.tanh(o[1])
  local th = 1 / (1 + math.exp(-o[2])) * P.thrScale
  local br = 1 / (1 + math.exp(-o[3]))
  local cl = 1 / (1 + math.exp(-o[4]))
  local sh = (o[5] > o[6] and o[5] > o[7]) and -1 or ((o[7] > o[6] and o[7] > o[5]) and 1 or 0)
  O.v, O.lat, O.sh, O.launch, O.cl = v * 3.6, latE, sh, false, cl
  -- v4: 8. Ausgang = will rueckwaerts (alte 7er-Netze: nie)
  local rv = (o[8] ~= nil) and 1 / (1 + math.exp(-o[8])) or 0
  if VIS.watch and not VIS.on then visPoll() end
  if VIS.on then st, th, br, cl, sh, rv = visAction() end
  if VIS.on or VIS.watch then
    if VIS.resetWhy and mode == "fahrt" then          -- Python: Pruefung Start/bestanden o. ae. -> neuer Versuch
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

  if mode == "fahrt" then
    -- Stuetzraeder: Pure-Pursuit-Spurhalter lenkt anteilig mit
    local L = math.max(10, v * 1.3)   -- weiter vorausschauen = ruhigere Linie
    local tp = atDist(L)
    local ex, ey = toEgo(tp - pos, fx, fy)
    local pp = clamp(-math.atan2(ey, ex) * P.ppGain, -1, 1)  -- BeamNG: +Lenkung = rechts
    O.pp, O.netSt = pp, st
    st = (1 - P.assist) * st + P.assist * pp
    -- Gierdaempfung: bremst Pendeln (yaw>0 = links drehen, +Lenkung = rechts)
    if not O.slide and not VIS.on then st = st + P.yawDamp * yaw end
    -- Lenkgrenze nach Tempo (bei 60 km/h ca. 0.4)
    local smax = clamp(7 / (v + 3), 0.25, 1)
    local vlat = f[2] * 5
    O.slide = math.abs(vlat) > 2.5
    if O.slide then smax = math.max(smax, 0.7) end  -- Gegenlenken erlauben
    -- Erkundung Lenkung (vor Daempfung, damit sie gedaempft wird)
    if P.learn and not isEval and not VIS.on then st = st + NZ.st end
    st = clamp(st, -smax, smax)
    -- Daempfung (Tiefpass) + Ratenlimit
    local a = clamp(dt / (P.steerSmooth + dt), 0, 1)
    local tgt = lastSt + (st - lastSt) * a
    st = lastSt + clamp(tgt - lastSt, -P.steerRate * dt, P.steerRate * dt); lastSt = st
    local gear = E.gear or 0
    -- Blockiert? (drueckt Gas ohne vorwaerts zu kommen, oder steht lange hinter einem Auto) -> zuruecksetzen
    if not O.rev and not SQ and v < 0.8 then
      local pushing = th > 0.3 and not O.lead
      local behind = O.lead and O.lead.d < 9
      local wall = O.rays and (O.rays[1] or 50) < 3.0          -- Wand/Leitplanke direkt vorne
      if pushing or behind or wall then O.blockT = (O.blockT or 0) + dt else O.blockT = 0 end
      if (pushing and O.blockT > 3) or ((behind or wall) and O.blockT > 2.5) then
        O.revN = (O.revN or 0) + 1
        O.blockT = 0
        if O.revN > (P.recover and P.revMax or 3) then O.stuckOut = true      -- Befreiungsversuche aufgebraucht
        else O.rev = { t = 0, startPos = pos, by = "Regel" }; S.reverses = (S.reverses or 0) + 1 end
      end
    elseif v >= 0.8 then O.blockT = 0 end
    -- v4: das Netz darf selbst rueckwaerts fahren (nur fast im Stand) - lernt es aus den Regel-Manoevern
    if not O.rev and not SQ and v < 1.5 and rv > 0.5 and clock > 2 then
      O.rev = { t = 0, startPos = pos, by = "Netz" }; S.netReverses = (S.netReverses or 0) + 1
    end
    -- Notfall-Anfahrhilfe: nur wenn APEX > 3 s steht. Schleifende Kupplung nach Drehzahl.
    if v < 1.0 then S.standT = (S.standT or 0) + dt else S.standT = 0 end
    if not O.rev and v < 1.0 and gear <= 0 and clock - lastShift > 0.4 then shiftTo(1); lastShift = clock end
    if not O.rev and ((S.standT or 0) > 3 or (O.helping and v < P.launchSpeed)) then
      O.launch, O.helping = true, true
      local rpm = E.rpm or 0
      th, br = 0.5, 0
      cl = clamp(1 - (rpm - 1800) / 1500, 0, 1) -- Kupplung kommt mit steigender Drehzahl
      if gear ~= 1 and clock - lastShift > 0.3 then shiftTo(1); lastShift = clock end
      sh = 0
    else
      O.helping = false
    end
    if O.launch or O.rev then
      -- nichts weiter
    elseif sh ~= 0 and clock - lastShift > P.shiftCooldown then
      local target = clamp(gear + sh, 1, 6)
      local rpm = E.rpm or 0
      if sh < 0 and rpm > P.maxRpm * 0.62 then target = gear; S.blocked = (S.blocked or 0) + 1 end -- wuerde ueberdrehen
      if sh > 0 and rpm < 3000 then target = gear; S.blocked = (S.blocked or 0) + 1 end           -- zu frueh
      if target ~= gear then shiftTo(target); S.shifts = S.shifts + 1; S.netShifts = S.netShifts + 1; O.shiftBy = "Netz" end
      lastShift = clock
    elseif (E.rpm or 0) > P.maxRpm * P.ruleShiftUp and gear >= 1 and gear < 6 and clock - lastShift > P.shiftCooldown
        and not O.launch and (O.cl or 0) < 0.3 and v * 3.6 > 25 then   -- nur eingekuppelt (sonst Kaskade beim Anfahren)
      shiftTo(gear + 1); S.shifts = S.shifts + 1; S.ruleShifts = S.ruleShifts + 1; O.shiftBy = "Regel"
      lastShift = clock
    end
    -- Abwuergeschutz: langsam + niedrige Drehzahl im Gang -> Kupplung treten (wie ein Mensch beim Bremsen)
    if not O.launch and gear ~= 0 and (E.rpm or 9999) < 1100 and v < 5 and th < 0.3 then cl = 1 end
    -- Rueckwaerts-Manoever
    if O.rev then
      O.rev.t = O.rev.t + dt
      if gear ~= -1 and not SQ then shiftTo(-1) end
      local moved = (pos - O.rev.startPos):length()
      local stRule = clamp(-(O.pp or 0), -0.6, 0.6)          -- gegenlenken -> danach besser ausgerichtet
      local thRev = 0.35
      if O.rev.by == "Netz" then
        st = clamp((1 - P.assist) * (O.netSt or 0) + P.assist * stRule, -0.7, 0.7)
        thRev = clamp(O.thNet or 0.35, 0.3, 0.5)
      else
        st = stRule
      end
      if gear == -1 and not SQ then
        th, br = thRev, 0
        cl = clamp(1 - ((E.rpm or 0) - 1500) / 1500, 0, 1)   -- Kupplung schleifen lassen wie beim Anfahren
        if v > 2.2 then th, br = 0, clamp((v - 2.2) * 0.4, 0.1, 0.6); cl = 1 end   -- max ~8 km/h rueckwaerts
      else th, br = 0, 0 end
      -- hinten frei? (Wand-Fuehler hinten / Auto hinter mir)
      local rearBlocked = (O.rays and (O.rays[9] or 50) < 3.0) or (O.rearCar or 99) < 5.5
      local done = O.rev.t > 6 or moved > 8 or (rearBlocked and O.rev.t > 0.3)
      if O.rev.by == "Netz" and rv < 0.3 and O.rev.t > 1.0 then done = true end
      if done then
        O.rev = nil; th, br = 0, 0.6
        shiftTo(1)
      end
      sh = 0
    end
    -- Motor abgewuergt -> neu starten (Batterie vorher voll, nach 3 Fehlversuchen Neustart)
    -- Motor-tot-Erkennung nach ZEIT (Drehzahl pendelt beim Anlassen um 300 -> Zaehlen war falsch)
    local rpmNow = E.rpm or 0
    if clock < 1 or rpmNow > 600 then O.deadT = 0 else O.deadT = (O.deadT or 0) + dt end
    if (O.deadT or 0) > 8 then O.engineDead = true end
    if clock > 0.5 and (rpmNow < 300 or ((O.starting or 0) > 0 and rpmNow < 600)) then
      if (O.starting or 0) == 0 then
        veh:queueLuaCommand("local s = energyStorage.getStorage('starterBattery') if s and s.setRemainingRatio then s:setRemainingRatio(1) end")
      end
      O.starting = (O.starting or 0) + dt
      if O.starting < 1.5 then veh:queueLuaCommand("controller.mainController.setStarter(true)")
      else veh:queueLuaCommand("controller.mainController.setStarter(false)") O.starting = 0 end
      cl = 1
    else
      if O.starting and O.starting > 0 then veh:queueLuaCommand("controller.mainController.setStarter(false)") end
      O.starting = 0
    end
    -- Erkundung (nicht in Bewertungsversuchen)
    if P.learn and not isEval and not O.rev and not VIS.on then   -- kein Zufallsgas beim Zuruecksetzen
      NZ.t = NZ.t + dt
      if NZ.t > 0.4 then NZ.t = 0; NZ.st = gauss() * P.noiseSt; NZ.th = gauss() * P.noiseTh end
      th = clamp(th + NZ.th, 0, 1)
    end
    -- Kurven-Tempomat: sicheres Tempo aus Kruemmung voraus
    local vlim = 99
    for d = 2, 90, 4 do
      local a1, a2, a3 = atDist(d), atDist(d + 6), atDist(d + 12)
      local h1 = math.atan2(a2.y - a1.y, a2.x - a1.x)
      local h2 = math.atan2(a3.y - a2.y, a3.x - a2.x)
      local dh = math.abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
      if dh > 0.01 then
        local Rr = 6 / dh
        local vs = math.sqrt(P.aLat * Rr)
        vlim = math.min(vlim, math.sqrt(vs * vs + 2 * P.aBrake * math.max(0, d - v * 0.4)))
        if P.laneKeep and dh > 0.5 and d < 45 then vlim = math.min(vlim, 7) end  -- Abzweig/Kreuzung: max ~25 km/h
      end
    end
    vlim = math.min(vlim, P.maxKmh / 3.6)
    O.vlim = vlim * 3.6
    local w = math.max(P.assist, 0.35)
    -- Kamera-Netz faehrt: KEINE Hilfe (kein Kurven-Bremser, kein Abstandshalter, keine Schleuder-Gasreduktion) - es
    -- muss das selbst lernen; die Fahrlehrer-Vorgabe (Label) enthaelt Kurventempo und Abstand
    if VIS.on then w = 0 end
    if v > vlim and w > 0 then
      th = th * (1 - w)
      br = math.max(br, w * clamp((v - vlim) / 4, 0, 1))
      S.assistBrakes = (S.assistBrakes or 0) + dt
    end
    if O.slide then th = th * (1 - w) end
    -- Abstandshalter: Fahrzeug vor mir auf meiner Spur?
    O.lead = nil
    local rearC
    local myId = veh:getID()
    for i = 0, be:getObjectCount() - 1 do
      local o = be:getObject(i)
      if o and o:getID() ~= myId then
        local op = V(o:getPosition())
        local ex2, ey2 = toEgo(op - pos, fx, fy)
        if ex2 > 2 and ex2 < 80 and math.abs(ey2) < 2.6 then
          local ov = V(o:getVelocity())
          local closing = v - (ov.x * fx + ov.y * fy)          -- Annaeherung m/s
          if not O.lead or ex2 < O.lead.d then O.lead = { d = ex2, c = closing } end
        end
        if ex2 < -1 and ex2 > -12 and math.abs(ey2) < 2.4 then rearC = math.min(rearC or 99, -ex2) end
      end
    end
    O.rearCar = rearC
    if O.lead and not O.rev and not VIS.on then        -- beim Zuruecksetzen NICHT wegen des Autos vorne bremsen (war der Haenger)
      local gap = O.lead.d - 6
      local safe = math.max(4, v * 1.2)                             -- ~1,2 s Abstand
      local need = O.lead.c > 0 and (O.lead.c * O.lead.c) / (2 * math.max(gap, 1)) or 0  -- noetige Verzoegerung
      if gap < safe or need > 3 then
        th = 0
        br = math.max(br, clamp(need / 8 + (safe - gap) / safe * 0.5, 0.15, 1))
        S.followBrakes = (S.followBrakes or 0) + dt
      end
    end
    -- Mindestgas bei niedrigem Tempo (ausser APEX will bremsen)
    if v < 8.3 and br < 0.2 and not O.launch and not O.rev and not O.lead and (O.vlim or 999) > 15 and not VIS.on then th = math.max(th, 0.4) end
    -- Runterschalten wenn Drehzahl zu tief
    if not SQ and not O.launch and gear > 1 and v > 3 and (E.rpm or 9999) < 1700 and clock - lastShift > P.shiftCooldown then
      shiftTo(gear - 1); S.shifts = S.shifts + 1; S.ruleShifts = S.ruleShifts + 1; O.shiftBy = "Regel"; lastShift = clock
    end
    -- Schaltsperren
    -- (im Sequenzer unten): Kupplung rein -> Gang -> Kupplung raus
    if SQ then
      SQ.t = SQ.t + dt
      th = 0
      if SQ.t < 0.12 then cl = 1
      elseif not SQ.done then rawShift(SQ.target); SQ.done = true; cl = 1
      elseif SQ.t < 0.25 then cl = 1
      elseif SQ.t < 0.45 then cl = math.max(cl, 1 - (SQ.t - 0.25) / 0.2)
      else SQ = nil end
      O.shifting = SQ ~= nil
    end
    send(st, th, br, cl)
    O.prevSt, O.prevTh, O.prevBr = st, th, br
    -- Fortschritt entlang der Runde / Route
    do
      local c = cum[idx]
      if prevCum then
        local dlt = c - prevCum
        if ROUTE and dlt < -ROUTE.length / 2 then dlt = dlt + ROUTE.length end
        if dlt > -5 and dlt < 30 then S.prog = (S.prog or 0) + dlt end
      end
      prevCum = c
    end
    if VIS.on or VIS.watch then
      local xsh = (SQ and SQ.t < dt * 1.5) and (SQ.target > gear and 1 or -1) or 0   -- tatsaechlich geschaltet (Netz oder Regel)
      visAfter(f, latE, v, yaw, gear, st, th, br, cl, xsh, O.rev and 1 or 0, lat)
    end
    -- Protokoll 10 Hz: features + ausgefuehrte Aktion
    if P.learn and LOG then             -- v4: auch Rueckwaerts-Manoever aufzeichnen (letzte Spalte rv)
      logAcc = logAcc + dt
      if logAcc >= 0.1 then
        logAcc = 0
        local shc = 1
        if SQ and SQ.t < dt * 1.5 then shc = SQ.target > gear and 2 or 0 end
        local fs = {}
        for i = 1, #f do fs[i] = string.format("%.4f", f[i]) end
        logLine(string.format("S,%d,%s,%.2f,%.1f,%.2f,%d,%.3f,%.3f,%.3f,%.3f,%d,", A.n, VIS.on and VIS.model or modelName, clock, S.prog or 0, v,
          isEval and 1 or 0, st, th, br, cl, shc) .. table.concat(fs, ",") .. (O.rev and ",1" or ",0") .. "," .. tostring(math.min(O.evCrash or 0, 2)))
        O.evCrash = 0
      end
    end
  else -- Schatten: vergleichen
    local ug = E.gear
    local userSh = 0
    if lastUserGear and ug and ug ~= lastUserGear then userSh = ug > lastUserGear and 1 or -1; S.shifts = (S.shifts or 0) + 1 end
    lastUserGear = ug
    O.userSh = userSh
    if v > 3 then
      agree("Lenkung", math.abs(st - (E.st or 0)) < 0.12)
      agree("Gas", math.abs(th - (E.th or 0)) < 0.2)
      agree("Bremse", math.abs(br - (E.br or 0)) < 0.2)
      agree("Kupplung", math.abs(cl - (E.cl or 0)) < 0.25)
      O.shOk = (sh == userSh) or (sh == 0 and userSh == 0)
      if sh ~= 0 or userSh ~= 0 then agree("Schalten", sh == userSh) end
    end
    if VIS.watch then                                -- Kamera-Netz schaut Elias beim Fahren zu
      visAfter(f, latE, v, yaw, ug or 0, E.st or 0, E.th or 0, E.br or 0, E.cl or 0, userSh, (ug == -1) and 1 or 0, lat, true)
    end
  end
  O.st, O.th, O.br, O.cl = st, th, br, cl

  -- Statistik / Sicherheit
  S.t = clock; S.dist = (S.dist or 0) + v * dt
  if v < 120 then S.vmax = math.max(S.vmax or 0, v * 3.6) end
  local mo = map.objects[veh:getID()]
  local dmg = mo and mo.damage or 0
  local crashed = S.lastDmg and dmg - S.lastDmg > P.crashDamage
  if crashed then S.crashes = (S.crashes or 0) + 1; O.evCrash = (O.evCrash or 0) + 1 end
  S.lastDmg = dmg
  S.dmgStart = S.dmgStart or dmg
  O.totalDmg = dmg - S.dmgStart
  if mode == "fahrt" and P.restartOnCrash then
    -- Neustart-Regeln (West Coast / Strasse)
    local offLim = P.laneKeep and math.max(4, (rad[idx] or 4) + 1.5) or 10
    if lat > offLim then offT = offT + dt else offT = 0 end
    local legitSlow = O.lead ~= nil or (O.vlim or 999) < 20 or O.launch or SQ ~= nil or O.rev ~= nil
    -- falsche Spur: deutlich links der eigenen (rechten) Spur
    local r0 = rad[idx] or 0
    local laneOff = (P.laneKeep and r0 >= 3.5) and math.min(r0 * 0.45, 2.2) or 0
    O.wrongLane = laneOff > 0 and latE < -(laneOff + 0.8) and v > 2
    if O.wrongLane then O.wrongLaneT = (O.wrongLaneT or 0) + dt else O.wrongLaneT = 0 end
    if v * 3.6 < P.slowKmh and not legitSlow then slowT = slowT + dt else slowT = 0 end
    -- Stillstand ohne Ausnahme (auch beim Anfahren): sonst steht er ewig, wenn das Netz kein Gas gibt
    if v < 0.5 then O.standT = (O.standT or 0) + dt else O.standT = 0 end
    O.slowT = slowT
    local hd = math.abs(f[39] or 0)                  -- Winkel Auto <-> Strasse
    if hd > 1.75 and v > 2 then O.wrongT = (O.wrongT or 0) + dt else O.wrongT = 0 end
    local up = veh:getDirectionVectorUp()
    if up and up.z < 0.25 then O.flipT = (O.flipT or 0) + dt else O.flipT = 0 end
    local gearDead = clock > 1.5 and (E.gbBroken or (E.wear or 0) > P.maxGearWear)
    -- Fortschritts-Waechter: echte Sackgasse erst, wenn er P.noProgTime s lang keine 15 m vorankommt
    if (S.prog or 0) > (O.progMark or -1e9) + 15 then O.progMark, O.progT = S.prog or 0, 0 else O.progT = (O.progT or 0) + dt end
    local why
    if P.recover then
      -- Selbstbefreiung: Crash/Abflug/Wenden sind Vorfaelle (Strafe), Reset nur wenn wirklich nichts mehr geht
      if crashed and P.learn and O.free and clock - (O.lastHotT or -99) > 5 then
        O.lastHotT = clock
        local hp = veh:getPosition()
        local fh = io.open("apex/hotspots.csv", "a")
        if fh then fh:write(string.format("%.1f,%.1f,Crash,%s\n", hp.x, hp.y, levelId())); fh:close() end
      end
      if O.totalDmg > P.wreckDamage then why = "Wrack"
      elseif gearDead then why = string.format("Getriebe kaputt (Gang %d %.0f%%)", E.wearGear or 0, (E.wear or 0) * 100)
      elseif O.flipT > P.flipTime then why = "Ueberschlag"
      elseif lat > 30 and offT > 3 then why = "weit weg von der Strasse"
      elseif offT > P.offTime then why = P.laneKeep and "von der Strasse" or "Abflug"
      elseif O.wrongT > P.wrongTime then why = "falsche Richtung"
      elseif O.wrongLaneT > P.wrongLaneTime then why = "falsche Spur"
      elseif O.stuckOut or (O.progT or 0) > P.noProgTime then why = "festgefahren"
      elseif O.engineDead then why = "Motor springt nicht an"
      elseif (O.standT or 0) > P.standTime then why = "steht"
      elseif slowT > P.slowTime then why = "zu langsam"
      elseif clock > P.maxTime then why = "Zeitlimit" end
    elseif crashed then why = "Crash"
    elseif gearDead then why = string.format("Getriebe kaputt (Gang %d %.0f%%)", E.wearGear or 0, (E.wear or 0) * 100)
    elseif O.flipT > 1.0 then why = "Ueberschlag"
    elseif offT > 1.0 then why = P.laneKeep and "von der Strasse" or "Abflug"
    elseif O.wrongT > 2.0 then why = "falsche Richtung"
    elseif O.wrongLaneT > 3.0 then why = "falsche Spur"
    elseif O.stuckOut then why = "festgesteckt"
    elseif O.engineDead then why = "Motor springt nicht an"
    elseif (O.standT or 0) > P.standTime then why = "steht"
    elseif slowT > P.slowTime then why = "zu langsam"
    elseif clock > P.maxTime then why = "Zeitlimit" end
    if why then
      S.gearKills = (S.gearKills or 0) + (gearDead and 1 or 0)
      slowT, offT, O.wrongT, O.flipT, O.wrongLaneT, O.standT = 0, 0, 0, 0, 0, 0
      O.rev, O.revN, O.stuckOut, O.blockT, O.engineDead, O.crankN = nil, 0, false, 0, false, 0
      newAttempt(why)
      O.lastReason = why
      return
    end
  end
end

local function begin(newMode, opts)
  opts = opts or {}
  for k, v in pairs(opts) do P[k] = v end
  if P.dayTime and core_environment then pcall(core_environment.setTimeOfDay, { time = P.dayTime, play = false }) end
  pcall(noPolice)
  veh = be:getPlayerVehicle(0)
  if not veh then return "kein Fahrzeug" end
  if not loadNet(opts.model or modelName ~= "-" and modelName or "apex_v1") then return "Modell nicht gefunden" end
  S, clock, lastShift, lastDir, lastSt, lastUserGear = { t = 0, dist = 0, vmax = 0, offs = 0, crashes = 0, shifts = 0, routes = 0 }, 0, -10, nil, 0, nil
  if newMode == "fahrt" then veh:queueLuaCommand("ai.setMode('disabled') controller.mainController.setGearboxMode('realistic')") end
  startPose = { pos = V(veh:getPosition()), rot = quat(veh:getRotation()) }
  if opts.free then ROUTE, N = nil, 0; O.free = true; P.laneKeep = true; P.maxKmh = opts.maxKmh or 100; P.aLat = 6.0
  else O.free = false; P.laneKeep = false; P.maxKmh = 999 end
  if not opts.free and loadRoute() and newMode == "fahrt" then
    local p1 = ROUTE.points[1]
    local h = ROUTE.startHeading
    local dir = vec3(h[1], h[2], 0):normalized()
    startPose = { pos = vec3(p1[1], p1[2], p1[3] + 0.5), rot = quatFromDir(dir, vec3(0, 0, 1)) }
    veh:queueLuaCommand("obj:requestReset(RESET_PHYSICS)")
    spawn.safeTeleport(veh, startPose.pos, startPose.rot)
    path, rad, cum, idx, O.wait = {}, {}, {}, 1, 0
  end
  lapStart = 0
  A = { n = 1, list = {}, best = nil }
  S.netShifts, S.ruleShifts = 0, 0
  if newMode == "fahrt" and P.learn then logOpen() end
  if #path == 0 and ROUTE then mode = newMode return "APEX " .. newMode .. " (" .. modelName .. ") auf Elias-Runde " .. math.floor(ROUTE.length) .. " m" end
  if opts.free and P.learn and newMode == "fahrt" then
    mode = newMode; newAttempt("Start")
    return "APEX freie Fahrt (" .. modelName .. "): Start an neuem Startpunkt"
  end
  if not planRoute() then
    if opts.free and newMode == "fahrt" then mode = newMode; newAttempt("Start"); return "APEX freie Fahrt: springe an zufaelligen Start" end
    if newMode == "schatten" then mode = newMode return "APEX schaut zu (Route folgt, sobald du auf einer Strasse bist)" end
    return "keine Route"
  end
  mode = newMode
  return "APEX " .. newMode .. " (" .. modelName .. "), Route " .. math.floor(cum[#cum]) .. " m"
end

local function setAutopilot(on) local fa = io.open("apex/autopilot.txt", "w") if fa then fa:write(on and "an\n" or "aus\n") fa:close() end end
function M.start(opts)
  O.testMode = false
  setAutopilot(true)
  opts = opts or {}
  if opts.learn == nil then opts.learn = true end
  if opts.evalEvery == nil then opts.evalEvery = 3 end
  local r = begin("fahrt", opts)
  checkNewModel()
  -- Map merken (Waechter laedt nach einem Absturz dieselbe)
  local mf = getMissionFilename and getMissionFilename() or ""
  if mf ~= "" then local lf = io.open("apex/level.txt", "w") if lf then lf:write(mf .. "\n") lf:close() end end
  return r
end
-- Test: so wie Elias zuschaut - Echtzeit, kein Zufall, kein Protokoll, keine Modellwechsel
function M.test(opts)
  opts = opts or {}
  local cf = io.open("apex/champion.txt", "r") or io.open("apex/current.txt", "r")   -- Test = immer der Champion
  local cur = cf and (cf:read("*l") or ""):gsub("%s", "") or "apex_v1"
  if cf then cf:close() end
  opts.model = opts.model or cur
  if opts.free == nil then opts.free = true end
  opts.learn = false
  opts.evalEvery = 0
  be:setSimulationTimeScale(1)
  O.testMode = true
  setAutopilot(false)
  if commands.isFreeCamera() then commands.setGameCamera() end
  return begin("fahrt", opts) .. " [TEST: Echtzeit, ohne Zufall]"
end
function M.shadow(opts) return begin("schatten", opts) end
-- Elias faehrt selbst, das Kamera-Netz schaut zu und lernt seine Eingaben (kein Eingriff ins Auto, Echtzeit)
function M.mensch()
  M._keepAutopilot = false
  M.stop()                                         -- autopilot.txt = aus -> Waechter startet nichts neu
  local cf = io.open("apex/champion.txt", "r") or io.open("apex/current.txt", "r")   -- Gehirn-Anzeige = Champion
  local cur = cf and (cf:read("*l") or ""):gsub("%s", "") or "apex_v1"
  if cf then cf:close() end
  local r = begin("schatten", { free = true, model = cur })
  local rv = M.vision("zuschauen")
  showBrain = true
  return r .. " | " .. rv .. " | du faehrst"
end
function M.stop()
  if mode == "fahrt" and veh then send(0, 0, 1) end
  be:setSimulationTimeScale(1)
  O.testMode = false
  if not M._keepAutopilot then setAutopilot(false) end
  mode = "aus"
  return "APEX gestoppt"
end
-- Auto-Reset: Versuch beenden und an neuen Startpunkt setzen (Waechter / von Hand)
function M.reset(why)
  if mode ~= "fahrt" or not veh then return "APEX laeuft nicht" end
  newAttempt(why or "Reset")
  return "Reset -> Versuch #" .. A.n
end
-- neue Startpunkte erzwingen (z. B. wenn ein Spawn schlecht ist)
function M.newStarts()
  if not O.free then return "nur in freier Fahrt" end
  O.startSeed = (O.startSeed or 0) + 1
  O.starts = pickGoodStarts((O.startGen or 0) * 100 + O.startSeed, 6)
  if mode == "fahrt" then newAttempt("Startwechsel") end
  return "neue Startpunkte: " .. #O.starts
end
-- APEX Vision: apex.vision("zuschauen") = APEX faehrt mit Sensoren, Kamera-Netz lernt mit (Daten ueber UDP);
--              apex.vision(true) = Kamera-Netz faehrt selbst; apex.vision(false) = aus
function M.vision(on)
  if on == "zuschauen" then
    if not visOpen() then return "Vision: Socket-Fehler" end
    if VIS.on and VIS.oldAssist then P.assist = VIS.oldAssist end
    VIS.on, VIS.watch = false, true
    return "Vision schaut zu (UDP " .. VIS.port .. " -> " .. VIS.peer .. ")"
  end
  VIS.watch = false
  if on == false then
    VIS.on = false
    visClose()
    camDestroy()
    if VIS.oldAssist then P.assist = VIS.oldAssist end
    return "Vision aus"
  end
  if not visOpen() then return "Vision: Socket-Fehler" end
  VIS.on, VIS.act, VIS.lab, VIS.resetWhy = true, nil, nil, nil
  VIS.oldAssist = VIS.oldAssist or P.assist
  P.assist, P.maxKmh, P.timeScale, P.night = 0, VIS.cap or 30, 1, false
  be:setSimulationTimeScale(1)
  return "Vision an (UDP " .. VIS.port .. " <-> " .. VIS.peer .. ")"
end
function M.visionInfo()
  return jsonEncode({ on = VIS.on, watch = VIS.watch, stale = VIS.stale, teacher = VIS.byTeacher, cap = P.maxKmh, eval = VIS.eval,
                      lab = VIS.lab, act = VIS.act, junc = VIS.junc and #VIS.junc or 0 })
end
function M.overlay(on) showOverlay = on ~= false return "Overlay " .. tostring(showOverlay) end
function M.set(opts) for k, v in pairs(opts or {}) do P[k] = v end return jsonEncode(P) end
function M.stats()
  local o = { mode = mode, model = modelName }
  for k, v in pairs(S) do if type(v) == "number" then o[k] = math.floor(v * 100) / 100 elseif k == "agree" then o.agree = v end end
  -- nur die letzten 20 Versuche mitschicken (die ganze Liste wurde riesig und bei jeder Abfrage neu kodiert)
  local hist = {}
  for i = math.max(1, #A.list - 19), #A.list do hist[#hist + 1] = A.list[i] end
  o.attempt, o.best, o.history, o.bestLap, o.laps = A.n, A.best, hist, A.bestLap, A.laps
  o.gearWear, o.gearWearGear = E.wear, E.wearGear
  o.lapRunning = clock - lapStart; o.route = ROUTE and math.floor(ROUTE.length) or nil
  o.avgKmh = (S.t or 0) > 0 and math.floor((S.dist or 0) / S.t * 3.6) or 0
  o.v, o.gear, o.lat, o.st, o.th, o.br, o.cl, o.rpm, o.launch = O.v, E.gear, O.lat, O.st, O.th, O.br, O.cl, E.rpm, O.launch
  return jsonEncode(o)
end
-- schlanke Abfrage fuer Overlay/Stream (alle 2 s)
function M.lite()
  return jsonEncode({ mode = mode, model = modelName, attempt = A.n, level = getCurrentLevelIdentifier and getCurrentLevelIdentifier() or "", v = O.v, gear = E.gear, rpm = E.rpm,
    dist = S.dist, prog = S.prog, t = S.t, best = A.best and A.best.strecke or 0, night = P.night and true or false,
    vis = VIS.on and { teacher = VIS.byTeacher and true or false, stale = VIS.stale and true or false, cap = P.maxKmh, eval = VIS.eval } or nil })
end
-- Nachtmodus: Kamera schaut 400 m ueber dem Auto in den Himmel -> GPU fast frei, mehr FPS, mehr Zeitraffer
local function skyCam()
  if not veh then return end
  local p = veh:getPosition()
  if not commands.isFreeCamera() then commands.setFreeCamera() end
  core_camera.setPosRot(0, p.x, p.y, p.z + 400, 0.7071068, 0, 0, 0.7071068)
end
function M.nacht(on)
  if on and VIS.on then return "Vision: kein Nachtmodus (die Kamera braucht die Strasse)" end
  local fn = io.open("apex/nacht.txt", "w")
  if fn then fn:write(on and "an\n" or "aus\n"); fn:close() end
  P.night = on and true or false
  if on and mode == "fahrt" and not O.testMode then
    skyCam(); be:setSimulationTimeScale(P.nightScale or 3)
  else
    if commands.isFreeCamera() then commands.setGameCamera() end
    if mode == "fahrt" and not O.testMode and P.learn then be:setSimulationTimeScale(P.timeScale or 1) end
  end
  return "Nachtmodus " .. (on and "AN (Himmelskamera, Zeitraffer x" .. (P.nightScale or 3) .. ")" or "AUS")
end
M._skyCam = skyCam
function M.rate() return string.format("%.3f %.3f", M.simTotal or 0, M.realTotal or 0) end
function M._test(name, x) loadNet(name or "apex_v1") return jsonEncode(forward(x)) end

M.onUpdate = onUpdate
-- beim Entladen (Neuladen von apex.lua) den UDP-Port freigeben, sonst ist 47801 fuer die neue Instanz belegt
M.onExtensionUnloaded = function() visClose(); camDestroy() end
return M
