-- hermesDriver: eigener Fahrer (keine BeamNG-KI). Laeuft im GE-Lua jeden Frame.
-- API: hermesDriver.start(opts) / stop() / getStats() / set(opts)
-- opts: grip (Reibwert), brake (m/s^2), vmax (km/h), look (Vorausschau-Faktor), lock (rad), minDist (Zielentfernung m)
local M = {}

local P = { grip = 0.95, brake = 8.0, vmax = 200, look = 0.35, lookMin = 6, lock = 0.55,
            wheelbase = 2.7, minDist = 1500, steerGain = 1.0, followGap = 1.6 }
local active, veh = false, nil
local path, vprof, cum = {}, {}, {}
local idx = 1
local S = {}
local stuckT, offT = 0, 0
local lastSteer = 0
local dbg = false

local function clamp(x, a, b) return math.max(a, math.min(b, x)) end
local function V(x) return vec3(x.x, x.y, x.z) end

local function catmull(p0, p1, p2, p3, t)
  local t2, t3 = t * t, t * t * t
  return (p1 * 2 + (p2 - p0) * t + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * t2 + (p1 * 3 - p0 - p2 * 3 + p3) * t3) * 0.5
end

local function buildProfile()
  local n = #path
  vprof, cum = {}, {0}
  for i = 2, n do cum[i] = cum[i - 1] + (path[i] - path[i - 1]):length() end
  local vmax = P.vmax / 3.6
  for i = 1, n do
    local a, b, c = path[math.max(i - 3, 1)], path[i], path[math.min(i + 3, n)]
    local ab, bc, ac = (b - a):length(), (c - b):length(), (c - a):length()
    local k = 0
    if ab > 0.1 and bc > 0.1 and ac > 0.1 then
      local cr = (b - a):cross(c - b):length()
      k = 2 * cr / (ab * bc * ac) -- Kruemmung 1/R
    end
    vprof[i] = (k > 1e-4) and math.min(vmax, math.sqrt(P.grip * 9.81 / k)) or vmax
  end
  vprof[n] = math.min(vprof[n], 15)
  for i = n - 1, 1, -1 do
    local ds = cum[i + 1] - cum[i]
    vprof[i] = math.min(vprof[i], math.sqrt(vprof[i + 1] ^ 2 + 2 * P.brake * ds))
  end
end

local function planRoute()
  local m = map.getMap()
  local pos, dir = V(veh:getPosition()), V(veh:getDirectionVector())
  local n1, n2 = map.findBestRoad(pos, dir)
  if not n1 then n1, n2 = map.findClosestRoad(pos) end
  if not n1 then return false, "keine Strasse gefunden" end
  -- Startknoten = der in Fahrtrichtung
  local start = n1
  if n2 and m.nodes[n2] and (m.nodes[n2].pos - pos):dot(dir) > (m.nodes[n1].pos - pos):dot(dir) then start = n2 end
  -- zufaelliges, weit entferntes Ziel
  local keys = {}
  for k, nd in pairs(m.nodes) do
    if (nd.pos - pos):length() > P.minDist and (nd.radius or 0) > 2.5 then keys[#keys + 1] = k end
  end
  if #keys == 0 then for k in pairs(m.nodes) do keys[#keys + 1] = k end end
  local best
  for _ = 1, 8 do
    local target = keys[math.random(#keys)]
    local p = map.getPath(start, target, 0.7)
    if p and #p > 10 then best = p break end
  end
  if not best then return false, "keine Route" end
  -- Knotenpositionen + Glaettung
  local raw, rad = { pos }, { 3 }
  for _, k in ipairs(best) do
    local np = V(m.nodes[k].pos)
    -- Knoten hinter dem Auto (Routenanfang) ueberspringen
    if #raw > 1 or (np - pos):dot(dir) > 3 then
      raw[#raw + 1] = np
      rad[#rad + 1] = m.nodes[k].radius or 3
    end
  end
  local cpath, crad = {}, {}
  for i = 1, #raw - 1 do
    local p0, p1, p2, p3 = raw[math.max(i - 1, 1)], raw[i], raw[i + 1], raw[math.min(i + 2, #raw)]
    local seg = (p2 - p1):length()
    local steps = math.max(1, math.floor(seg / 2))
    for s = 0, steps - 1 do
      cpath[#cpath + 1] = catmull(p0, p1, p2, p3, s / steps)
      crad[#crad + 1] = rad[i] + (rad[i + 1] - rad[i]) * (s / steps)
    end
  end
  cpath[#cpath + 1] = raw[#raw]; crad[#crad + 1] = rad[#rad]
  -- rechte Spur: Versatz nach rechts (halbe Fahrbahnhaelfte)
  path = {}
  for i = 1, #cpath do
    local a, b = cpath[math.max(i - 2, 1)], cpath[math.min(i + 2, #cpath)]
    local d = (b - a); d.z = 0
    if d:length() < 0.01 then d = vec3(dir.x, dir.y, 0) end
    d = d:normalized()
    local right = d:cross(vec3(0, 0, 1)):normalized()
    local off = (P.lane ~= false) and clamp(crad[i] * 0.5, 0, 2.2) or 0
    if i < 8 then off = off * (i / 8) end
    path[i] = cpath[i] + right * off
  end
  idx = 1
  buildProfile()
  S.routes = (S.routes or 0) + 1
  S.routeLen = math.floor(cum[#cum])
  return true
end

local function closestIdx(pos)
  local best, bi = 1e9, idx
  for i = math.max(1, idx - 5), math.min(#path, idx + 60) do
    local d = (path[i] - pos):squaredLength()
    if d < best then best, bi = d, i end
  end
  return bi, math.sqrt(best)
end

local function pointAtDist(i0, d)
  local target = cum[i0] + d
  for i = i0, #path do if cum[i] >= target then return path[i], i end end
  return path[#path], #path
end

local function trafficLimit(pos, fwd, v)
  local lim = 1e9
  local jEnd = math.min(#path, idx + 45) -- ca. 90 m voraus
  for i = 0, be:getObjectCount() - 1 do
    local o = be:getObject(i)
    if o:getID() ~= veh:getID() then
      local op = V(o:getPosition())
      if (op - pos):length() < 100 then
        local ov3 = V(o:getVelocity())
        local moving = ov3:length() > 1.5
        local bestD, bestJ = 1e9, nil
        for j = idx + 1, jEnd do
          local d = (path[j] - op):length()
          if d < bestD then bestD, bestJ = d, j end
        end
        local laneW = moving and 2.2 or 1.6
        if bestJ and bestD < laneW then
          local ahead = cum[bestJ] - cum[idx]
          local ov = ov3:dot(fwd)
          local gap = ahead - 6
          lim = math.min(lim, math.max(0, ov + (gap - v * P.followGap) * 0.6))
          S.blockedBy = o.jbeam
        end
      end
    end
  end
  return lim
end

local function teleportToPath(i)
  i = clamp(i, 1, #path - 2)
  local dir = (path[i + 2] - path[i]):normalized()
  local q = quatFromDir(dir, vec3(0, 0, 1))
  spawn.safeTeleport(veh, path[i] + vec3(0, 0, 0.3), q)
  S.recoveries = (S.recoveries or 0) + 1
  stuckT, offT = 0, 0
end

local function send(steer, thr, brk)
  veh:queueLuaCommand(string.format(
    "input.event('steering',%.4f,2) input.event('throttle',%.4f,2) input.event('brake',%.4f,2) input.event('parkingbrake',0,2)",
    steer, thr, brk))
end

local function onUpdate(dtReal, dtSim)
  if not active then return end
  veh = be:getPlayerVehicle(0)
  if not veh or #path < 5 then return end
  local dt = dtSim or 0.016
  if dt <= 0 then return end

  local pos, fwd = V(veh:getPosition()), V(veh:getDirectionVector()):normalized()
  local vel = V(veh:getVelocity())
  local v = vel:length()
  local lateral
  idx, lateral = closestIdx(pos)

  if idx >= #path - 15 then
    local ok = planRoute()
    if not ok then active = false return end
    idx, lateral = closestIdx(pos)
  end

  -- Lenkung: Pure Pursuit
  local Ld = P.lookMin + P.look * v
  local tp = pointAtDist(idx, Ld)
  local to = tp - pos
  to.z = 0
  local f2 = vec3(fwd.x, fwd.y, 0):normalized()
  local alpha = math.atan2(f2.x * to.y - f2.y * to.x, f2:dot(to)) -- >0 = Ziel links
  local kappa = 2 * math.sin(alpha) / math.max(Ld, 1)
  local wheelAngle = math.atan(kappa * P.wheelbase)
  local steer = clamp(-wheelAngle / P.lock * P.steerGain, -1, 1)
  steer = lastSteer + clamp(steer - lastSteer, -6 * dt, 6 * dt) -- Lenkrate begrenzen
  lastSteer = steer

  -- Tempo
  local _, iAhead = pointAtDist(idx, math.max(2, v * 0.25))
  local vt = vprof[iAhead] or 10
  vt = math.min(vt, trafficLimit(pos, fwd, v))
  local err = vt - v
  local thr, brk = 0, 0
  if err > 0 then thr = clamp(0.25 + err * 0.25, 0, 1) else brk = clamp(-err * 0.18, 0, 1) end
  if math.abs(steer) > 0.7 and v > 15 then thr = thr * 0.6 end
  send(steer, thr, brk)

  -- Statistik
  S.t = (S.t or 0) + dt
  S.dist = (S.dist or 0) + v * dt
  if v < 120 then S.vmax = math.max(S.vmax or 0, v * 3.6) end
  S.vNow = v * 3.6
  S.vTarget = vt * 3.6
  S.lateral = lateral
  S.steer = steer

  -- Abflug / Steckenbleiben
  local mo = map.objects[veh:getID()]
  local dmg = mo and mo.damage or 0
  if S.lastDmg and dmg - S.lastDmg > 1500 then S.crashes = (S.crashes or 0) + 1 end
  S.lastDmg = dmg
  if lateral > 9 then offT = offT + dt else offT = 0 end
  if v < 1.0 and thr > 0.3 then stuckT = stuckT + dt else stuckT = 0 end
  if offT > 1.5 or stuckT > 4 then
    S.offs = (S.offs or 0) + 1
    teleportToPath(idx + 5)
  end
end

function M.start(opts)
  for k, val in pairs(opts or {}) do P[k] = val end
  veh = be:getPlayerVehicle(0)
  if not veh then return "kein Fahrzeug" end
  S = { t = 0, dist = 0, vmax = 0, offs = 0, recoveries = 0, routes = 0 }
  local okAi = pcall(function() veh:queueLuaCommand("ai.setMode('disabled')") end)
  veh:queueLuaCommand("if controller.mainController.setGearboxMode then controller.mainController.setGearboxMode('arcade') end")
  local ok, msg = planRoute()
  if not ok then return "Fehler: " .. tostring(msg) end
  active = true
  return "hermesDriver faehrt, Route " .. S.routeLen .. " m"
end

function M.stop()
  active = false
  if veh then send(0, 0, 1) end
  return "hermesDriver gestoppt"
end

function M.set(opts)
  for k, val in pairs(opts or {}) do P[k] = val end
  if #path > 0 then buildProfile() end
  return jsonEncode(P)
end

function M.getStats()
  local o = {}
  for k, val in pairs(S) do o[k] = type(val) == "number" and math.floor(val * 10) / 10 or val end
  o.avgKmh = (S.t or 0) > 0 and math.floor(S.dist / S.t * 3.6) or 0
  o.active = active
  o.damage = veh and map.objects[veh:getID()] and math.floor(map.objects[veh:getID()].damage or 0) or nil
  return jsonEncode(o)
end

M.onUpdate = onUpdate
return M
