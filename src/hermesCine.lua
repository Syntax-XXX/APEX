-- hermesCine: FPV-artige Kamerafahrten um das Spielerfahrzeug (fuer Replays)
-- Steuerung: hermesCine.start({shots=...}) / hermesCine.stop()
local M = {}

local active = false
local shotList = {
  {kind = "chase",  dur = 9},
  {kind = "flyby",  dur = 6},
  {kind = "orbit",  dur = 9},
  {kind = "chase",  dur = 8, low = true},
  {kind = "dive",   dur = 6},
  {kind = "flyby",  dur = 6},
  {kind = "orbit",  dur = 8},
}
local shotIdx, shotT = 1, 0
local camPos, camFwd, camRoll = nil, nil, 0
local anchor = nil
local orbitAng = 0
local lastVel = nil
local latAccS = 0

local function V(x) return vec3(x.x, x.y, x.z) end

local function getVeh()
  return be:getPlayerVehicle(0)
end

local function smooth(cur, target, k, dt)
  local a = 1 - math.exp(-k * dt)
  return cur + (target - cur) * a
end

local function newShot(veh)
  local s = shotList[shotIdx]
  local pos, fwd = V(veh:getPosition()), V(veh:getDirectionVector()):normalized()
  local side = fwd:cross(vec3(0, 0, 1)):normalized()
  local vel = V(veh:getVelocity())
  local spd = math.max(vel:length(), 8)
  if s.kind == "flyby" then
    local ahead = math.min(spd * 2.2, 80)
    local sgn = (math.random() > 0.5) and 1 or -1
    anchor = pos + fwd * ahead + side * (5 * sgn) + vec3(0, 0, 1.2)
    camPos = anchor
  elseif s.kind == "orbit" then
    orbitAng = math.atan2(-fwd.y, -fwd.x)
  elseif s.kind == "dive" then
    camPos = pos + vec3(0, 0, 45) - fwd * 10
  end
end

local function lookQuat(fwd, roll)
  fwd = fwd:normalized()
  local up = vec3(0, 0, 1)
  local right = fwd:cross(up):normalized()
  local trueUp = right:cross(fwd):normalized()
  local rolledUp = trueUp * math.cos(roll) + right * math.sin(roll)
  return quatFromDir(fwd, rolledUp)
end

local function onPreRender(dt)
  if not active then return end
  local veh = getVeh()
  if not veh then return end
  dt = math.max(math.min(dt or 0.016, 0.1), 0.001)
  if not commands.isFreeCamera(0) then commands.setFreeCamera() end

  local s = shotList[shotIdx]
  shotT = shotT + dt
  if shotT > s.dur then
    shotIdx = shotIdx % #shotList + 1
    shotT = 0
    newShot(veh)
    s = shotList[shotIdx]
  end

  local pos = V(veh:getPosition())
  local fwd = V(veh:getDirectionVector()):normalized()
  local vel = V(veh:getVelocity())
  if vel:length() > 150 then vel = fwd * 30 end -- Replay-Spruenge abfangen
  local side = fwd:cross(vec3(0, 0, 1)):normalized()
  local moveDir = (vel:length() > 3) and vel:normalized() or fwd

  -- Querbeschleunigung -> Schraeglage (FPV-Banking)
  if lastVel then
    local acc = (vel - lastVel) / dt
    local lat = acc:dot(side)
    if math.abs(lat) > 60 then lat = 0 end
    latAccS = smooth(latAccS, lat, 3, dt)
  end
  lastVel = vel

  local targetPos, lookAt, targetRoll, fov, k = nil, pos, 0, 90, 4
  if s.kind == "chase" then
    local back = s.low and 5.5 or 8
    local h = s.low and 0.9 or 2.2
    targetPos = pos - moveDir * back + vec3(0, 0, h)
    lookAt = pos + moveDir * 8 + vec3(0, 0, 0.5)
    targetRoll = math.max(math.min(-latAccS * 0.035, 0.45), -0.45)
    fov = s.low and 105 or 95
    k = s.low and 6 or 4
  elseif s.kind == "orbit" then
    orbitAng = orbitAng + dt * 0.55
    local r = 9
    targetPos = pos + vec3(math.cos(orbitAng) * r, math.sin(orbitAng) * r, 2.5 + math.sin(orbitAng * 0.7))
    lookAt = pos + vec3(0, 0, 0.6)
    fov = 80
    k = 8
  elseif s.kind == "flyby" then
    targetPos = anchor or pos
    lookAt = pos + vec3(0, 0, 0.6)
    fov = 70
    k = 20
  elseif s.kind == "dive" then
    local f = math.min(shotT / s.dur, 1)
    local h = 45 * (1 - f) ^ 2 + 3
    targetPos = pos - moveDir * (10 + 8 * f) + vec3(0, 0, h)
    lookAt = pos + moveDir * 4
    targetRoll = 0.25 * math.sin(shotT * 1.3)
    fov = 100
    k = 5
  end

  if not camPos then camPos = targetPos end
  camPos = smooth(camPos, targetPos, k, dt)
  local wantFwd = (lookAt - camPos)
  if wantFwd:length() < 0.01 then wantFwd = fwd end
  wantFwd = wantFwd:normalized()
  camFwd = camFwd and smooth(camFwd, wantFwd, 10, dt):normalized() or wantFwd
  camRoll = smooth(camRoll, targetRoll, 4, dt)

  local q = lookQuat(camFwd, camRoll)
  core_camera.setPosRot(0, camPos.x, camPos.y, camPos.z, q.x, q.y, q.z, q.w)
  core_camera.setFOV(0, fov)
end

function M.start(opts)
  opts = opts or {}
  if opts.shots then shotList = opts.shots end
  shotIdx, shotT = 1, 0
  camPos, camFwd, camRoll, lastVel, latAccS = nil, nil, 0, nil, 0
  local veh = getVeh()
  if veh then newShot(veh) end
  commands.setFreeCamera()
  active = true
  return "hermesCine gestartet"
end

function M.stop()
  active = false
  commands.setGameCamera()
  return "hermesCine gestoppt"
end

function M.isActive() return active end

M.onPreRender = onPreRender
return M
