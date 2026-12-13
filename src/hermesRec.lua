-- hermesRec: Fahrtenschreiber fuer Trainingsdaten (50 Hz)
-- hermesRec.start("name") / hermesRec.stop() / hermesRec.status()
local M = {}

local HZ = 50
local active, f, fname = false, nil, nil
local acc, t, rows = 0, 0, 0
local buf = {}
local E = {}          -- letzte Werte aus dem Fahrzeug-Lua
local lastGear, shifts = nil, 0
local lastDir = nil

local VEH_QUERY = [[
local e = electrics.values
obj:queueGameEngineLua(string.format("hermesRec.e(%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.1f,%.3f,%q,%.3f,%.3f)",
  e.steering_input or 0, e.throttle_input or 0, e.brake_input or 0, e.clutch_input or 0,
  e.parkingbrake_input or 0, e.gearIndex or 0, e.rpm or 0, e.wheelspeed or 0,
  tostring(e.gearboxMode or ''), e.engineLoad or 0, e.steering or 0))
]]

function M.e(st, th, br, cl, pb, gear, rpm, ws, gbm, load, steerAngle)
  E.st, E.th, E.br, E.cl, E.pb, E.gear, E.rpm, E.ws, E.gbm, E.load, E.sa = st, th, br, cl, pb, gear, rpm, ws, gbm, load, steerAngle
end

local HEADER = "t,x,y,z,vx,vy,vz,dx,dy,dz,ux,uy,uz,yawrate,speed,steer_in,throttle_in,brake_in,clutch_in,pbrake_in,gear,rpm,wheelspeed,gearbox,engine_load,steer_angle,damage,level,vehicle"

local function flush()
  if f and #buf > 0 then f:write(table.concat(buf, "\n"), "\n") f:flush() buf = {} end
end

local function onUpdate(dtReal, dtSim)
  if not active then return end
  local veh = be:getPlayerVehicle(0)
  if not veh then return end
  veh:queueLuaCommand(VEH_QUERY)
  if not dtSim or dtSim <= 0 then return end -- Pause nicht aufzeichnen
  acc = acc + dtSim
  t = t + dtSim
  if acc < 1 / HZ then return end
  local dt = acc
  acc = 0
  local p, v = veh:getPosition(), veh:getVelocity()
  local d, u = veh:getDirectionVector(), veh:getDirectionVectorUp()
  local yaw = 0
  if lastDir then
    local a1, a2 = math.atan2(lastDir.y, lastDir.x), math.atan2(d.y, d.x)
    local da = a2 - a1
    if da > math.pi then da = da - 2 * math.pi elseif da < -math.pi then da = da + 2 * math.pi end
    yaw = da / dt
  end
  lastDir = vec3(d.x, d.y, d.z)
  if E.gear and lastGear and E.gear ~= lastGear then shifts = shifts + 1 end
  lastGear = E.gear
  local mo = map.objects[veh:getID()]
  buf[#buf + 1] = string.format(
    "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.1f,%.3f,%s,%.3f,%.4f,%.0f,%s,%s",
    t, p.x, p.y, p.z, v.x, v.y, v.z, d.x, d.y, d.z, u.x, u.y, u.z, yaw, v:length(),
    E.st or 0, E.th or 0, E.br or 0, E.cl or 0, E.pb or 0, E.gear or 0, E.rpm or 0, E.ws or 0,
    E.gbm or "", E.load or 0, E.sa or 0, mo and mo.damage or 0,
    getCurrentLevelIdentifier and getCurrentLevelIdentifier() or "", veh.jbeam or "")
  rows = rows + 1
  if #buf >= HZ then flush() end
end

function M.start(name)
  if active then return "laeuft schon: " .. fname end
  name = name or os.date("%Y%m%d_%H%M%S")
  fname = "hermes_rec/" .. name .. ".csv"
  f = io.open(fname, "w")
  if not f then return "Fehler: kann " .. fname .. " nicht schreiben" end
  f:write(HEADER, "\n")
  active, acc, t, rows, shifts, lastGear, lastDir, buf = true, 0, 0, 0, 0, nil, nil, {}
  return "Aufnahme laeuft: " .. fname
end

function M.stop()
  if not active then return "keine Aufnahme" end
  active = false
  flush()
  if f then f:close() f = nil end
  return jsonEncode({ file = fname, rows = rows, seconds = math.floor(t), shifts = shifts })
end

function M.status()
  return jsonEncode({ active = active, file = fname, rows = rows, seconds = math.floor(t), shifts = shifts,
    gear = E.gear, gearbox = E.gbm, speedKmh = E.ws and math.floor(E.ws * 3.6) or nil })
end

M.onUpdate = onUpdate
return M
