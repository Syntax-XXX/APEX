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

local function drawOverlay()
  if not showOverlay or mode == "aus" or not im then return end
  GREEN = GREEN or im.ImVec4(0.3, 1, 0.4, 1); YELLOW = YELLOW or im.ImVec4(1, 0.85, 0.2, 1)
  RED = RED or im.ImVec4(1, 0.3, 0.3, 1); GREY = GREY or im.ImVec4(0.7, 0.7, 0.7, 1); WHITE = WHITE or im.ImVec4(1, 1, 1, 1)
  CYAN = CYAN or im.ImVec4(0.45, 0.85, 1, 1)
  im.SetNextWindowBgAlpha(0.75)
  im.SetNextWindowPos(im.ImVec2(20, 120), im.Cond_FirstUseEver)
  if im.Begin("APEX", nil, im.WindowFlags_AlwaysAutoResize + im.WindowFlags_NoFocusOnAppearing) then
    local training = mode == "fahrt" and not O.testMode
    local ts = training and readTrainStatus() or nil
    -- ===== Kopf =====
    if mode == "schatten" then im.TextColored(YELLOW, "SCHATTEN  |  du faehrst, APEX rechnet mit")
    elseif O.testMode then im.TextColored(GREEN, "APEX TEST  |  Echtzeit, ohne Zufall")
    else im.TextColored(GREEN, string.format("APEX TRAINING  |  Zeitraffer x%.1f  |  %s Uhr", be:getSimulationTimeScale(), os.date("%H:%M"))) end
    local role = ""
    if ts then role = (modelName == ts.champion) and "   [CHAMPION]" or ((modelName == ts.candidate) and "   [HERAUSFORDERER]" or "") end
    im.TextColored(GREY, "Modell " .. modelName .. role)
    if O.newModel then im.TextColored(GREEN, "Neu geladen: " .. O.newModel) end

    -- ===== Fahrzeug =====
    head("FAHRZEUG")
    im.Text(string.format("%3.0f km/h", O.v or 0)); im.SameLine()
    im.TextColored(GREY, string.format("(Limit %d)", math.floor(P.maxKmh or 0))); im.SameLine()
    im.Text(string.format("  Gang %s   %4.0f U/min", tostring(E.gear or "-"), E.rpm or 0))
    if mode == "schatten" then
      local dSt, dTh, dBr = math.abs(O.st - (E.st or 0)), math.abs(O.th - (E.th or 0)), math.abs(O.br - (E.br or 0))
      im.TextColored(GREY, "             APEX            Du")
      bar("Lenkung", O.st, -1, 1, col(dSt, 0.1, 0.25)); im.SameLine(); im.Text(string.format("%+.2f", E.st or 0))
      bar("Gas", O.th, 0, 1, col(dTh, 0.15, 0.35)); im.SameLine(); im.Text(string.format("%.2f", E.th or 0))
      bar("Bremse", O.br, 0, 1, col(dBr, 0.15, 0.35)); im.SameLine(); im.Text(string.format("%.2f", E.br or 0))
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
    local r = O.rays
    if r and #r >= 16 then
      local function mn(a, b, c) return math.min(r[a], r[b], r[c]) end
      local fv, lv, rv, hv = mn(16, 1, 2), mn(4, 5, 6), mn(12, 13, 14), mn(8, 9, 10)
      im.Text("Fuehler:"); im.SameLine()
      im.TextColored(rayCol(fv), string.format("vorne %2.0f m", fv)); im.SameLine()
      im.TextColored(rayCol(lv), string.format("  links %2.0f m", lv)); im.SameLine()
      im.TextColored(rayCol(rv), string.format("  rechts %2.0f m", rv)); im.SameLine()
      im.TextColored(rayCol(hv), string.format("  hinten %2.0f m", hv))
    end
    local c = O.nearCar
    if c then
      local wo = c.ey > 2 and "links" or (c.ey < -2 and "rechts" or (c.ex > 0 and "vorne" or "hinten"))
      im.TextColored(c.d < 10 and RED or (c.d < 25 and YELLOW or GREY), string.format("Autos in 60 m: %d   |   naechstes %.0f m %s", O.nCars or 0, c.d, wo))
    else im.TextColored(GREY, "Keine Autos in der Naehe") end
    if O.lead then im.TextColored(YELLOW, string.format("Auto vor mir: %.0f m (naehert sich %.0f km/h)", O.lead.d, O.lead.c * 3.6)) end
    if O.wrongLane then im.TextColored(RED, string.format("FALSCHE SPUR! (%.1f s)", O.wrongLaneT or 0)) end
    if O.rev then im.TextColored(YELLOW, string.format("Blockiert -> setze zurueck (%d/2)", O.revN or 0)) end

    -- ===== Versuch =====
    if mode == "fahrt" then
      head(string.format("VERSUCH #%d   %s", A.n, isEval and "[Bewertung, ohne Zufall]" or (P.learn and "[Lernen + Erkunden]" or "")), YELLOW)
      if O.free then im.Text(string.format("Startpunkt %d/6 (Gen %d)   |   Ziele erreicht %d", O.startSlot or 0, O.startGen or 0, math.max(0, (S.routes or 1) - 1)))
      else im.Text(string.format("Start bei %d %% der Runde", math.floor((O.startFrac or 0) * 100))) end
      im.Text(string.format("Zeit %3.0f s   Strecke %.2f km   Schnitt %d   Max %d km/h", S.t or 0, (S.dist or 0) / 1000,
        (S.t or 0) > 0 and math.floor((S.dist or 0) / S.t * 3.6) or 0, math.floor(S.vmax or 0)))
      im.TextColored((S.crashes or 0) > 0 and RED or GREEN, string.format("Unfaelle %d   Abfluege %d   Schaltungen %d", S.crashes or 0, S.offs or 0, S.shifts or 0))
      if (O.slowT or 0) > 2 then im.TextColored(RED, string.format("unter %d km/h seit %.0f s (Neustart bei %d s)", P.slowKmh, O.slowT, P.slowTime)) end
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
