-- macOS 27 Phone.app: press the end-call button while a call is up.
-- Returns "pressed:<label>", "no-phone-app" or "no-end-button".
local apps = hs.application.applicationsForBundleID("com.apple.mobilephone")
if not apps or #apps == 0 then return "no-phone-app" end
local root = hs.axuielement.applicationElement(apps[1])

local function kids(e)
  local ok, k = pcall(function() return e:attributeValue("AXChildren") end)
  if ok and type(k) == "table" then return k end
  return {}
end

local queue, head, seen = { root }, 1, 0
while head <= #queue and seen < 500 do
  local e = queue[head]; head = head + 1; seen = seen + 1
  local okr, r = pcall(function() return e:attributeValue("AXRole") end)
  if okr and r == "AXButton" then
    local t = tostring(e:attributeValue("AXTitle") or "")
    local d = tostring(e:attributeValue("AXDescription") or "")
    local s = (t .. " " .. d):lower()
    if s:find("end call") or s:find("hang up") or s:find("hangup") or t == "End" or t == "Leave"
       or s:find("^end") then
      local okp, err = pcall(function() e:performAction("AXPress") end)
      if okp then return "pressed:" .. (t ~= "" and t or d) end
      return "press-failed:" .. tostring(err)
    end
  end
  for _, c in ipairs(kids(e)) do
    if #queue < 700 then queue[#queue + 1] = c end
  end
end
return "no-end-button (" .. seen .. " elements)"
