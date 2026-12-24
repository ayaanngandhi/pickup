-- Read the Phone.app Accessibility tree and return "state|caller text".
-- States: idle | confirm (outgoing call popover) | active | incoming
-- Run via Hammerspoon:  hs -c 'return dofile("/path/to/phone_state.lua")'
local apps = hs.application.applicationsForBundleID("com.apple.mobilephone")
if not apps or #apps == 0 then return "idle|" end
local root = hs.axuielement.applicationElement(apps[1])

local function kids(e)
  local ok, k = pcall(function() return e:attributeValue("AXChildren") end)
  if ok and type(k) == "table" then return k end
  return {}
end

local incoming, active, confirm = false, false, false
local texts = {}
local queue, head, seen = { root }, 1, 0
while head <= #queue and seen < 600 do
  local e = queue[head]; head = head + 1; seen = seen + 1
  local okt, t = pcall(function() return e:attributeValue("AXRole") end)
  if okt then
    if t == "AXButton" then
      local title = tostring(e:attributeValue("AXTitle") or "")
      local desc = tostring(e:attributeValue("AXDescription") or "")
      local s = (title .. " " .. desc):lower()
      if s:find("accept") or s:find("answer") or s:find("decline") then incoming = true end
      if s:find("end call") or s:find("hang up") or s:find("hangup") or s:find("end") then active = true end
      if title == "Call" or desc == "Call" then confirm = true end
    elseif t == "AXStaticText" then
      local v = tostring(e:attributeValue("AXValue") or e:attributeValue("AXTitle") or "")
      if #v > 0 and #v < 60 then texts[#texts + 1] = v end
    end
  end
  for _, c in ipairs(kids(e)) do
    if #queue < 800 then queue[#queue + 1] = c end
  end
end

local state = "idle"
if incoming then state = "incoming"
elseif active then state = "active"
elseif confirm then state = "confirm" end
return state .. "|" .. table.concat(texts, ";"):sub(1, 200)
