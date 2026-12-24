-- Read the Phone.app Accessibility tree and return "state|detail".
-- States: idle | confirm (outgoing call popover) | active (in a call) | incoming (ringing)
-- Run via Hammerspoon:  hs -c 'return dofile("/path/to/phone_state.lua")'
local apps = hs.application.applicationsForBundleID("com.apple.mobilephone")
if not apps or #apps == 0 then return "idle|" end
local root = hs.axuielement.applicationElement(apps[1])

local function kids(e)
  local ok, k = pcall(function() return e:attributeValue("AXChildren") end)
  if ok and type(k) == "table" then return k end
  return {}
end

local incoming, active, confirm, cancel = false, false, false, false
local texts = {}
local queue, head, seen = { root }, 1, 0
while head <= #queue and seen < 700 do
  local e = queue[head]; head = head + 1; seen = seen + 1
  local okr, role = pcall(function() return e:attributeValue("AXRole") end)
  if okr then
    local title = tostring(e:attributeValue("AXTitle") or "")
    local desc = tostring(e:attributeValue("AXDescription") or "")
    local val = tostring(e:attributeValue("AXValue") or "")
    local ident = tostring(e:attributeValue("AXIdentifier") or "")
    local s = (title .. " " .. desc):lower()
    if role == "AXButton" then
      if s ~= "" and not s:find("recentcall") then
        if s == "accept" or s == "answer" or s == "decline"
           or (s:find("accept") and s:find("call")) or (s:find("decline") and s:find("call")) then
          incoming = true
        end
        if s == "end" or s == "end call" or s == "hang up" or s == "hangup" or s == "hangup call" or s == "leave" then
          active = true
        end
        if title == "Call" or desc == "call" then confirm = true end
        if title == "Cancel" or desc == "cancel" then cancel = true end
      end
    elseif role == "AXStaticText" then
      local v = (val ~= "" and val) or title
      if #v > 0 and #v < 60 then
        texts[#texts + 1] = v
        local lv = v:lower()
        if lv:find("incoming call") or lv:find("is calling") then incoming = true end
        if lv:find("using your iphone") or lv == "calling" or lv:find("calling…") or lv:find("calling...") or lv:find("ongoing") then active = true end
      end
    end
  end
  for _, c in ipairs(kids(e)) do
    if #queue < 900 then queue[#queue + 1] = c end
  end
end

if confirm and not cancel then confirm = false end  -- a plain contact-card "Call" button has no Cancel
local state = "idle"
if incoming then state = "incoming"
elseif active then state = "active"
elseif confirm then state = "confirm" end
return state .. "|" .. table.concat(texts, ";"):sub(1, 200)
