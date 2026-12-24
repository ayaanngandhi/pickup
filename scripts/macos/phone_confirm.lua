-- macOS 27 Phone.app: press the "Call" button on the call-confirmation popover.
-- Called by pickup.telephony.MacDialer through Hammerspoon's `hs` CLI:
--   hs -c 'return dofile("/path/to/phone_confirm.lua")'
-- Prints "pressed:Call" on success, else a short reason.
local apps = hs.application.applicationsForBundleID("com.apple.mobilephone")
if not apps or #apps == 0 then return "no-phone-app" end
local root = hs.axuielement.applicationElement(apps[1])
local found = root:elementSearch(function(e)
  local ok, r = pcall(function() return e:attributeValue("AXRole") end)
  if not ok or r ~= "AXButton" then return false end
  local t = tostring(e:attributeValue("AXTitle") or "")
  local d = tostring(e:attributeValue("AXDescription") or "")
  return t == "Call" or d == "Call"
end)
if not found or #found == 0 then return "no-call-button" end
local ok, err = pcall(function() found[1]:performAction("AXPress") end)
if ok then return "pressed:Call" end
return "press-failed:" .. tostring(err)
