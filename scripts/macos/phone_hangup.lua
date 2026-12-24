-- macOS 27 Phone.app: press the end-call button while a call is up.
-- Prints "pressed:<label>" on success, "no-phone-app" / "no-end-button" otherwise.
local apps = hs.application.applicationsForBundleID("com.apple.mobilephone")
if not apps or #apps == 0 then return "no-phone-app" end
local root = hs.axuielement.applicationElement(apps[1])
local found = root:elementSearch(function(e)
  local ok, r = pcall(function() return e:attributeValue("AXRole") end)
  if not ok or r ~= "AXButton" then return false end
  local t = tostring(e:attributeValue("AXTitle") or "")
  local d = tostring(e:attributeValue("AXDescription") or "")
  local s = (t .. " " .. d):lower()
  return s:find("end call") or s:find("hang up") or s:find("hangup") or t == "End" or s:find("end") == 1
end)
if not found or #found == 0 then return "no-end-button" end
local b = found[1]
local ok, err = pcall(function() b:performAction("AXPress") end)
if ok then return "pressed:" .. tostring(b:attributeValue("AXTitle") or b:attributeValue("AXDescription")) end
return "press-failed:" .. tostring(err)
