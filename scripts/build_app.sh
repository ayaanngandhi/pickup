#!/bin/bash
# Build dist/Pickup.app from app/pickup_app.swift and install it to /Applications.
# Needs only the Command Line Tools (swiftc), no Xcode.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/dist/Pickup.app"
rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS"
cp "$HERE/app/Info.plist" "$OUT/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Delete :PickupDir" "$OUT/Contents/Info.plist" >/dev/null 2>&1 || true
/usr/libexec/PlistBuddy -c "Add :PickupDir string $HERE" "$OUT/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Delete :PickupBin" "$OUT/Contents/Info.plist" >/dev/null 2>&1 || true
/usr/libexec/PlistBuddy -c "Add :PickupBin string $HERE/.venv/bin/pickup" "$OUT/Contents/Info.plist"
/usr/bin/swiftc -O -target arm64-apple-macos14.0 -framework AppKit "$HERE/app/pickup_app.swift" -o "$OUT/Contents/MacOS/Pickup"
/usr/bin/codesign --force --deep --sign - "$OUT" >/dev/null 2>&1 || true
echo "built $OUT"

DEST="/Applications/Pickup.app"
if [ -w /Applications ]; then
  rm -rf "$DEST"
  cp -R "$OUT" "$DEST"
  echo "installed $DEST"
else
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/Pickup.app"
  cp -R "$OUT" "$HOME/Applications/Pickup.app"
  echo "installed $HOME/Applications/Pickup.app (no write access to /Applications)"
fi
