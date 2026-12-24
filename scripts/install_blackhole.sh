#!/bin/bash
# Install BlackHole 2ch (virtual audio driver) with an admin prompt.
# Usage: bash scripts/install_blackhole.sh [version]
set -euo pipefail
VER="${1:-0.7.1}"
PKG="/tmp/BlackHole2ch-${VER}.pkg"
URL="https://existential.audio/downloads/BlackHole2ch-${VER}.pkg"
SHA="57b540f27a3e29c37e310e01bee0fdfab76733087e47f997ef9dccf851400dcf"  # 0.7.1 (Homebrew cask)

if [ ! -f "$PKG" ]; then
  echo "downloading $URL"
  curl -L --fail -o "$PKG" "$URL"
fi
if [ "$VER" = "0.7.1" ]; then
  echo "$SHA  $PKG" | shasum -a 256 -c -
fi
echo "installing (a password dialog will appear)"
osascript -e "do shell script \"installer -pkg '$PKG' -target /\" with administrator privileges"
echo "done — BlackHole 2ch should now be an audio device (restart coreaudiod or reboot if not)"
