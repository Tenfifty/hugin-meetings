#!/bin/sh
# Register the native-messaging host with Google Chrome for this user.
# The extension itself is loaded by hand: chrome://extensions, Developer
# mode, "Load unpacked", pick the extension/ directory printed below.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
# The host is part of the hugin-meetings package (hugin_meetings.tabhost), so
# it shares the config: where the timeline and the recorder's links go.
host=$(command -v hugin-meet-tabhost) || {
  echo "hugin-meet-tabhost is not on PATH: install hugin-meetings first" >&2
  exit 1
}
# Fixed by the "key" in extension/manifest.json.
ext_id=hmohegcflliaolhabbeaejjbjjkfiidi
dir="$HOME/.config/google-chrome/NativeMessagingHosts"

mkdir -p "$dir"
cat > "$dir/se.fendrich.hugin_meet_tab.json" <<EOF
{
  "name": "se.fendrich.hugin_meet_tab",
  "description": "Hugin meeting-tab logger",
  "path": "$host",
  "type": "stdio",
  "allowed_origins": ["chrome-extension://$ext_id/"]
}
EOF

echo "Host registered: $dir/se.fendrich.hugin_meet_tab.json"
echo "Load unpacked in chrome://extensions: $here/extension"
