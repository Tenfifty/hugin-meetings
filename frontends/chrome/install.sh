#!/bin/sh
# Register the native-messaging host with Google Chrome for this user.
# The extension itself is loaded by hand: chrome://extensions, Developer
# mode, "Load unpacked", pick the extension/ directory printed below.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
host="$here/host/hugin_meet_tab_host.py"
# Fixed by the "key" in extension/manifest.json.
ext_id=hmohegcflliaolhabbeaejjbjjkfiidi
dir="$HOME/.config/google-chrome/NativeMessagingHosts"

chmod +x "$host"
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
