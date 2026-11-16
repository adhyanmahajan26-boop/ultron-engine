#!/bin/zsh
# Start the Studio web UI (port 8790) and, unless NO_TUNNEL=1, a Cloudflare quick tunnel.
# The tunnel's public https link is written to web/LINK.txt.
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
pkill -f "content-studio/web/app.py" 2>/dev/null
pkill -f "cloudflared tunnel --url http://127.0.0.1:8790" 2>/dev/null
sleep 1
nohup uv run --script "$PWD/app.py" > app.log 2>&1 &
[ "$NO_TUNNEL" = 1 ] && exit 0
rm -f LINK.txt
nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8790 > tunnel.log 2>&1 &
for i in {1..40}; do
  u=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' tunnel.log | head -1)
  [ -n "$u" ] && { echo "$u" > LINK.txt; echo "$u"; exit 0; }
  sleep 1
done
echo "tunnel did not report a link; see web/tunnel.log"
