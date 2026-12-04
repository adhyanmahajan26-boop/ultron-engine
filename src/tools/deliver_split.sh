#!/bin/bash
# usage: deliver_split.sh FILE [PIECE_BYTES=5000000] [OUT_DIR=FILE.parts]
# For moving a large file between machines or into Drive when a single upload is blocked or too big for the channel.
# Writes OUT_DIR/<name>.part00, part01, ... plus SHA256.txt (hash and byte size of the whole file). Upload the folder
# PRIVATELY, then rejoin with deliver_rejoin.sh on the other side. Never change sharing on the pieces or the result.
set -e
f=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); n=${2:-5000000}; d=${3:-$f.parts}
name=$(basename "$f"); base=${name%.*}
mkdir -p "$d"
split -b "$n" -d -a 2 "$f" "$d/$base.part"
( cd "$(dirname "$f")" && shasum -a 256 "$name" 2>/dev/null || sha256sum "$name" ) > "$d/SHA256.txt"
echo "bytes $(wc -c < "$f" | tr -d " ")" >> "$d/SHA256.txt"
ls -l "$d"; cat "$d/SHA256.txt"
