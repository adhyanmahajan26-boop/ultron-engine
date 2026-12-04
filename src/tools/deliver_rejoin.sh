#!/bin/bash
# usage: deliver_rejoin.sh PARTS_DIR OUT_FILE
# Rejoins <name>.partNN in order, OUTSIDE any sync folder first, then checks the byte size and SHA-256 against
# PARTS_DIR/SHA256.txt and prints ffprobe's size/duration. Exit 1 on any mismatch. Copy the verified file into the
# Drive for desktop folder afterwards and wait until it has finished uploading before sending a link.
d=$1; out=$2
parts=$(ls "$d" | grep -E '\.part[0-9]+$' | sort)
[ -n "$parts" ] || { echo "no .partNN files in $d"; exit 1; }
: > "$out"; n=0
for p in $parts; do cat "$d/$p" >> "$out"; n=$((n+1)); done
want=$(awk 'NR==1{print $1}' "$d/SHA256.txt"); wantb=$(awk '/^bytes/{print $2}' "$d/SHA256.txt")
got=$( (shasum -a 256 "$out" 2>/dev/null || sha256sum "$out") | awk '{print $1}'); gotb=$(wc -c < "$out" | tr -d " ")
echo "pieces $n  bytes $gotb (want $wantb)  sha256 $got"
if [ "$got" != "$want" ] || [ "$gotb" != "$wantb" ]; then echo "MISMATCH: do not deliver"; exit 1; fi
command -v ffprobe >/dev/null && ffprobe -v error -show_entries stream=codec_type,width,height:format=duration -of compact "$out"
echo "OK: identical to the original"
