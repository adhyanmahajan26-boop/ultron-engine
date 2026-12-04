---
name: studio-delivery
description: Deliver finished studio files privately - full master plus a small share copy, Google Drive through the Drive for desktop folder, moving big files between the Mac Studio and the MacBook Air by split pieces with checksum, and cleaning up after. Use whenever a video or file goes to the user, a client folder or another machine.
---

# Delivery

## What to deliver
- The **master** (full quality) and a **share copy** about 12 MB for chat and WhatsApp (1080x1920, H.264 + AAC, `+faststart`). For a 4K master also a 1080 downscale.
- The QA sheet or contact sheet beside it, and `NOTES.md` with what it is, the checks and the honest list.
- File names say what and which version: `shower_demo_hindi_v2b_captions.mp4`, `_clean.mp4`, `_share.mp4`, `_4k_2160x3840.mp4`. Keep earlier versions as the fallback; never overwrite a delivered file.

## Privacy rules
- Everything goes up **private**. Never change sharing settings on an existing file, and never create a public link, unless the user asks for that exact file. If an existing file is already link-shared, say so in the report instead of changing it.
- No client material, faces or voices in public places (public repos, public links, social uploads) without the user's go.

## Google Drive
- Preferred: copy into the Drive for desktop folder (`~/Library/CloudStorage/GoogleDrive-<account>/My Drive/<project>/`). Wait until Drive has finished uploading before you send the link (the file must no longer be pending), then get the file id from `xattr -p com.google.drivefs.item-id#S <file>` and send `https://drive.google.com/file/d/<id>/view`.
- Drive for desktop can stream files on demand: reading a file downloads it. Check sizes after copying.

## Moving a big file between machines (Air <-> Studio)
When a direct copy or a single upload is blocked or too big for the channel:
1. On the source machine: `src/tools/deliver_split.sh file.mp4 5000000 file.parts` (pieces + `SHA256.txt` with hash and byte size). Check the pieces rejoin locally first.
2. Upload the pieces privately to a temporary Drive folder (or iCloud Drive if there is room).
3. On the other machine: rejoin **outside** the sync folder with `src/tools/deliver_rejoin.sh parts_dir ~/Downloads/file.mp4`. It refuses on any size or hash mismatch and prints ffprobe's size and duration.
4. Copy the verified file into the Drive folder, wait for the upload, send the link.
5. Move the temporary pieces folder to Drive's trash and tell the user where any leftover local pieces are; do not delete files on the user's machines without permission.

## Report
Lead with the link, then size, resolution, duration, where it sits, that it is private, and any check result (byte-identical, LUFS, frame count). One short message.
