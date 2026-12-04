"""contact_grid.py OUT.jpg IMG [IMG...] -> labelled grid of stills (name + size), 4 per row. For reviewing candidate first
frames side by side before any video is made."""
import sys
from PIL import Image, ImageDraw, ImageFont
out, fs = sys.argv[1], sorted(sys.argv[2:])
T, cols, lab = 480, 4, 40; rows = (len(fs) + cols - 1) // cols
S = Image.new('RGB', (cols * T, rows * (T + lab)), 'white'); d = ImageDraw.Draw(S)
try: f = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 24)
except Exception: f = ImageFont.load_default()
for i, p in enumerate(fs):
    im = Image.open(p).convert('RGB'); w, h = im.size; im.thumbnail((T, T))
    x, y = (i % cols) * T, (i // cols) * (T + lab)
    S.paste(im, (x + (T - im.width) // 2, y + lab)); d.text((x + 8, y + 8), f"{p.split('/')[-1]}  {w}x{h}", fill='black', font=f)
S.save(out, quality=90)
