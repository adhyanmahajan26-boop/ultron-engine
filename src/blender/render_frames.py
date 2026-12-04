"""Final animation frames on the GPU (Metal on Apple Silicon, OptiX/CUDA/HIP elsewhere), 1080x1920 PNG.
blender -b scene.blend -P render_frames.py -- <out_dir> [samples=128] [start] [end] [pct=100]
   or: python render_frames.py -- scene.blend <out_dir> [samples] [start] [end] [pct]   (pip bpy module)
Adaptive sampling 0.015, OIDN denoise, persistent data. Encode afterwards with ffmpeg (-framerate 30 -i f%04d.png).
Run it through src/tools/heavy_run.sh: heavy_guard counts "blender -b" and "render_frames.py" as heavy jobs.
Resumable: existing frames are skipped (placeholders), so a re-run continues where it stopped.
"""
import sys, os, time, bpy
a = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if a and a[0].endswith('.blend'):          # bpy-module mode: python render_mac.py -- file.blend out ...
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a[0])); a = a[1:]
OUT = os.path.abspath(a[0] if a else 'frames')
SPP = int(a[1]) if len(a) > 1 else 128
sc = bpy.context.scene
START = int(a[2]) if len(a) > 2 else sc.frame_start
END = int(a[3]) if len(a) > 3 else sc.frame_end
PCT = int(a[4]) if len(a) > 4 else 100
os.makedirs(OUT, exist_ok=True)

prefs = bpy.context.preferences.addons['cycles'].preferences
backend = None
for b in ('METAL', 'OPTIX', 'CUDA', 'HIP'):
    try:
        prefs.compute_device_type = b; prefs.get_devices()
        if any(d.type == b for d in prefs.devices): backend = b; break
    except Exception: pass
for d in prefs.devices: d.use = (d.type == backend) if backend else True
print('CYCLES BACKEND:', backend, [(d.name, d.type, d.use) for d in prefs.devices], flush=True)

sc.cycles.device = 'GPU' if backend else 'CPU'
sc.cycles.samples = SPP
sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.015
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'; sc.cycles.denoising_use_gpu = True
except Exception: pass
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1080, 1920, PCT
sc.render.use_persistent_data = True
sc.frame_start, sc.frame_end = START, END
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_depth = '8'
sc.render.use_overwrite = False; sc.render.use_placeholder = True
sc.render.filepath = os.path.join(OUT, 'f')
t = time.time()
bpy.ops.render.render(animation=True)
print('DONE', START, END, round(time.time()-t, 1), 's', flush=True)
