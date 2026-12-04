"""One heavy job at a time, across every process that uses this engine.

heavy_guard.sh only looks at what is running right now, so two scripts that both pass the guard in the same second
can still collide. This adds a machine-wide file lock on top of the guard: whoever holds ~/.ultron/heavy.lock owns
the GPU. `with heavy("ltx"):` unloads the studio models and waits for the guard; `with heavy("mlx"):` waits until no
other heavy process (LTX, mflux, LatentSync, HyperFrames render) is running; `with heavy("cpu"):` is for face swaps
and scoring (about 2.5 GB and every core for half a minute): they queue behind renders instead of running beside them.
`with heavy("h3"):` is a MiniMax-H3 take inside mlx-serve (18 Nov 2026): like "ltx" it unloads every other studio model
and waits until no other heavy process runs, but keeps H3 itself when it is already loaded, and counts H3's own resident
memory as available to it; it starts only when the 70 GB H3 can be held, and otherwise fails saying what holds the rest.
It waits for that memory 180 seconds at most (H3_MEM_WAIT): on this machine H3 fits only with other apps closed.

Also, since 17 Nov 2026:
  memory   a job only starts when enough memory is really available for its kind (NEED_GB); otherwise it frees the
           studio models and waits. Nothing is started on top of a full machine.
  awake    the Mac is kept awake for as long as a process that has taken the lock is alive (caffeinate).
  journal  every heavy job writes a line to ~/.ultron/heavy.log when it starts and ends: what, how long, memory and
           swap before and after. `python -m consistency.heavy status` shows the lock, memory and the last jobs.
  drops    `python -m consistency.heavy drops [hours]` says why this Mac went offline: it reads the Claude app's own
           log for lost connections and checks sleep, memory kills and Wi-Fi stalls in the same minutes.
The lock is re-entrant inside one process (a finish step that scores inside a swap does not wait for itself).
"""
import atexit, contextlib, fcntl, json, os, pathlib, re, subprocess, sys, time
import httpx
from . import cfg

LOCK = pathlib.Path.home() / ".ultron/heavy.lock"
# The Studio server (MCP tools and the web UI) queues its own heavy jobs behind this file. Taking it too means a job
# started from the phone and a film run started here can never render at the same time.
STUDIO_LOCK = pathlib.Path(os.environ.get("CONTENT_STUDIO_OUT", pathlib.Path.home() / "ai/content-studio/outputs")) / "locks/heavy0.lock"
PAT = "mflux-generate|ltx-2-mlx (generate|a2v)|scripts/lipsync.py|scripts/inference.py|hyperframes render|mlx_lm|llama"


def loaded_mlx():
    """The models mlx-serve holds now: {id: GB resident}, from /v1/models ("bytes_resident" of each model whose "state" is
    not unloaded). Empty when the server is down."""
    try:
        return {m["id"]: (m.get("bytes_resident") or 0) / 1e9 for m in httpx.get(f"{cfg.MLX_API}/v1/models", timeout=5).json()["data"] if m.get("state") not in (None, "unloaded")}
    except Exception:
        return {}


def holders(n=5):
    """The processes holding the most memory now (resident size, from ps). -> "name 12.3 GB, ..." """
    rows = []
    for l in subprocess.run(["ps", "-axm", "-o", "rss=,comm="], capture_output=True, text=True).stdout.splitlines()[:n]:
        kb, _, cmd = l.strip().partition(" ")
        if kb.isdigit(): rows.append(f"{pathlib.Path(cmd.strip()).name} {int(kb) / 1e6:.1f} GB")
    return ", ".join(rows)


def unload_mlx(log=print, keep=()):
    """Unload every loaded mlx-serve model except the ids in keep (an H3 take keeps H3 resident between takes)."""
    try:
        for m in httpx.get(f"{cfg.MLX_API}/v1/models", timeout=5).json()["data"]:
            if m.get("state") not in (None, "unloaded") and m["id"] not in keep:
                httpx.post(f"{cfg.MLX_API}/v1/unload-model", json={"model": m["id"]}, timeout=120)
    except Exception as e:  # the server being down is fine for an LTX job
        log(f"[heavy] unload: {e}")


def busy():
    r = subprocess.run(["pgrep", "-fl", PAT], capture_output=True, text=True).stdout
    return [l[:90] for l in r.splitlines() if "pgrep" not in l]


def used_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps, n = 16384, 0
    for l in out.splitlines():
        if "page size of" in l:
            ps = int(l.split("page size of")[1].split()[0])
        for key in ("Pages active", "Pages wired down", "Pages occupied by compressor"):
            if l.startswith(key):
                n += int(l.split(":")[1].strip().rstrip("."))
    return n * ps / 1e9


JOURNAL = LOCK.with_name("heavy.log")
NEED_GB = {"ltx": 40.0, "mlx": 28.0, "cpu": 6.0,      # memory that must be available before a job of this kind starts
           "h3": 74.0}      # H3 8-bit resident about 70 GB (docs/HARDWARE.md, measured on this 96 GB M3 Ultra; 70.06 GB on disk in /v1/models) + 4 GB headroom
H3_MEM_WAIT = 180      # seconds an H3 take waits for memory, at most: it waited 23 minutes holding the machine-wide lock for a job that could never fit (18 Nov 2026: this machine idles at 65 to 67 GB available, H3 needs 74)
_depth = 0; _awake = None; _used_mlx = False


def avail_gb():
    """Memory a new job can really have: free + inactive + speculative + purgeable pages."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout; ps, n = 16384, 0
    for l in out.splitlines():
        if "page size of" in l: ps = int(l.split("page size of")[1].split()[0])
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            if l.startswith(key): n += int(l.split(":")[1].strip().rstrip("."))
    return n * ps / 1e9


def swap_mb():
    m = re.search(r"used = ([0-9.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)
    return float(m.group(1)) if m else 0.0


def keep_awake():
    """Hold the Mac awake while this process lives (idle sleep, disk sleep and system sleep)."""
    global _awake
    if _awake is None or _awake.poll() is not None:
        try: _awake = subprocess.Popen(["/usr/bin/caffeinate", "-ims", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception: _awake = None


def _journal(row):
    try:
        with open(JOURNAL, "a") as f: f.write(json.dumps(row) + "\n")
    except Exception:
        pass


def _free_on_exit():
    if _used_mlx: unload_mlx(lambda *_: None)      # free the studio models when a run of image edits ends


atexit.register(_free_on_exit)


@contextlib.contextmanager
def heavy(kind, log=print, max_wait=3600):
    global _depth, _used_mlx
    if _depth:      # this process already owns the machine
        _depth += 1
        try: yield
        finally: _depth -= 1
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True); keep_awake(); t_wait = time.time()
    with open(LOCK, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0); fh.truncate(); fh.write(f"{os.getpid()} {kind} {time.ctime()}\n"); fh.flush()
        sh = None
        if STUDIO_LOCK.parent.exists():
            sh = open(STUDIO_LOCK, "w"); waited = False
            while True:
                try:
                    fcntl.flock(sh, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if not waited:
                        log("[heavy] waiting for the Studio queue's running job"); waited = True
                    time.sleep(3)
        t0 = time.time(); t_mem = None
        while True:
            why = None; short = False
            if kind == "ltx":
                unload_mlx(log)
                g = subprocess.run([cfg.GUARD], capture_output=True, text=True)
                if g.returncode != 0: why = g.stdout.strip()
            elif kind == "mlx":
                b = busy(); u = used_gb()
                if b or u >= 70: why = f"busy={b} used={u:.0f}GB"
            elif kind == "h3":      # as "ltx": the studio's other models out first, no other heavy process; heavy_guard.sh itself is not used, it refuses whenever the server holds any model (H3 too) or 55 GB are in use
                h3 = cfg.MODELS["video"]["h3"]; unload_mlx(log, keep=(h3,))
                b = busy()
                if b: why = f"busy={b}"
            av = avail_gb(); own = loaded_mlx().get(cfg.MODELS["video"]["h3"], 0.0) if kind == "h3" else 0.0      # H3 already loaded: its own resident memory is its to use
            if why is None and av + own < NEED_GB.get(kind, 6.0):      # the memory guard: never start on top of a full machine
                if kind not in ("ltx", "h3"): unload_mlx(log)
                short = True; why = f"only {av + own:.0f} GB of memory available, a {kind} job needs {NEED_GB.get(kind, 6.0):.0f} GB"
                if kind == "h3":
                    why += (f" ({av:.1f} GB free" + (f" + {own:.1f} GB held by H3 itself, already loaded" if own else "") + f"); mlx-serve still holds {loaded_mlx() or 'nothing'};"
                            f" the largest processes: {holders()}. H3 is never started into swap: free memory (close apps) and run the take again")
            if why is None:
                break
            t_mem = (t_mem or time.time()) if short else None
            if kind == "h3" and short and time.time() - t_mem >= H3_MEM_WAIT:      # memory that is not there now will not come by waiting: give the lock back
                if sh is not None: fcntl.flock(sh, fcntl.LOCK_UN); sh.close()
                raise RuntimeError(f"heavy(h3): {why}. Gave up after {H3_MEM_WAIT} s of waiting for memory: on this machine H3 fits only with other apps closed (it idles at 65 to 67 GB available, H3 needs {NEED_GB['h3']:.0f})")
            if time.time() - t0 > max_wait:
                raise RuntimeError(f"heavy({kind}): still blocked after {max_wait}s: {why}")
            log(f"[heavy] waiting: {why}"); time.sleep(20)
        what = " ".join(a for a in sys.argv[:6])[:160]; row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "kind": kind, "what": what,
                                                             "waited_s": round(time.time() - t_wait), "avail_gb": round(avail_gb(), 1), "swap_mb": round(swap_mb())}
        _journal(dict(row, event="start")); _depth = 1; t1 = time.time()
        if kind in ("mlx", "h3"): _used_mlx = True      # the studio models (H3 too) are freed when this process ends
        try:
            yield
        finally:
            _depth = 0
            _journal(dict(row, at=time.strftime("%Y-%m-%d %H:%M:%S"), event="end", seconds=round(time.time() - t1), avail_gb_after=round(avail_gb(), 1), swap_mb_after=round(swap_mb())))
            if sh is not None:
                fcntl.flock(sh, fcntl.LOCK_UN); sh.close()
            fh.seek(0); fh.truncate(); fcntl.flock(fh, fcntl.LOCK_UN)


def status():
    holder = LOCK.read_text().strip() if LOCK.exists() else ""
    alive = bool(holder) and subprocess.run(["kill", "-0", holder.split()[0]], capture_output=True).returncode == 0
    rows = [json.loads(l) for l in JOURNAL.read_text().splitlines()[-12:]] if JOURNAL.exists() else []
    r = subprocess.run(["route", "-n", "get", "default"], capture_output=True, text=True).stdout; iface = (re.search(r"interface: (\S+)", r) or [None, None])[1]
    port = subprocess.run(["networksetup", "-listallhardwareports"], capture_output=True, text=True).stdout
    kind = "Wi-Fi" if iface and re.search(r"Hardware Port: Wi-Fi\nDevice: " + re.escape(iface), port) else ("Ethernet" if iface else "none")
    return {"lock": holder if alive else "free", "busy": busy(), "memory_available_gb": round(avail_gb(), 1), "swap_used_mb": round(swap_mb()), "need_gb": NEED_GB,
            "network": {"interface": iface, "type": kind, "note": "on Wi-Fi" if kind == "Wi-Fi" else ""}, "last_jobs": rows}


def drops(hours=3.0):
    """Why did this Mac go offline? Lost connections from the Claude app's log, with sleep, memory kills and Wi-Fi stalls
    checked for the same span. -> {"offline": [{"from", "to", "seconds"}], "slept", "memory_kills", "wifi_stalls", "verdict"}"""
    logf = pathlib.Path.home() / "Library/Logs/Claude/main.log"; since = time.time() - hours * 3600; wins = []; start = None
    if logf.exists():
        for l in logf.read_text(errors="ignore").splitlines():
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) .*\[remote-tools-device\] (reconnect #1 |authenticated)", l)
            if not m: continue
            t = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
            if t < since: continue
            if m.group(2).startswith("reconnect") and start is None: start = (t, m.group(1))
            elif m.group(2) == "authenticated" and start is not None:
                wins.append({"from": start[1], "to": m.group(1), "seconds": int(t - start[0])}); start = None
    a, b = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since)), time.strftime("%Y-%m-%d %H:%M:%S")
    pm = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, errors="replace").stdout
    slept = [l[:80] for l in pm.splitlines() if l[:19] >= a and re.search(r"\t(Sleep|Wake|DarkWake)\s", l)]
    def logcount(pred, pat):
        try:
            out = subprocess.run(["/usr/bin/log", "show", "--start", a, "--end", b, "--style", "compact", "--predicate", pred], capture_output=True, text=True, errors="replace", timeout=240).stdout
            return len(re.findall(pat, out))
        except Exception:
            return None
    kills = logcount('process == "kernel" AND (eventMessage CONTAINS[c] "memorystatus" OR eventMessage CONTAINS[c] "jetsam")', r"kill|jetsam")
    stalls = logcount('process == "symptomsd" AND (eventMessage CONTAINS "Data Stall score" OR eventMessage CONTAINS "Realtime LQM changed: new-lqm 50" OR eventMessage CONTAINS "Realtime LQM changed: new-lqm 20" OR eventMessage CONTAINS "Realtime LQM changed: new-lqm 10")', r"Data Stall score|new-lqm (50|20|10) ")
    long = [w for w in wins if w["seconds"] >= 30]
    if not long: verdict = "no long disconnections in this span"
    elif slept: verdict = "the Mac slept or woke in this span: check the power settings"
    elif kills: verdict = "the system killed processes for memory in this span"
    elif stalls and stalls > 20: verdict = (f"the network: the system reported {stalls} data stalls while the Mac stayed awake and nothing was killed. On 17 Nov 2026 the router "
                                            "answered throughout while the internet behind it and name lookups did not: the router's internet side, not the Wi-Fi signal")
    else: verdict = "the connection to the Claude service was lost while the Mac stayed awake, nothing was killed and Wi-Fi reported no stalls: most likely the internet line or the service"
    return {"span": [a, b], "offline": wins, "slept": slept[:6], "memory_kills": kills, "wifi_stalls": stalls, "status": status()["network"], "verdict": verdict}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    print("JSON:" + json.dumps(drops(float(sys.argv[2]) if len(sys.argv) > 2 else 3.0) if cmd == "drops" else status(), indent=1))
