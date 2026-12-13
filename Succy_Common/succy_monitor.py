# Succy resource monitor backend v1.0.0 (D-262)
# The numbers behind the top-bar monitor (dev/src/Succy_TopBar.js):
#   GET /succy/monitor/stats -> cpu (total, per core, temperature), ram (ComfyUI models / ComfyUI process / other), disks
#   (the output folder's and the models folder's drive), one entry per CUDA GPU (load, temperature, watts, VRAM split in three:
#   models loaded by ComfyUI, torch's working memory, everything outside ComfyUI).
# Every source is optional: psutil (ComfyUI ships it), pynvml (nvidia-ml-py: load / temperature / watts), torch.cuda (VRAM).
# ?tiles=ram,gpu (A9): the page says which tiles it shows; only those sources are read (RAM alone = no NVML, no sensors, no disk).
# A missing one leaves its fields at None and the page hides that tile. One snapshot costs ~1 ms (no blocking calls).
# Loaded by succy_canvas_menu.py (so __init__.py stays untouched). She watches everything, darling: that's how she knows when to strike.
import os
import shutil
import sys
import threading
import time

from aiohttp import web
from server import PromptServer

try:
    import psutil
except Exception:          # ComfyUI requires it; without it CPU / RAM read as None
    psutil = None

try:
    import torch
except Exception:
    torch = None

GB = 1024 ** 3
_nvml = {"ok": None, "mod": None}
_lock = threading.Lock()

# Slow readings kept for a while (A9): the temperature sensors and the drive usage don't change every 1.5 s, and the NVML handle
# and the device name of a card are the same for as long as ComfyUI runs.
_TTL = {"temp": 8.0, "disks": 30.0}
_cache = {}
_handles = {}
_names = {}


def _cached(key, ttl, fn):
    """fn() at most once per `ttl` seconds; its last value in between (a failing fn keeps the last good one)."""
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    try:
        val = fn()
    except Exception:
        val = hit[1] if hit else None
    _cache[key] = (now, val)
    return val


def _gb(n):
    return None if n is None else round(float(n) / GB, 2)


def _pct(used, total):
    try:
        return round(100.0 * float(used) / float(total), 1) if total else None
    except Exception:
        return None


def nvml():
    """pynvml once, lazily; None when the driver library or the package is missing (AMD, Mac, CPU-only)."""
    with _lock:
        if _nvml["ok"] is None:
            try:
                import pynvml
                pynvml.nvmlInit()
                _nvml["mod"], _nvml["ok"] = pynvml, True
            except Exception:
                _nvml["ok"] = False
        return _nvml["mod"] if _nvml["ok"] else None


def cpu_temp(sensors):
    """The package temperature out of psutil.sensors_temperatures() (Linux; Windows gives nothing). None when unknown."""
    if not sensors:
        return None
    for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
        rows = sensors.get(key) or []
        for r in rows:
            label = (getattr(r, "label", "") or "").lower()
            if label.startswith(("package", "tctl", "tdie")) or key in ("cpu_thermal", "acpitz"):
                return round(float(r.current), 1)
        if rows:
            return round(float(rows[0].current), 1)
    return None


def read_cpu(temp_too=True):
    if psutil is None:
        return None
    try:
        cores = psutil.cpu_percent(interval=None, percpu=True)     # since the previous call: never blocks
        total = round(sum(cores) / len(cores), 1) if cores else None
        temp = None
        try:
            if temp_too:
                temp = _cached("temp", _TTL["temp"], lambda: cpu_temp(psutil.sensors_temperatures()) if hasattr(psutil, "sensors_temperatures") else None)
        except Exception:
            pass
        return {"pct": total, "cores": [round(c, 1) for c in cores], "temp": temp,
                "count": psutil.cpu_count(logical=True), "physical": psutil.cpu_count(logical=False)}
    except Exception:
        return None


def loaded_models():
    """ComfyUI's loaded models: [(name, bytes in VRAM, bytes offloaded to RAM, device)]. Empty when nothing is loaded."""
    out = []
    try:
        import comfy.model_management as mm
        for lm in list(getattr(mm, "current_loaded_models", []) or []):
            patcher = getattr(lm, "model", None)
            if patcher is None:
                continue
            try:
                total = int(patcher.model_size())
            except Exception:
                total = 0
            try:
                on_gpu = int(patcher.loaded_size())
            except Exception:
                on_gpu = total
            dev = str(getattr(lm, "device", "") or getattr(patcher, "load_device", ""))
            if not dev.startswith("cuda"):
                on_gpu = 0                           # a model "loaded" on the CPU lives in RAM entirely
            inner = getattr(patcher, "model", None)
            name = type(inner).__name__ if inner is not None else type(patcher).__name__
            out.append((name, on_gpu, max(0, total - on_gpu), dev))
    except Exception:
        pass
    return out


def split_vram(total, free, reserved, models_vram):
    """The three slices of one GPU's used VRAM, in bytes: ComfyUI models · ComfyUI working memory · outside ComfyUI.
    Classic engine: the weights sit inside torch's reserved pool (models <= reserved), the rest of the pool is working memory.
    New engines (ComfyUI 0.4x dynamic VRAM, D-263b): the weights live OUTSIDE torch's pool (reserved < models): then reserved is
    all working memory. Anything odd is clamped to what is used, never negative."""
    used = max(0, total - free)
    reserved, models_vram = max(0, reserved), max(0, models_vram)
    work = reserved - models_vram if reserved >= models_vram else reserved
    models = min(models_vram, used)
    work = min(work, used - models)
    return {"used": used, "models": models, "work": work, "other": used - models - work}


def split_ram(total, available, rss, models_ram):
    """RAM in bytes: ComfyUI models offloaded to RAM · the rest of the ComfyUI process · other programs."""
    used = max(0, total - available)
    rss = min(max(0, rss), used)
    models = min(max(0, models_ram), rss)
    return {"used": used, "models": models, "work": rss - models, "other": used - rss}


def read_ram(models):
    if psutil is None:
        return None
    try:
        vm = psutil.virtual_memory()
        rss = psutil.Process(os.getpid()).memory_info().rss
        s = split_ram(vm.total, vm.available, rss, sum(m[2] for m in models))
        return {"total": _gb(vm.total), "pct": _pct(s["used"], vm.total), **{k: _gb(v) for k, v in s.items()}}
    except Exception:
        return None


# --- D-484: the "sleeping GPU" recorder ------------------------------------------------------------------------------------------
# Her H3 Runs stop for 2-3 min while a model loads and the tiles go dark (= 3 readings in a row timed out). Each reading says which
# driver call it is in (_mark); the first timeout opens a record: the stuck call and its age, how many readings are piled up in the
# thread pool, the process CPU over the 3 s (busy or waiting) and where ComfyUI's worker thread is (its Python stack: the frame in
# execution.py's chain). The record closes on the first reading that answers again. GET /succy/monitor/stall reads it AFTERWARDS:
# opening the console or switching window may wake the GPU, so nothing is measured from the page during the stall.
STALL = {"inflight": 0, "cur": None, "last": [], "longest": None, "count": 0}
_phases = {}                                  # thread id -> (call it is in, since)
_stall_lock = threading.Lock()


def _mark(phase):
    me = threading.get_ident()
    if me in _phases:                         # only readings started by timed_snapshot (a direct snapshot() leaves no trace)
        _phases[me] = (phase, time.monotonic())


def worker_stack(depth=8):
    """Innermost frames of ComfyUI's worker thread (the one with execution.py in its stack), innermost first; [] when idle."""
    import traceback
    me = threading.get_ident()
    for tid, frame in list(sys._current_frames().items()):
        if tid == me:
            continue
        try:
            st = traceback.extract_stack(frame)
        except Exception:
            continue
        if any(f.filename.replace("\\", "/").endswith("/execution.py") or f.filename == "execution.py" for f in st):
            return [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(st[-depth:])]
    return []


def timed_snapshot(tiles=None):
    """snapshot() counted in flight, with its call marks cleaned up when it returns (however late)."""
    with _stall_lock:
        STALL["inflight"] += 1
    _phases[threading.get_ident()] = ("start", time.monotonic())
    try:
        return snapshot(tiles)
    finally:
        _phases.pop(threading.get_ident(), None)
        with _stall_lock:
            STALL["inflight"] -= 1


def stall_seen(cpu0, t0):
    """A reading did not answer in time: open (or feed) the current record."""
    now = time.monotonic()
    cur = STALL["cur"]
    if cur is None:
        cur = STALL["cur"] = {"at": time.strftime("%H:%M:%S"), "t0": t0, "timeouts": 0, "stuck": [], "inflight_max": 0,
                              "cpu_core_pct": [], "worker_tops": {}, "worker_first": None, "worker_last": None}
    cur["timeouts"] += 1
    ages = sorted(((p, now - s) for p, s in list(_phases.values())), key=lambda x: -x[1])
    cur["stuck"] = [f"{p} {a:.0f}s" for p, a in ages[:4]]
    cur["inflight_max"] = max(cur["inflight_max"], STALL["inflight"])
    if len(cur["cpu_core_pct"]) < 30:                 # 100 = one core flat out, ~0 = everybody waiting
        cur["cpu_core_pct"].append(round(100.0 * (time.process_time() - cpu0) / max(1e-3, now - t0)))
    st = worker_stack()
    top = st[0] if st else "worker idle (no execution.py in any thread)"
    if top in cur["worker_tops"] or len(cur["worker_tops"]) < 12:
        cur["worker_tops"][top] = cur["worker_tops"].get(top, 0) + 1
    cur["worker_first"] = cur["worker_first"] or st
    cur["worker_last"] = st


def stall_over():
    """A reading answered again: close the record (kept, last 3)."""
    cur = STALL["cur"]
    if cur is None:
        return
    cur["dur_s"] = round(time.monotonic() - cur.pop("t0"))
    cur["ended"] = time.strftime("%H:%M:%S")
    STALL["last"] = ([cur] + STALL["last"])[:3]
    STALL["count"] += 1
    # the 3-4 s blips of a busy sampler push a real 2-min sleep out of "last": the longest one stays until ComfyUI restarts
    if STALL["longest"] is None or cur["dur_s"] >= STALL["longest"]["dur_s"]:
        STALL["longest"] = cur
    STALL["cur"] = None


def stall_report(ring=60):
    cur = STALL["cur"]
    live = None
    if cur is not None:
        live = {k: v for k, v in cur.items() if k != "t0"}
        live["dur_s"] = round(time.monotonic() - cur["t0"])
    fz = {k: FROZEN[k] for k in ("on", "beats", "count", "longest", "err")}
    fz["last"] = FROZEN["last"][:1]
    return {"ring": RING["rows"][-int(ring):] if ring else [], "frozen": fz, "inflight": STALL["inflight"], "count": STALL["count"], "longest": STALL["longest"], "now": live,
            "last": STALL["last"][:1], "worker_now": worker_stack(4)}


# --- D-484b: the WHOLE process frozen (her 2nd paste: a 3 s timer fired 77 s late, the page got no answer) -----------------------
# The recorder above needs the GIL, the one thing a frozen process does not give. faulthandler's watchdog is a C thread: it dumps
# every thread's Python stack WITHOUT the GIL. The loop re-arms it every BEAT s (a dead-man switch): while the loop lives it never
# fires; frozen, it dumps every ARM s into its own file. The next beat (late = how long the loop was gone) reads what was dumped
# and keeps it, so the stack of the call holding everybody is seen DURING the freeze, not after. It runs with the tab hidden too.
import faulthandler
import re

BEAT, ARM, LATE = 2.0, 8.0, 5.0
FROZEN = {"on": False, "beats": 0, "count": 0, "longest": None, "last": [], "err": ""}
_dump = {"f": None, "size": 0, "next": 0.0}
_FRAME = re.compile(r'File "(.*?)", line (\d+) in (\S+)')
_IDLE = ("wait", "select", "_worker", "get", "accept", "_recv_into", "recv_into", "sleep", "run_forever", "_run_once", "poll")


def parse_dump(text, depth=7):
    """faulthandler's text -> [dump: [{"thread", "frames"}]], frames innermost first as "file:line func"; only the threads that
    are doing something (the idle pool / queue waiters are dropped) and always ComfyUI's worker (execution.py) and the loop."""
    dumps = []
    for chunk in re.split(r"Timeout \([^)]*\)!", text):
        threads = []
        for block in re.split(r"\n(?=(?:Current thread|Thread) 0x)", chunk):
            head = block.strip().split("\n", 1)[0]
            if not head.startswith(("Current thread", "Thread")):
                continue
            fr = [(os.path.basename(f.replace("\\", "/")), ln, fn) for f, ln, fn in _FRAME.findall(block)]
            files = [f for f, _l, _n in fr]
            key = "execution.py" in files or "base_events.py" in files or any("succy" in f.lower() for f in files)
            if not fr or (not key and fr[0][2] in _IDLE):
                continue
            role = "worker" if "execution.py" in files else ("loop" if "base_events.py" in files else "other")
            threads.append({"thread": role + (" (current)" if head.startswith("Current") else ""),
                            "frames": [f"{f}:{ln} {fn}" for f, ln, fn in fr[:depth]]})
        if threads:
            dumps.append(threads)
    return dumps


def _dump_file():
    if _dump["f"] is None:
        import tempfile
        _dump["f"] = open(os.path.join(tempfile.gettempdir(), f"succy_frozen_{os.getpid()}.txt"), "a+")
    return _dump["f"]


def beat(now=None):
    """One heartbeat of the loop: what the watchdog dumped since the last one (if anything) + re-arm it."""
    now = time.monotonic() if now is None else now
    f = _dump_file()
    late = now - _dump["next"] if _dump["next"] else 0.0
    size = os.fstat(f.fileno()).st_size
    if size > _dump["size"]:
        f.flush()
        f.seek(_dump["size"])
        dumps = parse_dump(f.read())
        rec = {"at": time.strftime("%H:%M:%S"), "late_s": round(late), "dumps": len(dumps),
               "first": dumps[0] if dumps else [], "last": dumps[-1] if len(dumps) > 1 else []}
        FROZEN["count"] += 1
        FROZEN["last"] = ([rec] + FROZEN["last"])[:3]
        if FROZEN["longest"] is None or rec["late_s"] >= FROZEN["longest"]["late_s"]:
            FROZEN["longest"] = rec
        if size > 4 * 1024 * 1024:                      # the file never grows past a few MB
            f.truncate(0)
            size = 0
    _dump["size"] = size
    faulthandler.dump_traceback_later(ARM, repeat=True, file=f)
    _dump["next"] = now + BEAT
    FROZEN["beats"] += 1


# --- D-484c: the "soft" block (her 3rd paste: tiles ON, fans low, stuck, YouTube starts it again) -------------------------------
# Neither recorder above fires then (loop and readings answer). So every beat writes ONE row, no trigger: where the worker is, the
# process CPU since the last beat, how many /stats readings the page asked (0 = page hidden / monitor off) and the slowest, the
# GPU load of the last reading (no new driver call here) and the Windows timer resolution (a background program may get 15.6 ms
# ticks until another one, a playing video for instance, asks for 1 ms). Same worker frame + same timer = one row, counted.
RING = {"rows": [], "cpu": None, "req": 0, "req_ms": 0, "gpu": None}
RING_MAX = 160


def timer_res_ms():
    """The system timer resolution in ms (Windows), None elsewhere or when unknown."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        lo, hi, cur = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_ulong()
        ctypes.windll.ntdll.NtQueryTimerResolution(ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(cur))
        return round(cur.value / 10000.0, 2)
    except Exception:
        return None


def ring_row(now=None):
    now = time.monotonic() if now is None else now
    cpu_now = time.process_time()
    last = RING["cpu"]
    RING["cpu"] = (now, cpu_now)
    cpu = round(100.0 * (cpu_now - last[1]) / max(1e-3, now - last[0])) if last else None
    st = worker_stack(2)
    w = " < ".join(st) if st else "idle"
    tr = timer_res_ms()
    g = RING["gpu"]
    gpu = g[1] if g and now - g[0] < 10 else None
    req, ms = RING["req"], RING["req_ms"]
    RING["req"], RING["req_ms"] = 0, 0
    rows = RING["rows"]
    if rows and rows[-1]["w"] == w and rows[-1]["tr"] == tr and (rows[-1]["req"] > 0) == (req > 0):
        r = rows[-1]
        r["n"] += 1
        r["cpu"] = max(r["cpu"] or 0, cpu or 0)
        r["req"] += req
        r["ms"] = max(r["ms"], ms)
        if gpu is not None:
            r["gpu"] = gpu
    else:
        rows.append({"t": time.strftime("%H:%M:%S"), "n": 1, "w": w, "cpu": cpu, "req": req, "ms": ms, "gpu": gpu, "tr": tr})
        del rows[:-RING_MAX]


def start_beats(loop):
    """The heartbeat on the server's loop (once)."""
    if FROZEN["on"]:
        return
    FROZEN["on"] = True

    def tick():
        try:
            beat()
            ring_row()
        except Exception as e:                          # a recorder never breaks the server
            FROZEN["err"] = f"{type(e).__name__}: {e}"
        loop.call_later(BEAT, tick)
    loop.call_soon_threadsafe(tick)


def _gpu_nvml(handle):
    nv = nvml()
    out = {"load": None, "temp": None, "watts": None, "watts_max": None}
    if nv is None or handle is None:
        return out
    for key, fn in (("load", lambda: _mark("nvml:load") or nv.nvmlDeviceGetUtilizationRates(handle).gpu),
                    ("temp", lambda: _mark("nvml:temp") or nv.nvmlDeviceGetTemperature(handle, 0)),       # 0 = NVML_TEMPERATURE_GPU
                    ("watts", lambda: _mark("nvml:watts") or round(nv.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)),
                    ("watts_max", lambda: _mark("nvml:limit") or round(nv.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1))):
        try:
            out[key] = fn()
        except Exception:
            pass
    return out


def _pci_bus_string(props):
    """NVML's "domain:bus:device.0" text for a torch device (torch hands the three parts as INTEGERS), or None."""
    try:
        dom, bus, dev = (int(getattr(props, k)) for k in ("pci_domain_id", "pci_bus_id", "pci_device_id"))
        return "%08X:%02X:%02X.0" % (dom, bus, dev)
    except Exception:
        return None


def _nvml_handle(i):
    """The NVML handle of torch's cuda:i (by PCI address when torch knows it: CUDA_VISIBLE_DEVICES reorders the indices).
    Never hand NVML anything but real bytes: a C call fed an int is an access violation, and no try/except catches that
    (it took the whole ComfyUI down mid-sampling). Whisper sweet nothings to the driver, never raw integers, darling."""
    nv = nvml()
    if nv is None:
        return None
    _mark("nvml:handle")
    try:
        bus = _pci_bus_string(torch.cuda.get_device_properties(i))
        if bus:
            return nv.nvmlDeviceGetHandleByPciBusId(bus.encode("ascii"))
    except Exception:
        pass
    try:
        return nv.nvmlDeviceGetHandleByIndex(i)
    except Exception:
        return None


def _handle_cached(i):
    """NVML handle of cuda:i, looked up once (a real handle only: a failed lookup is retried next time)."""
    h = _handles.get(i)
    if h is None:
        h = _nvml_handle(i)
        if h is not None:
            _handles[i] = h
    return h


def read_gpus(models, with_nvml=True):
    if torch is None:
        return []
    try:
        _mark("cuda:is_available")
        if not torch.cuda.is_available():
            return []
        n = int(torch.cuda.device_count())
    except Exception:
        return []
    gpus = []
    for i in range(n):
        try:
            _mark("cuda:mem_get_info")
            free, total = torch.cuda.mem_get_info(i)
            _mark("cuda:memory_reserved")
            reserved = torch.cuda.memory_reserved(i)
            mine = sum(m[1] for m in models if m[3] == f"cuda:{i}" or (i == 0 and m[3] == "cuda"))
            s = split_vram(total, free, reserved, mine)
            if i not in _names:
                _mark("cuda:device_name")
                _names[i] = torch.cuda.get_device_name(i)
            g = {"index": i, "name": _names[i], "total": _gb(total), "pct": _pct(s["used"], total),
                 **{k: _gb(v) for k, v in s.items()}}
            if with_nvml:
                g.update(_gpu_nvml(_handle_cached(i)))
            gpus.append(g)
        except Exception:
            continue
    return gpus


def _folder(kind):
    try:
        import folder_paths
        if kind == "output":
            return folder_paths.get_output_directory()
        return folder_paths.models_dir
    except Exception:
        return None


def read_disks():
    """Drive usage, re-read every 30 s at most (it moves slowly and statting a spun-down disk is not free)."""
    return _cached("disks", _TTL["disks"], _read_disks) or []


def _read_disks():
    """The drive of the output folder and the one of the models folder (once if they are the same drive)."""
    out, seen = [], set()
    for kind in ("output", "models"):
        path = _folder(kind)
        if not path:
            continue
        try:
            path = os.path.abspath(path)
            dev = os.stat(path).st_dev
            if dev in seen:
                for d in out:
                    if d["dev"] == dev:
                        d["role"] += " + " + kind
                continue
            seen.add(dev)
            u = shutil.disk_usage(path)
            out.append({"role": kind, "path": path, "dev": dev, "total": _gb(u.total), "used": _gb(u.used),
                        "free": _gb(u.free), "pct": _pct(u.used, u.total)})
        except Exception:
            continue
    for d in out:
        d.pop("dev", None)
    return out


def parse_tiles(raw):
    """?tiles=ram,gpu -> {"ram","gpu"}; None (no parameter) = everything, as before. An empty list = nothing to read."""
    if raw is None:
        return None
    return {t for t in (x.strip() for x in raw.split(",")) if t in ("cpu", "ram", "vram", "gpu", "hdd")}


def snapshot(tiles=None):
    """tiles: families the page shows (cpu, ram, vram, gpu, hdd) or None for all. A source nobody shows is not touched."""
    want = (lambda k: True) if tiles is None else (lambda k: k in tiles)
    gpu_wanted = want("vram") or want("gpu")
    _mark("models")
    models = loaded_models() if (want("ram") or gpu_wanted) else []
    return {
        "v": 1,
        "cpu": _mark("cpu") or read_cpu(temp_too=True) if want("cpu") else None,
        "ram": _mark("ram") or read_ram(models) if want("ram") else None,
        "gpus": read_gpus(models, with_nvml=want("gpu")) if gpu_wanted else [],
        "disks": _mark("disks") or read_disks() if want("hdd") else [],
        "models": [{"name": m[0], "vram": _gb(m[1]), "ram": _gb(m[2]), "device": m[3]} for m in models],
        "nvml": bool(nvml()) if want("gpu") else False,
    }


try:
    if psutil is not None:
        psutil.cpu_percent(interval=None, percpu=True)     # primes the counter: the first real reading is not a zero
except Exception:
    pass


@PromptServer.instance.routes.get("/succy/monitor/stats")
async def _monitor_stats(request):
    import asyncio
    if not FROZEN["on"]:
        start_beats(asyncio.get_running_loop())          # fallback if the start below found no loop
    t0, cpu0 = time.monotonic(), time.process_time()
    try:
        # D-385: in a thread, 3 s at most: a CUDA / NVML reading stuck behind a full card must not freeze the server's loop
        snap = await asyncio.wait_for(asyncio.to_thread(timed_snapshot, parse_tiles(request.rel_url.query.get("tiles"))), 3.0)
        stall_over()
        RING["req"] += 1
        RING["req_ms"] = max(RING["req_ms"], round((time.monotonic() - t0) * 1000))
        loads = [g.get("load") for g in snap.get("gpus") or [] if g.get("load") is not None]
        if loads:
            RING["gpu"] = (time.monotonic(), loads[0])
        return web.json_response(snap)
    except asyncio.TimeoutError:
        RING["req"] += 1
        RING["req_ms"] = max(RING["req_ms"], round((time.monotonic() - t0) * 1000))
        try:
            stall_seen(cpu0, t0)
        except Exception:
            pass
        return web.json_response({"v": 1, "error": "the GPU did not answer in 3 s (stuck?)"}, status=503)
    except Exception as e:
        return web.json_response({"v": 1, "error": str(e)}, status=500)


@PromptServer.instance.routes.get("/succy/monitor/stall")
async def _monitor_stall(request):
    """D-484: the record of the last "sleeping GPU" (read after it woke up), answered from the loop: no driver call here."""
    try:
        try:
            n = int(request.rel_url.query.get("ring", "60"))
        except Exception:
            n = 60
        if not FROZEN["on"]:
            import asyncio
            start_beats(asyncio.get_running_loop())
        return web.json_response(stall_report(n))
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


try:                                                      # D-484b: the heartbeat starts with the server
    import asyncio as _asyncio
    _loop = getattr(PromptServer.instance, "loop", None)
    if isinstance(_loop, _asyncio.AbstractEventLoop):
        start_beats(_loop)
except Exception as _e:
    FROZEN["err"] = f"not started: {_e}"
