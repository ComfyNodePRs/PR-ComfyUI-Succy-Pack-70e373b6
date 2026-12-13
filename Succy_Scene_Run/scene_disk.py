"""Memory Disk of the Scene Bridge (D-483 / D-501, SPEC_SCENE_DISK.md): the takes and their decoded films in HER folder.

No ComfyUI here, no torch needed: numpy or torch tensors go to bytes in two small functions (_raw / _tensor), the files are plain
safetensors (8-byte header length, a JSON header, the bytes), written by hand so the tests run without the package.

  settings() / save_settings(...)   user/succy/scene_disk.json: folder (none by default), ceiling_gb (20), frames ("raw")
  root()                            <folder>/succy_scene_takes/ or None: nothing is ever written anywhere else
  put_take / get_take / has_take    <key>.latent.safetensors  (the sampler's latent + what the adapter keeps beside it)
  put_film / get_film               <key>.film.safetensors    (the take's whole decode, uint8 frames + sound, its stamp inside)
  (.preview.mp4: D-510 wrote a Preview file here for one night; D-511 took it out: trim / empty still clean those up)
  put_cond / get_cond               <key>.cond.safetensors    (D-697: the scene's words as the text encoder made them, pass 1's)
  put_recipe / last_recipe          <key>.recipe.json         (D-698: what the take was made of, so a take not found says why)
  drop(key), stats(), trim(keep), empty()

Rules: a file that cannot be read is None (the scene is made again), never an exception; every write is `.tmp` + rename; the
"date of use" is the file's mtime (touched on every read), so there is no index to keep in step; trim / empty delete ONLY regular
files directly inside succy_scene_takes/ whose names end with our suffixes. Her folder is hers: we only ever touch our drawer.
"""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
from _succy_common import replace_file  # noqa: E402  (Windows holds a just-written file a moment)

SUB = "succy_scene_takes"
SUFFIXES = (".latent.safetensors", ".film.safetensors", ".preview.mp4", ".cond.safetensors", ".recipe.json")
TMP = ".tmp"
DEFAULTS = {"folder": "", "ceiling_gb": 20.0, "frames": "raw"}
VERSION = "1"
SETTINGS_PATH = None                # None = ComfyUI's user/succy/scene_disk.json (the tests point it at their own temp folder)
as_array = None                     # tests only: wraps a numpy array read back (their stand-in for torch); None = as it is
_KEY = re.compile(r"[0-9a-f]{8,64}(?:_[0-9a-f]{4,64})?")


class _Skip(Exception):
    """A take holding something we do not know how to write: it stays in RAM only (said once by the caller)."""


# ---------------------------------------------------------------------------------------------------------------- settings --

def _settings_path():
    if SETTINGS_PATH:
        return SETTINGS_PATH
    base = None
    try:
        import folder_paths
        user = folder_paths.get_user_directory()
        if isinstance(user, str) and user:          # a stand-in (the bench's MagicMock) is no folder: the temp one instead
            base = os.path.join(user, "succy")
    except Exception:
        pass
    if base is None:
        base = os.path.join(tempfile.gettempdir(), "succy_user")
    return os.path.join(base, "scene_disk.json")


def settings():
    """Her choices for this PC. Reading creates nothing; a broken file = the defaults (no folder: nothing goes to disk)."""
    out = dict(DEFAULTS)
    try:
        with open(_settings_path(), "r", encoding="utf-8") as f:
            got = json.load(f)
        if isinstance(got, dict):
            if isinstance(got.get("folder"), str):
                out["folder"] = got["folder"]
            if isinstance(got.get("ceiling_gb"), (int, float)) and not isinstance(got.get("ceiling_gb"), bool):
                out["ceiling_gb"] = max(0.1, float(got["ceiling_gb"]))
            if got.get("frames") in ("raw",):
                out["frames"] = got["frames"]
    except (OSError, ValueError):
        pass
    return out


def check_folder(folder):
    """'' when `folder` is an existing folder we may write in, else what is wrong (her words)."""
    if not isinstance(folder, str) or not folder.strip():
        return "no folder given"
    folder = os.path.abspath(os.path.expanduser(folder.strip()))
    if not os.path.isdir(folder):
        return f"not a folder: {folder}"
    probe = os.path.join(folder, f".succy_probe_{os.getpid()}")
    try:
        with open(probe, "wb") as f:
            f.write(b"1")
        os.remove(probe)
    except OSError as e:
        return f"cannot write there ({type(e).__name__})"
    return ""


def save_settings(**changes):
    """folder ('' = none), ceiling_gb, frames. A folder must exist and be writable: else ValueError with the reason."""
    cur = settings()
    if "folder" in changes:
        folder = changes["folder"] or ""
        if folder:
            bad = check_folder(folder)
            if bad:
                raise ValueError(bad)
            folder = os.path.abspath(os.path.expanduser(folder.strip()))
        cur["folder"] = folder
    if "ceiling_gb" in changes:
        try:
            cur["ceiling_gb"] = min(100000.0, max(0.1, float(changes["ceiling_gb"])))
        except (TypeError, ValueError):
            raise ValueError("ceiling_gb must be a number")
    if "frames" in changes:
        if changes["frames"] != "raw":
            raise ValueError("frames: only 'raw' for now")
        cur["frames"] = "raw"
    path = _settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_atomic(path, json.dumps(cur, indent=1).encode("utf-8"))
    return cur


def root(make=False):
    """<folder>/succy_scene_takes/ when a folder is chosen and exists; else None. make=True creates the drawer (a write is due)."""
    folder = settings()["folder"]
    if not folder or not os.path.isdir(folder):
        return None
    sub = os.path.join(folder, SUB)
    if make:
        try:
            os.makedirs(sub, exist_ok=True)
        except OSError:
            return None
    return sub if os.path.isdir(sub) else (sub if make else None)


def ready():
    """Disk can work: a folder is chosen and still there."""
    folder = settings()["folder"]
    return bool(folder and os.path.isdir(folder))


# ---------------------------------------------------------------------------------------------------------- tensor <-> bytes --
# safetensors dtype codes; torch's own names on one side, numpy's on the other

_TORCH = {"torch.float32": "F32", "torch.float16": "F16", "torch.bfloat16": "BF16", "torch.float64": "F64", "torch.uint8": "U8",
          "torch.int8": "I8", "torch.int16": "I16", "torch.int32": "I32", "torch.int64": "I64", "torch.bool": "BOOL"}
_NUMPY = {"float32": "F32", "float16": "F16", "float64": "F64", "uint8": "U8", "int8": "I8", "int16": "I16", "int32": "I32",
          "int64": "I64", "bool": "BOOL"}


def _is_torch(x):
    return type(x).__module__.split(".")[0] == "torch" and hasattr(x, "dtype") and hasattr(x, "shape")


def _is_array(x):
    try:
        import numpy as np
        return isinstance(x, np.ndarray)
    except ImportError:
        return False


def _raw(x):
    """A tensor -> (dtype code, shape, bytes, kind). bf16 too (torch: through a uint8 view, numpy has no bf16)."""
    if _is_torch(x):
        import torch
        code = _TORCH.get(str(x.dtype))
        if code is None:
            raise _Skip(f"dtype {x.dtype}")
        t = x.detach().to("cpu").contiguous()
        shape = [int(s) for s in t.shape]
        data = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        return code, shape, data, "torch"
    import numpy as np
    a = np.ascontiguousarray(np.asarray(x))
    code = _NUMPY.get(str(a.dtype))
    if code is None:
        raise _Skip(f"dtype {a.dtype}")
    return code, [int(s) for s in a.shape], a.tobytes(), "numpy"


def _tensor(code, shape, data, kind):
    """The way back: torch when it was torch (and torch is really there), else numpy."""
    if kind == "torch":
        try:
            import torch
            if hasattr(torch, "frombuffer"):
                dt = getattr(torch, {v: k for k, v in _TORCH.items()}[code].split(".", 1)[1])
                if not data:
                    return torch.empty(shape, dtype=dt)
                return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dt).reshape(shape).clone()
        except ImportError:
            pass
    import numpy as np
    np_dt = {v: k for k, v in _NUMPY.items()}.get(code)
    if np_dt is None:
        raise ValueError(f"cannot read {code} without torch")
    a = np.frombuffer(data, dtype=np_dt).reshape(shape).copy()
    return as_array(a) if as_array else a


# --------------------------------------------------------------------------------------------------------- tree <-> tensors --

def _encode(v, tensors, skip=()):
    if v is None or isinstance(v, (bool, int, float, str)):
        return {"v": v}
    if getattr(v, "is_nested", False) and hasattr(v, "unbind"):
        return {"n": [_encode(p, tensors) for p in v.unbind()]}
    if _is_torch(v) or _is_array(v):
        tensors.append(v)
        return {"t": len(tensors) - 1}
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise _Skip("a dict with keys that are not text")
        return {"d": {k: _encode(x, tensors) for k, x in v.items() if k not in skip}}
    if isinstance(v, tuple):
        return {"tu": [_encode(x, tensors) for x in v]}
    if isinstance(v, list):
        return {"l": [_encode(x, tensors) for x in v]}
    raise _Skip(f"a {type(v).__name__}")


def _decode(node, tensors, nested):
    if "v" in node:
        return node["v"]
    if "t" in node:
        return tensors[node["t"]]
    if "n" in node:
        parts = tuple(_decode(p, tensors, nested) for p in node["n"])
        if nested is None:
            raise ValueError("a nested tensor and no way to rebuild it")
        return nested(parts)
    if "d" in node:
        return {k: _decode(x, tensors, nested) for k, x in node["d"].items()}
    if "tu" in node:
        return tuple(_decode(x, tensors, nested) for x in node["tu"])
    if "l" in node:
        return [_decode(x, tensors, nested) for x in node["l"]]
    raise ValueError("unknown node")


def _pack_file(tree, meta):
    tensors = []
    enc = _encode(tree, tensors, skip=("anchor",))      # the anchor is a cache of the take, rebuilt when needed
    header, blobs, off, kinds = {}, [], 0, []
    for i, x in enumerate(tensors):
        code, shape, data, kind = _raw(x)
        header[f"t{i}"] = {"dtype": code, "shape": shape, "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        kinds.append(kind)
        off += len(data)
    header["__metadata__"] = {"succy": json.dumps({"tree": enc, "kinds": kinds, **meta}, separators=(",", ":")),
                              "format": "succy_scene_disk", "version": VERSION}
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h += b" " * (-len(h) % 8)                            # safetensors aligns the data on 8 bytes
    return struct.pack("<Q", len(h)) + h + b"".join(blobs)


def _unpack_file(blob, nested):
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + n].decode("utf-8"))
    meta = json.loads(header["__metadata__"]["succy"])
    if header["__metadata__"].get("version") != VERSION:
        raise ValueError("another version")
    data = blob[8 + n:]
    tensors = []
    for i, kind in enumerate(meta["kinds"]):
        h = header[f"t{i}"]
        b, e = h["data_offsets"]
        tensors.append(_tensor(h["dtype"], h["shape"], data[b:e], kind))
    return _decode(meta["tree"], tensors, nested), meta


# ------------------------------------------------------------------------------------------------------------------- files --

def _write_atomic(path, data):
    tmp = path + TMP
    with open(tmp, "wb") as f:
        f.write(data)
    replace_file(tmp, path)


def _path(key, suffix, make=False):
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        return None
    r = root(make=make)
    return os.path.join(r, key + suffix) if r else None


def _read(path):
    """The whole file, closed at once (Windows: an open file cannot be replaced or deleted); its date of use touched."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError:
        return None
    try:
        os.utime(path, None)
    except OSError:
        pass
    return blob


def _ours(name):
    return any(name.endswith(s) or name.endswith(s + TMP) for s in SUFFIXES)


def _key_of(name):
    for s in SUFFIXES:
        for end in (s, s + TMP):
            if name.endswith(end):
                return name[: -len(end)]
    return None


def _files():
    """[(path, key, bytes, mtime)] of OUR regular files directly inside the drawer: no folder walked, no link followed."""
    r = root()
    if r is None:
        return []
    out = []
    try:
        with os.scandir(r) as it:
            for e in it:
                if not _ours(e.name) or e.is_symlink() or not e.is_file(follow_symlinks=False):
                    continue
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                out.append((e.path, _key_of(e.name), st.st_size, st.st_mtime))
    except OSError:
        return []
    return out


def _remove(path):
    try:
        os.remove(path)
        return True
    except OSError:                                      # Windows: a file still open somewhere stays, the next trim tries again
        return False


# ------------------------------------------------------------------------------------------------------------------- takes --

def put_take(key, take):
    """The take on disk. -> '' written / the reason it was not (no folder, something we cannot write, the disk said no)."""
    path = _path(key, SUFFIXES[0], make=True)
    if path is None:
        return "no folder"
    try:
        _write_atomic(path, _pack_file(take, {"kind": "take"}))
        return ""
    except _Skip as e:
        return f"cannot write {e}"
    except OSError as e:
        _remove(path + TMP)
        return f"the disk said no ({type(e).__name__})"


def get_take(key, nested=None):
    """The take from disk, or None (no folder, no file, a file we cannot read: the scene is made again)."""
    path = _path(key, SUFFIXES[0])
    if path is None or not os.path.isfile(path):
        return None
    blob = _read(path)
    try:
        tree, meta = _unpack_file(blob, nested)
        return tree if meta.get("kind") == "take" and isinstance(tree, dict) else None
    except Exception:
        return None


def has_take(key):
    """A look only (the forecast): the file is there. Its date of use is not touched."""
    path = _path(key, SUFFIXES[0])
    return bool(path and os.path.isfile(path))


def put_cond(key, cond):
    """D-697: a scene's conditioning (positive, negative) under its take's key: a later pass after a restart reads the words here
    instead of loading the text encoder again. -> '' written / the reason it was not (a value we cannot write, the disk said no).
    A negative never encoded (None; the positive itself in files written before audit 02) is written as `same`: read back as
    None, so a pass whose sampler reads it encodes it. — Succubus"""
    path = _path(key, SUFFIXES[3], make=True)
    if path is None:
        return "no folder"
    pos, neg = cond
    try:
        _write_atomic(path, _pack_file({"pos": pos, "neg": None if neg is pos else neg, "same": neg is None or neg is pos}, {"kind": "cond"}))
        return ""
    except _Skip as e:
        return f"cannot write {e}"
    except OSError as e:
        _remove(path + TMP)
        return f"the disk said no ({type(e).__name__})"


def get_cond(key, nested=None):
    """(positive, negative) from disk, or None (no folder, no file, a file we cannot read: the words are encoded again). The
    negative is None when it was never encoded."""
    path = _path(key, SUFFIXES[3])
    if path is None or not os.path.isfile(path):
        return None
    blob = _read(path)
    try:
        tree, meta = _unpack_file(blob, nested)
        return (tree["pos"], None if tree["same"] else tree["neg"]) if meta.get("kind") == "cond" else None
    except Exception:
        return None


def has_cond(key):
    path = _path(key, SUFFIXES[3])
    return bool(path and os.path.isfile(path))


def put_recipe(key, recipe):
    """D-698: what the take was made of (a JSON dict: the parts of its key, whose scene it is), beside it. A recipe is a
    convenience: a write that fails is silent (the take itself is what matters)."""
    path = _path(key, SUFFIXES[4], make=True)
    if path is None:
        return
    try:
        _write_atomic(path, json.dumps(recipe, sort_keys=True).encode("utf-8"))
    except (OSError, TypeError, ValueError):
        _remove(path + TMP)


_WHOSE = {}                         # recipe path -> (mtime, shown, k): each recipe read once per process, not at every forecast


def _read_recipe(path):
    """A recipe read WITHOUT touching the file's date (the trim's order is the take's use, not this look), or None."""
    try:
        with open(path, "rb") as f:
            recipe = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return recipe if isinstance(recipe, dict) and isinstance(recipe.get("parts"), dict) else None


def last_recipe(shown, k):
    """The recipe of the Bridge `shown`'s scene k (0-based) whose take she USED last (a take read from Disk touches its latent,
    not its recipe: the newest date among a key's files is its use), or None."""
    files = _files()
    used = {}
    for _p, key, _s, mtime in files:
        used[key] = max(used.get(key, 0.0), mtime)
    for path, key, _size, mtime in sorted((f for f in files if f[0].endswith(SUFFIXES[4])), key=lambda f: -used[f[1]]):
        whose = _WHOSE.get(path)
        if whose is None or whose[0] != mtime:
            recipe = _read_recipe(path)
            whose = _WHOSE[path] = (mtime, recipe.get("shown"), recipe.get("k")) if recipe else (mtime, None, None)
        if whose[1:] == (shown, k):
            return _read_recipe(path)
    return None


def has_film(key):
    """The film file is there (its stamp is checked only when it is read)."""
    path = _path(key, SUFFIXES[1])
    return bool(path and os.path.isfile(path))


def touch(key):
    """A scene used from RAM is used all the same: its files' date of use moves, so the ceiling lets go of what she does NOT use."""
    for s in SUFFIXES:
        p = _path(key, s)
        if p:
            try:
                os.utime(p, None)
            except OSError:
                pass


def put_film(key, stamp, frames, audio):
    """A take's whole decode (frames uint8 [N,H,W,3] + its sound or None) under the take key and the decoders' stamp."""
    path = _path(key, SUFFIXES[1], make=True)
    if path is None:
        return "no folder"
    try:
        _write_atomic(path, _pack_file({"frames": frames, "audio": audio}, {"kind": "film", "stamp": str(stamp)}))
        return ""
    except _Skip as e:
        return f"cannot write {e}"
    except OSError as e:
        _remove(path + TMP)
        return f"the disk said no ({type(e).__name__})"


def get_film(key, stamp):
    """(frames, audio) of that take decoded by the same decoders, or None."""
    path = _path(key, SUFFIXES[1])
    if path is None or not os.path.isfile(path):
        return None
    blob = _read(path)
    try:
        tree, meta = _unpack_file(blob, None)
        if meta.get("kind") != "film" or meta.get("stamp") != str(stamp):
            return None
        return tree["frames"], tree["audio"]
    except Exception:
        return None


def drop(key):
    """A take sampled again under its old key: its old files are not it."""
    for s in SUFFIXES:
        p = _path(key, s)
        if p and os.path.isfile(p):
            _remove(p)


# ------------------------------------------------------------------------------------------------------- ceiling, emptying --

def stats():
    """{folder, ready, scenes, bytes, gb, ceiling_gb}: what the Bridge's line under Memory says."""
    s = settings()
    files = _files()
    nbytes = sum(f[2] for f in files)
    takes = {f[1] for f in files if f[0].endswith(SUFFIXES[0])}
    return {"folder": s["folder"], "ready": bool(s["folder"] and os.path.isdir(s["folder"])), "scenes": len(takes),
            "bytes": nbytes, "gb": round(nbytes / 1024 ** 3, 2), "ceiling_gb": s["ceiling_gb"], "frames": s["frames"]}


def trim(keep=()):
    """Over the ceiling: the scenes used longest ago go (a take and its film together), never one in `keep` (this Run's).
    -> how many scenes went."""
    ceiling = settings()["ceiling_gb"] * 1024 ** 3
    files = _files()
    total = sum(f[2] for f in files)
    if total <= ceiling:
        return 0
    groups = {}
    for path, key, size, mtime in files:
        g = groups.setdefault(key, {"paths": [], "bytes": 0, "used": 0.0})
        g["paths"].append(path)
        g["bytes"] += size
        g["used"] = max(g["used"], mtime)
    gone = 0
    for key, g in sorted(groups.items(), key=lambda kv: kv[1]["used"]):
        if total <= ceiling:
            break
        if key in keep or (key or "").split("_")[0] in keep:
            continue
        if all([_remove(p) for p in g["paths"]]):
            total -= g["bytes"]
            gone += 1
    return gone


def empty():
    """Every file of ours in the drawer goes (and the drawer, if nothing else is in it). Hers stay. -> {files, bytes}."""
    n, nbytes = 0, 0
    for path, _key, size, _m in _files():
        if _remove(path):
            n += 1
            nbytes += size
    r = root()
    if r:
        try:
            os.rmdir(r)                                  # only if empty: a file of hers inside keeps it
        except OSError:
            pass
    return {"files": n, "bytes": nbytes}
