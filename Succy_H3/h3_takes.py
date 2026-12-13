# ====================================================================== #
#  h3_takes.py — where the H3 Director keeps its takes (S4, D-391)       #
#  output/Succy_H3/<project>/project.json + takes/<seg uid>/<key>/       #
#  (take.json + the files the Run writes: video.mp4, audio.wav,          #
#  tail.latent, thumb.webp). project.json is written atomically (tmp +   #
#  replace): a crash leaves the old one or the new one, never half.      #
#  recover() puts back takes the disk has and the project lost. Cap:     #
#  TAKES_CAP per segment, the oldest NOT chosen goes; the chosen never.  #
#  No ComfyUI inside; file hashes cached by size + mtime (with a cap).   #
#  She keeps her favourites, darling. The rest she lets go, gracefully. #
# ====================================================================== #
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections import OrderedDict

try:
    import h3_plan as plan_mod
except ImportError:                         # pragma: no cover
    from . import h3_plan as plan_mod       # type: ignore

PROJECT_FILE = "project.json"
TAKE_FILE = "take.json"
HASH_CAP = 512
_hashes = OrderedDict()
_hash_lock = threading.Lock()


def output_root():
    """ComfyUI's output folder + Succy_H3 (outside ComfyUI: ./output/Succy_H3)."""
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.path.join(os.getcwd(), "output")
    return os.path.join(base, "Succy_H3")


def safe_name(name):
    return re.sub(r"[^\w.-]+", "_", str(name or "")).strip("._")[:80] or "Untitled"


def file_hash(path):
    """sha1 of a file's bytes (first 16 hex), remembered by (path, size, mtime): a Cast of big clips is hashed once."""
    st = os.stat(path)
    sig = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    with _hash_lock:
        if sig in _hashes:
            _hashes.move_to_end(sig)
            return _hashes[sig]
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out = h.hexdigest()[:16]
    with _hash_lock:
        _hashes[sig] = out
        while len(_hashes) > HASH_CAP:
            _hashes.popitem(last=False)
    return out


def _write_json(path, data):
    """D-407: the same words = the file is left alone. The Director's IS_CHANGED is the project file's time: every Run saved the
    project, so a project read from disk looked "changed" at every Queue and the whole chain after it (Create / Save Video) ran again
    for nothing. She doesn't re-sign a letter that says the same thing."""
    text = json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True)
    try:
        with open(path, "r", encoding="utf-8") as f:
            if f.read() == text:
                return False
    except (OSError, ValueError):
        pass
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return True


class Store:
    """One project's folder on disk."""

    def __init__(self, name, root=None):
        self.root = os.path.abspath(root or output_root())
        self.folder = os.path.join(self.root, safe_name(name))

    # ---- project
    @property
    def project_path(self):
        return os.path.join(self.folder, PROJECT_FILE)

    def load(self):
        try:
            with open(self.project_path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def save(self, project):
        os.makedirs(self.folder, exist_ok=True)
        _write_json(self.project_path, project)

    # ---- takes
    def take_dir(self, seg_uid, key):
        return os.path.join(self.folder, "takes", safe_name(seg_uid), safe_name(key))

    def _seg(self, project, seg_uid):
        for s in project["segments"]:
            if s["uid"] == seg_uid:
                return s
        raise KeyError(f"no segment {seg_uid}")

    def add_take(self, project, seg_uid, key, recipe, status="ok", files=(), upstream=None, choose=True):
        """A Run's result -> the segment's takes (same key = replaced, e.g. a failed take re-run). Writes take.json, chooses it
        (unless choose=False), applies the cap, saves the project. -> (take, [keys removed by the cap])."""
        seg = self._seg(project, seg_uid)
        take = {"key": key, "seed": recipe.get("seed"), "created": time.time(), "status": status,
                "files": sorted(files), "upstream": upstream, "recipe": recipe}
        seg["takes"] = [t for t in seg.get("takes") or [] if t["key"] != key] + [take]
        d = self.take_dir(seg_uid, key)
        os.makedirs(d, exist_ok=True)
        _write_json(os.path.join(d, TAKE_FILE), take)
        if choose and status == "ok":
            project.setdefault("chosen", {})[seg_uid] = key
            (project.get("keep") or {}).pop(seg_uid, None)
        removed = self.prune(project, seg_uid)
        self.save(project)
        return take, removed

    def prune(self, project, seg_uid, cap=None):
        """Over the cap: the oldest take that is NOT chosen leaves (folder included). The chosen one never."""
        cap = cap or plan_mod.TAKES_CAP
        seg = self._seg(project, seg_uid)
        ch = (project.get("chosen") or {}).get(seg_uid)
        removed = []
        while len(seg["takes"]) > cap:
            old = min((t for t in seg["takes"] if t["key"] != ch), key=lambda t: t.get("created", 0), default=None)
            if old is None:
                break
            seg["takes"].remove(old)
            self._rmtree(self.take_dir(seg_uid, old["key"]))
            removed.append(old["key"])
        return removed

    def _rmtree(self, d):
        d = os.path.abspath(d)
        if d.startswith(os.path.join(self.folder, "takes") + os.sep) and os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)

    def choose(self, project, seg_uid, key):
        seg = self._seg(project, seg_uid)
        if not any(t["key"] == key and t.get("status") == "ok" for t in seg.get("takes") or []):
            raise KeyError(f"no usable take {key} in this segment")
        project.setdefault("chosen", {})[seg_uid] = key
        (project.get("keep") or {}).pop(seg_uid, None)
        self.save(project)

    def remove_segment(self, project, seg_uid):
        """A segment deleted from the timeline: its takes go with it."""
        project["segments"] = [s for s in project["segments"] if s["uid"] != seg_uid]
        for k in ("chosen", "keep"):
            (project.get(k) or {}).pop(seg_uid, None)
        self._rmtree(os.path.join(self.folder, "takes", safe_name(seg_uid)))
        self.save(project)

    # ---- stale (R35): the three ways out
    def keep_as_is(self, project, seg_uid):
        """Accept the jump: this chosen take stays, not stale any more (until a new take is chosen)."""
        project.setdefault("keep", {})[seg_uid] = (project.get("chosen") or {}).get(seg_uid)
        self.save(project)

    def attach_old(self, project, seg_uid):
        """Put back, upstream, the take this one continues. -> the segment whose chosen take changed (uid) or None."""
        segs = project["segments"]
        i = next(i for i, s in enumerate(segs) if s["uid"] == seg_uid)
        ch = (project.get("chosen") or {}).get(seg_uid)
        take = next((t for t in segs[i].get("takes") or [] if t["key"] == ch), None)
        if i == 0 or take is None or not take.get("upstream"):
            return None
        prev = segs[i - 1]
        if not any(t["key"] == take["upstream"] and t.get("status") == "ok" for t in prev.get("takes") or []):
            return None
        project["chosen"][prev["uid"]] = take["upstream"]
        self.save(project)
        return prev["uid"]

    @staticmethod
    def rerun_chain(p, seg_uid):
        """Re-run chain: this segment and every following one that hangs on it through its Attach (until a New shot)."""
        out, on = [], False
        for s in p["segments"]:
            if s["uid"] == seg_uid:
                on = True
            elif on and s["attach"] in (None, "New shot"):
                break
            if on:
                out.append(s["uid"])
        return out

    # ---- after a crash
    def recover(self, project):
        """Takes on disk the project doesn't list (a crash between the files and project.json) come back; listed takes whose
        folder is gone become 'missing'. -> {"back": n, "missing": n}. Saves only if something changed."""
        back = missing = 0
        for seg in project["segments"]:
            known = {t["key"] for t in seg.get("takes") or []}
            base = os.path.join(self.folder, "takes", safe_name(seg["uid"]))
            for key in sorted(os.listdir(base)) if os.path.isdir(base) else []:
                if key in known:
                    continue
                try:
                    with open(os.path.join(base, key, TAKE_FILE), encoding="utf-8") as f:
                        take = json.load(f)
                except (OSError, ValueError):
                    continue
                if take.get("key") == key:
                    seg.setdefault("takes", []).append(take)
                    back += 1
            for t in seg.get("takes") or []:
                if t.get("status") == "ok" and not os.path.isdir(self.take_dir(seg["uid"], t["key"])):
                    t["status"] = "missing"
                    missing += 1
            seg["takes"] = sorted(seg.get("takes") or [], key=lambda t: t.get("created", 0))
        if back or missing:
            self.save(project)
        return {"back": back, "missing": missing}
