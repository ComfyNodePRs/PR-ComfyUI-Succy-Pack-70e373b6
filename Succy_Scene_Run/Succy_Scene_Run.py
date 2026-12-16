"""Succy Scene Bridge + Succy Scene Collect — the Director's film, one scene at a time, with HER sampler in between (D-460..D-462).

  Bridge  (scene k) -> model, positive, negative, latent, run, seed   -> her sampler ->   Collect (lazy latent)
  Collect: take k in memory? the sampler is never asked. Otherwise keeps the sampler's latent (+ what the adapter keeps beside it:
  H3's latent tail). Then: scenes left = clone the body Bridge..Collect for k+1 (expand) with the Bridge's `state` set; last scene
  = the adapter decodes every take, cuts each head after a join, and glues one film (+ its sound).

The family lives in an ADAPTER (adapter_h3.py: MiniMax H3, picked by the Director's profile; adapter_image.py: any image model,
the plain family). The JOIN lives in the conditioning, so the sampler can stay outside: the Collect of scene k keeps its
take, the Bridge of k+1 writes that take's tail (Latent relay) or its last frame (Last frame) into the positive (D-462).

Take key = the scene's content (prompt, and for H3 the plan's own key: media, duration, attach) + its number + the key of the scene
before when the scene is joined to it (the chain) + a print of every node feeding the Collect except the Director side (sampler,
steps, model loader, Bridge widgets). She only redoes the scenes she touched. The others she already had.
A scene whose take is in memory is not even encoded: the Bridge hands on an empty conditioning, and if ComfyUI's cache gives that
empty output back once the take is gone, the Collect makes the scene again with a full Bridge (D-468, the block before the Bridge).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
import threading
import time

import psutil

from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "Succy_H3"), os.path.join(os.path.dirname(HERE), "Succy_Director")):
    if _p not in sys.path:                  # the adapters import their family's files by name (h3_core, h3_plan, h3_render...)
        sys.path.insert(0, _p)

from _succy_image import BACK_AUDIO, film_turn  # noqa: E402  (D-580: ping pong / reverse, the sound with it)
from _succy_common import display_id, replace_file, graph_body, graph_clone, is_link, media_tag, ram_holder, say, tensor_bytes, trace, unload_only  # noqa: E402
import scene_disk as SD  # noqa: E402  (D-501: Memory Disk, her folder; nothing is written without one)
import scene_tunes as ST  # noqa: E402  (D-671: per-model & shared-audio switches, filtered by Director's family)
import scene_finish as SF  # noqa: E402  (D-687: universal post-glue Finish pipeline)

RUN_TAG = "succy_scene_run"
ADAPTERS = {"h3_profile": "adapter_h3", "h3_image_profile": "adapter_h3_image"}     # the Director's profile module -> its adapter; anything else = adapter_image
_TAKES = OrderedDict()                      # take key -> {"samples": cpu tensor}: the RAM memory of the takes
MEMORY = ("RAM", "Disk", "Off")          # the Bridge's Memory: every pass its own (D-623)
PASS_AUDIO = ("Re-sample audio", "Retain audio")   # D-627: a later pass's sound, made again or the pass before's as it is
_TAKES_MAX = 64                             # a ceiling on the count...
_TAKES_BYTES = 4 * 1024 ** 3                # ...and on the bytes (latents are small: 64 SDXL takes of 4 frames ~ 0.1 GB)
_HELD = {}                                  # audit 06: (Bridge shown id, the Run's t0) -> the takes its film still needs
_LOCK = threading.Lock()



# The Bridge's outputs, in her order (15/11): `run` FIRST (the wire to the Collect), then what goes into her sampler. ComfyUI wires
# by slot NUMBER: every place that reads a slot asks OUT by name, never a bare digit (old workflows are not migrated: pre-alpha).
BRIDGE_OUT = (("run", "SUCCY_RUN"), ("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
              ("latent", "LATENT"), ("seed", "INT"))
OUT = {n: i for i, (n, _t) in enumerate(BRIDGE_OUT)}
# D-624 (her workflow 21/11: Bridge 2's `model` wired from Bridge 1's `model` output; any value on Bridge 1 or the Director side
# redid ALL of pass 2): a Bridge's `model` output is its `model` input as it came (the preview only watches it), so the print
# follows it straight to that input, never into the Bridge, its `run` and the Director behind it
BRIDGE_TYPES = {"Succy_Scene_Bridge"}

def _flat(v, out):
    """Every tensor of a take (dicts, lists, tuples walked; H3's nested AV latent unbound into its parts: a nested tensor has no
    plain shape to ask)."""
    if isinstance(v, dict):
        for x in v.values():
            _flat(x, out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _flat(x, out)
    elif getattr(v, "is_nested", False):
        out.extend(v.unbind())
    elif hasattr(v, "dtype") and hasattr(v, "device"):
        out.append(v)
    return out


def _take_tensors():
    with _LOCK:
        return _flat(list(_TAKES.values()), [])


def _forget_takes():
    with _LOCK:
        _TAKES.clear()
        _HELD.clear()
    if "_FRAMES" in globals():                  # the takes gone, their decodes are no one's (D-496 C)
        _FRAMES.clear()


ram_holder("Scene Collect takes", _forget_takes, _take_tensors)    # the RAM row sees them, ComfyUI's free lets them go

# The LAST film the Collect glued (D-487): (adapter, take keys, fps) -> (images, audio). Same takes again = the very same objects
# handed back: no decode of every take (film_s) and the Preview downstream knows its clip (no second encode). One film only,
# and mostly the one ComfyUI's own output cache is holding anyway; the RAM row sees it and ComfyUI's free lets it go.
_FILM = {}


def _forget_film():
    with _LOCK:
        _FILM.clear()
    if "_RAW" in globals():                     # D-583: the Refresh's copy goes with it (never a film kept behind ComfyUI's back)
        _RAW.clear()


def _film_tensors():
    with _LOCK:
        return _flat(_FILM.get("film"), [])


ram_holder("Scene Collect film", _forget_film, _film_tensors)


class _Store:
    """A small kept-things drawer (key -> value, the oldest first out): a count and a byte ceiling, a RAM row. D-496 B: the words'
    conditioning (what the text encoder saw -> what it said); C: the decoded takes (take key -> frames, sound, seam)."""

    def __init__(self, name, most, ceiling):
        self.d, self.most, self.ceiling, self.name = OrderedDict(), most, ceiling, name
        ram_holder(name, self.clear, self.tensors)

    def get(self, key):
        with _LOCK:
            v = self.d.get(key)
            if v is not None:
                self.d.move_to_end(key)
            return v

    def put(self, key, value):
        with _LOCK:
            self.d.pop(key, None)
            self.d[key] = value
            while len(self.d) > self.most or (len(self.d) > 1 and tensor_bytes(_flat(list(self.d.values()), [])) > self.ceiling):
                self.d.popitem(last=False)

    def drop(self, key):
        with _LOCK:
            self.d.pop(key, None)

    def clear(self):
        with _LOCK:
            self.d.clear()

    def tensors(self):
        with _LOCK:
            return _flat(list(self.d.values()), [])


_TEXTS = _Store("Scene Bridge words", 128, 2 * 1024 ** 3)     # what the TE saw -> its conditioning, on the CPU (D-496 B)
_AHEAD = OrderedDict()                     # (Bridge shown id, the Run's t0) -> done: the words go ahead once per Run
_FRAMES = _Store("Scene Collect decoded takes", _TAKES_MAX, _TAKES_BYTES)   # take key -> its whole decode, uint8 (D-496 C)
_RAW = _Store("Scene Collect films (Refresh)", 2, 8 * 1024 ** 3)   # D-580 Collect shown id -> its film as glued, before the turn
FRAMES_AS = "uint8"                         # how a decoded take sleeps: uint8 (1/4 of the RAM); "float" = as decoded (tests)


def _pack(x):
    """Frames [N,H,W,3] in [0,1] -> uint8 on the CPU (~170 MB for 5 s at 928x512 instead of ~680)."""
    if FRAMES_AS != "uint8":
        return x
    try:
        import torch
        return (x.detach().to("cpu", torch.float32) * 255.0).round_().clamp_(0, 255).to(torch.uint8)
    except (ImportError, AttributeError, TypeError):
        import numpy as np
        return np.clip(np.round(np.asarray(x, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def _unpack(x):
    """uint8 frames -> float32 in [0,1], the IMAGE ComfyUI expects. Fresh or kept, every take takes this same round trip."""
    if FRAMES_AS != "uint8":
        return x
    try:
        import torch
        return x.to(torch.float32) / 255.0
    except (ImportError, AttributeError, TypeError):
        import numpy as np
        return np.asarray(x, dtype=np.float32) / 255.0


def _vae_stamp(run):
    """The decoders as the disk knows them across restarts (an id() does not survive one): their classes + how frames sleep.
    Which VAE FILE is in the take key already (the loader's row is in the print)."""
    return "|".join((type(run.get("vae")).__name__, type(run.get("audio_vae")).__name__, FRAMES_AS, SD.settings()["frames"]))


def _decoded_memo(keys, run):
    """(i, make) -> take i's whole decode: the kept one when the take and its decoders are the same, else make() and kept
    (Memory Off: never kept). Always through _pack / _unpack, so a take kept and a take just decoded give the same film.
    Disk (D-501): RAM -> her folder -> make(); what is made or only in RAM is written there too."""
    who = (id(run.get("vae")), id(run.get("audio_vae")))
    keep = _keeps(run)
    disk = _disk(run)
    stamp = _vae_stamp(run) if disk else None

    def memo(i, make):
        got = _FRAMES.get(keys[i]) if keep else None
        if got is not None and got["who"] != who:
            got = None
        if got is not None and disk:
            SD.touch(keys[i])                                    # used from RAM = used: the ceiling keeps it
        if got is None and disk:
            on = SD.get_film(keys[i], stamp)
            if on is not None:
                got = {"who": who, "frames": on[0], "audio": on[1]}
                _FRAMES.put(keys[i], got)
        if got is None:
            full, audio = make()
            got = {"who": who, "frames": _pack(full), "audio": audio}
            if keep:
                _FRAMES.put(keys[i], got)
        if disk and not SD.has_film(keys[i]):                     # the file, not a flag: emptied / another folder = written again
            why = SD.put_film(keys[i], stamp, got["frames"], got["audio"])
            _disk_say(why)
            if not why:
                gone = SD.trim(keep=set(keys))
                if gone:
                    _say(f"Disk ceiling reached ({SD.settings()['ceiling_gb']:g} GB): {gone} older scene(s) let go from the folder")
        return _unpack(got["frames"]), got["audio"]
    return memo


def _cpu(v):
    try:
        return v.detach().to("cpu")
    except Exception:
        return v


def _keeps(run):
    """RAM or Disk: the takes stay (Off: nothing does)."""
    return (run or {}).get("memory") in ("RAM", "Disk")


def _name_film(film, fkey, run):
    """D-510: the film's name = its takes + cuts + fps + its decoders (what the Collect's own memory goes by), said on its tensors
    (media_tag), so a Preview downstream finds its temp player file again when the same film comes back as new tensors. A name
    only: nothing is written anywhere (D-511). Memory Off: no name (nothing is kept)."""
    if run.get("memory") == "Off":
        return
    name = hashlib.sha1(json.dumps([list(map(str, fkey)), _vae_stamp(run)]).encode()).hexdigest()[:24]
    images, audio = film
    media_tag(images, name)
    if isinstance(audio, dict) and audio.get("waveform") is not None:
        media_tag(audio["waveform"], name + ":sound")


def _disk(run):
    """Disk AND a folder chosen on this PC (D-501). Disk without one works as RAM (the Bridge says so)."""
    return (run or {}).get("memory") == "Disk" and SD.ready()


_DISK_SAID = set()                          # what the disk refused, said once per reason (not once per scene)


def _disk_say(why):
    if why and why != "no folder" and why not in _DISK_SAID:
        _DISK_SAID.add(why)
        _say(f"Disk: a take stays in RAM only: {why}")


def _nest(parts):
    """H3's nested AV latent rebuilt from its parts (never a class named by a file: the folder is hers, the code is ours)."""
    import comfy.nested_tensor
    return comfy.nested_tensor.NestedTensor(tuple(parts))


def _put_take(key, latent, extra=None, disk=False):
    """A take = the sampler's latent on the CPU + what the adapter keeps beside it (H3: the tail for the next scene's relay).
    disk: written in her folder too (its old decode there goes: sampled again under an old key = not it)."""
    lat = {k: _cpu(v) for k, v in latent.items()} if isinstance(latent, dict) else {"samples": _cpu(latent)}
    take = {"latent": lat, **(extra or {})}
    _FRAMES.drop(key)                                            # sampled again under an old key: its old decode is not it
    if disk:
        SD.drop(key)
        _disk_say(SD.put_take(key, take))
        gone_disk = SD.trim(keep={key})
        if gone_disk:
            _say(f"Disk ceiling reached ({SD.settings()['ceiling_gb']:g} GB): {gone_disk} older scene(s) let go from the folder")
    with _LOCK:
        _TAKES.pop(key, None)
        _TAKES[key] = take
        gone = _trim_takes(key)
    if gone:                                                     # PDF, Cache: over the ceiling the oldest go, and she is told
        _say(f"RAM ceiling reached ({_TAKES_MAX} takes / {_TAKES_BYTES // 1024 ** 3} GB): {gone} older take(s) let go, "
             "those scenes will be made again")


def _get_take(key, disk=False):
    """RAM first; disk (D-501): then her folder, the take back in RAM. A take only in RAM is written there (RAM -> Disk switch,
    a folder chosen after the Run: those takes survive the next restart too)."""
    if key is None:
        return None
    with _LOCK:
        t = _TAKES.get(key)
        if t is not None:
            _TAKES.move_to_end(key)
    if not disk:
        return t
    if t is not None:
        if SD.has_take(key):
            SD.touch(key)                                        # used from RAM = used: the ceiling keeps it
        else:
            _disk_say(SD.put_take(key, t))
        return t
    t = SD.get_take(key, nested=_nest)
    if t is not None:
        with _LOCK:
            _TAKES[key] = t
            _trim_takes(key)
    return t


def _room_check(run, n, latent):
    """Audit 06, before her sampler's first scene: every take of this Run stays in RAM until its film (Disk: in her folder).
    More than the RAM free now = stopped here, not after the sampling; over the ceilings = said once (older takes of other
    Runs go first, little stays for the next Run). A later pass weighs its takes before her upscale: at least this. The takes
    in RAM count as free: this Run reuses them or the ceiling lets them go."""
    if _disk(run):
        return
    one = tensor_bytes(_flat(latent, [])) if latent is not None else 0
    need = one * n
    if need > psutil.virtual_memory().available + tensor_bytes(_flat(list(_TAKES.values()), [])):
        raise RuntimeError(f"Scene Bridge: {n} scenes x {one / 1e6:.0f} MB of takes = {need / 1e9:.1f} GB, more than the RAM free "
                           "now. Pick Memory Disk on this Bridge (⚙ a folder): the takes wait there.")
    if n > _TAKES_MAX or need > _TAKES_BYTES:
        _say(f"{n} scenes, {need / 1e9:.1f} GB of takes: over the RAM ceiling ({_TAKES_MAX} takes / {_TAKES_BYTES // 1024 ** 3} GB). "
             "This Run keeps them all until its film, then the oldest go. Memory Disk keeps them in your folder.")


def _trim_takes(key):
    """The RAM's ceilings (count, bytes), the oldest take first, never `key` (just put) nor a take the film of a Run in
    progress still needs (audit 06: 65 scenes had let take 1 go before the film). -> how many went. Under _LOCK."""
    held = set().union(*_HELD.values()) | {key}
    gone = 0
    for k in list(_TAKES):
        if len(_TAKES) <= _TAKES_MAX and (len(_TAKES) <= 1 or tensor_bytes(_flat(list(_TAKES.values()), [])) <= _TAKES_BYTES):
            break
        if k not in held:
            del _TAKES[k]
            gone += 1
    return gone


def _hold(run, key):
    """Audit 06: the Collect's lap keeps this take for its Run's film (a take in her Disk folder comes back from there)."""
    tag = (str(run.get("shown_id")), run.get("t0"))
    on_disk = _disk(run) and SD.has_take(key)
    with _LOCK:
        for t in [t for t in _HELD if t[0] == tag[0] and t != tag]:
            del _HELD[t]                                         # this Bridge's Run before, stopped before its film
        keys = _HELD.setdefault(tag, set())
        if not on_disk:
            keys.add(key)


def _let_go(run):
    """Audit 06: the film is glued (or failed): the ceilings may take this Run's takes again."""
    with _LOCK:
        _HELD.pop((str(run.get("shown_id")), run.get("t0")), None)


def _has_take(key, disk=False):
    """Is it there? A look only (the forecast): the take keeps its place in the RAM's queue (and on disk its date of use)."""
    with _LOCK:
        if key is not None and key in _TAKES:
            return True
    return bool(disk and key is not None and SD.has_take(key))


def _drop_takes(keys):
    with _LOCK:
        for k in keys:
            _TAKES.pop(k, None)
            _CONDS.pop(k, None)


# ---------------------------------------------------------------------------
# D-547 / D-596: the Collect is the end OR a new beginning: its `run` out = the film's plan (each scene's take key, latent and
# words). A Scene Bridge on that `run` = the next pass, scene by scene, through the same loop (no lists on the wires any more).
# ---------------------------------------------------------------------------
_CONDS = OrderedDict()                      # take key -> (positive, negative) of that scene: RAM; with Disk also a .cond file (D-697)
PLAN_TAG = "succy_scene_plan"
COLLECT_TYPES = {"Succy_Scene_Collect"}
# D-596 (rerun wiring, round 2): ONE wire, `run`, first; then the film. Every place that reads a slot asks PASS_OUT by name.
COLLECT_OUT = (("run", "SUCCY_RUN"), ("images", "IMAGE"), ("audio", "AUDIO"), ("fps", "FLOAT"))
PASS_OUT = {n: i for i, (n, _t) in enumerate(COLLECT_OUT)}
IMAGE_READ = "_succy_image_read"            # D-723: stamped on each Collect at her Queue: does any node read its `images`?
VIDEO_ONLY = "_succy_video_only"            # D-725: her Video Only in the pre-Queue window: the film to the player only
STRIP_COND = ("minimax_keyframes",)         # anchors of the OLD size: a later pass reads the scene's words and refs only


def _keep_cond(key, cond, disk=False):
    if key is None or not cond or cond[0] is None:
        return
    with _LOCK:
        _CONDS.pop(key, None)
        _CONDS[key] = cond
        while len(_CONDS) > _TAKES_MAX:
            _CONDS.popitem(last=False)
    if disk and not SD.has_cond(key):
        # D-697: the words beside their take, so a restart does not load the text encoder again for every scene. Written without
        # the keyframe anchors (a later pass strips them anyway); a value the file cannot hold = RAM only, said once.
        why = SD.put_cond(key, tuple(_cond_clean(x) for x in cond))
        if why and why != "no folder" and "cond " + why not in _DISK_SAID:
            _DISK_SAID.add("cond " + why)
            _say(f"Disk: a scene's words are not kept on Disk ({why}): after a restart they are encoded again")


def _cond_get(key, disk=False):
    """D-697: the scene's (positive, negative) of the pass before: RAM, else (Disk) the file beside its take, put back in RAM."""
    if key is None:
        return None
    with _LOCK:
        got = _CONDS.get(key)
    if got is None and disk:
        got = SD.get_cond(key, nested=_nest)
        if got is not None:
            with _LOCK:
                _CONDS[key] = got
                while len(_CONDS) > _TAKES_MAX:
                    _CONDS.popitem(last=False)
    return got


def _cond_clean(cond):
    """A conditioning for a later pass: the same words and references, no keyframe latents of the first size."""
    if not isinstance(cond, list):
        return cond
    return [[c[0], {k: v for k, v in c[1].items() if k not in STRIP_COND}] if isinstance(c, (list, tuple)) and len(c) > 1
            and isinstance(c[1], dict) else c for c in cond]


def _mute_refs(cond, keep_img, keep_audio):
    """D-694: a conditioning without the reference blocks she switched off (kinds image / audio; video blocks are never touched).
    New lists and dicts every time: the pass before's conditioning is shared (_CONDS). An emptied list loses its key, as the core
    only sets it when it has blocks. — Succubus"""
    if not isinstance(cond, list):
        return cond
    drop = (() if keep_img else ("image",)) + (() if keep_audio else ("audio",))
    out = []
    for c in cond:
        if isinstance(c, (list, tuple)) and len(c) > 1 and isinstance(c[1], dict):
            d = dict(c[1])
            if "minimax_refs" in d:
                left = [b for b in d["minimax_refs"] if not (isinstance(b, dict) and b.get("kind") in drop)]
                if left:
                    d["minimax_refs"] = left
                else:
                    del d["minimax_refs"]
            c = [c[0], d]
        out.append(c)
    return out


def _mutes(keep_img, keep_audio, retain, hold_on):
    """What goes in the take key: only a switch that is OFF (all kept = the key of before). Audio refs dropped by Retain are the
    key's `p2.audio` already, so the audio switch counts only when sound is made again. — Succubus"""
    if not hold_on:
        return {}
    return {**({} if keep_img else {"img": 1}), **({} if keep_audio or retain else {"audio": 1})}


def _refs_n(cond, kind):
    return sum(1 for c in (cond or []) if isinstance(c, (list, tuple)) and len(c) > 1 and isinstance(c[1], dict)
               for b in c[1].get("minimax_refs") or [] if isinstance(b, dict) and b.get("kind") == kind)


def _latent_clean(lat):
    """A take's latent for her upscaler / sampler: no noise_mask (the relay's held rows are the first pass's business)."""
    return {k: v for k, v in lat.items() if k != "noise_mask"} if isinstance(lat, dict) else lat


def _cond_wanted(dynprompt):
    """Does anything read a Scene Collect's `run` (a Bridge or an Inspector of the next pass)? No graph = no."""
    ids = _node_ids(dynprompt) if dynprompt is not None else None
    if not ids:
        return False
    kinds = {}
    for nid in ids:
        try:
            kinds[str(nid)] = (dynprompt.get_node(nid) or {}).get("class_type")
        except Exception:
            pass
    for nid in ids:
        try:
            ins = (dynprompt.get_node(nid) or {}).get("inputs") or {}
        except Exception:
            continue
        if any(is_link(v) and kinds.get(str(v[0])) in COLLECT_TYPES and v[1] == PASS_OUT["run"] for v in ins.values()):
            return True
    return False


def stamp_image_read(json_data):
    """D-723 (on_prompt): each Scene Collect gets IMAGE_READ = does a node of this Queue read its `images`. An input key, so it is
    in ComfyUI's cache signature: wiring IMAGE later runs the Collect again, never a cached film it did not make."""
    prompt = json_data.get("prompt") if isinstance(json_data, dict) else None
    if not isinstance(prompt, dict):
        return json_data
    if any(isinstance(n, dict) and n.get("class_type") == DIRECTOR_CLASS for n in prompt.values()):
        from director_inputs import stamp
        stamp(prompt)
    read = _image_readers(prompt)
    for nid, n in prompt.items():
        if isinstance(n, dict) and n.get("class_type") == "Succy_Scene_Collect" and isinstance(n.get("inputs"), dict):
            n["inputs"][IMAGE_READ] = str(nid) in read and not n["inputs"].get(VIDEO_ONLY)
    return json_data


def _image_readers(prompt):
    """The Collects some node of this prompt reads `images` from."""
    return {str(v[0]) for n in prompt.values() if isinstance(n, dict) for v in (n.get("inputs") or {}).values()
            if isinstance(v, list) and len(v) == 2 and v[1] == PASS_OUT["images"]}


def _blocked():
    """D-725: Video Only with a node on IMAGE: ComfyUI skips that node quietly instead of handing it a film never made."""
    try:
        from comfy_execution.graph_utils import ExecutionBlocker
    except ImportError:                     # the tests' stand-ins
        return None
    return ExecutionBlocker(None)


def image_read(prompt, shown):
    """D-723: the stamp of this Collect in her prompt; no stamp (a test, an API prompt that skipped the handler) = read."""
    return ((prompt or {}).get(str(shown)) or {}).get("inputs", {}).get(IMAGE_READ, True) is not False


def workflow_meta(prompt, extra_pnginfo):
    """D-564 (her 18/11): the downloaded film carries the workflow, like ComfyUI's Save Video: {"prompt": json, "workflow": json...}
    (the container's metadata tags). None when ComfyUI handed nothing (metadata disabled by --disable-metadata, or a test)."""
    try:
        from comfy.cli_args import args
        if getattr(args, "disable_metadata", False):
            return None
    except Exception:
        pass
    meta = {}
    if prompt is not None:
        meta["prompt"] = prompt
    for k, v in (extra_pnginfo or {}).items():
        meta[k] = v
    return meta or None


def meta_tag(meta):
    """A short stamp of the metadata: the same takes under another workflow = another file (never a stale workflow in a download)."""
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:12] if meta else ""



_PLAYER_LOCKS = {}
# D-703: the player's film at work per Collect shown id, for the face's patina: {"done", "total", "t0", "stop"} (+ "answer" once
# a ⟳ is over). Plain numbers only; a ⟳'s entry goes when its answer is read, a Run's when its film is written.
_WORK, _RUN_WORK = {}, {}


class RefreshStopped(Exception):
    """D-703: her ✕ on the ⟳ patina: the writer stops, the player keeps the film it had. — Succubus"""


def _work():
    return {"done": 0, "total": 0, "t0": time.time(), "stop": False, "pull_s": 0.0, "write_s": 0.0}


class _Counted:
    """D-703: the player's frames as the writer pulls them, counted for the patina's time left. `poll()` is asked before each
    frame (her ✕ for a ⟳; a Run's own Stop is already in its frames). Stands for the frames like D-702's lazy X2 does."""

    def __init__(self, frames, job, poll=None):
        self.frames, self.job, self.poll = frames, job, poll
        self.shape, self.dtype, self.device = frames.shape, frames.dtype, frames.device
        job["total"] = int(frames.shape[0])

    def __len__(self):
        return int(self.shape[0])

    def __iter__(self):
        t = time.perf_counter()
        for frame in self.frames:
            got = time.perf_counter()
            self.job["pull_s"] += got - t           # D-721: the frame reaching the writer vs the writer's own work
            if self.poll:
                self.poll()
            yield frame
            t = time.perf_counter()
            self.job["write_s"] += t - got
            self.job["done"] += 1


def _stoppable(images):
    """D-698 (A3-004, Astra): the same pixels, asking Stop at every frame the encoder pulls. A 30-scene film is ~100 s of
    encoding (her log 04/12) that no Stop could reach: ComfyUI's save_to and scene_movie both iterate the frames. A third
    party's tensor subclass keeps its own iteration. Only the Collect's own film asks: a ⟳ Refresh writes from a route, beside
    a Run whose Stop it must not take. — Succubus"""
    import torch
    from comfy import model_management
    if type(images) is not getattr(torch, "Tensor", None):      # the tests' stand-in torch has no Tensor
        return images

    class StoppableFrames(torch.Tensor):
        def __iter__(self):
            for frame in self.as_subclass(torch.Tensor):
                model_management.throw_exception_if_processing_interrupted()
                yield frame

    return images.as_subclass(StoppableFrames)


def _player_write(path, images, audio, fps, meta, cuts=None):
    """The player's mp4, written once: a tmp of its own per call (never two writers on one file), then moved in place."""
    if os.path.isfile(path):
        return
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.mp4"
    try:
        if cuts:
            from scene_movie import write
            try:
                write(tmp, images, audio, fps, cuts, meta)
                replace_file(tmp, path)
                return
            except (ValueError, OSError, RuntimeError, AttributeError) as err:
                _say(f"Scene-copy preview: {err}. Encoding the complete preview.")
        from scene_movie import whole
        os.makedirs(os.path.dirname(path), exist_ok=True)
        whole(tmp, images, audio, fps, meta, images.shape)
        replace_file(tmp, path)   # Windows can hold a just-written file a moment (her log 19/11: WinError 32)
    finally:                                # Stop or a failed write: no half mp4 left in temp
        try:
            os.unlink(tmp)
        except OSError:                     # not there, or Windows still holds it: never in place of the Stop
            pass


def still_gallery(images):
    """Keep the strip light. /view and /succy/export share the same full-size, lossless temp file.
    A content key keeps an open lightbox valid across runs, including with Memory Off."""
    import folder_paths
    from _succy_image import _as_pil, jpeg_data

    items = []
    for i in range(len(images)):
        im = _as_pil(images[i:i + 1])
        key = hashlib.sha256(str((im.mode, im.size)).encode())
        key.update(im.tobytes())
        sub = "succy_stills/" + key.hexdigest()[:24]
        name = f"scene_{i + 1:02d}.png"
        folder = os.path.join(folder_paths.get_temp_directory(), sub)
        path = os.path.join(folder, name)
        item = {"t": jpeg_data(im, side=256)}
        try:
            if not os.path.isfile(path):
                os.makedirs(folder, exist_ok=True)
                tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    im.save(tmp, format="PNG", compress_level=1)
                    replace_file(tmp, path)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
            item["file"] = {"filename": name, "subfolder": sub, "type": "temp"}
        except OSError as err:
            # A read-only temp folder must not cost a completed batch or silently downgrade its download.
            import base64
            import io
            _say(f"Scene preview: {err}. Sending {name} inline.")
            buf = io.BytesIO()
            im.save(buf, format="PNG", compress_level=1)
            item["b"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        items.append(item)
    return items


def player_file(images, audio, fps, tag, meta=None, cuts=None):
    """D-547: the film as an mp4 in ComfyUI's TEMP folder (D-511: nothing outside it) for the face's player -> the ui entry, or
    None (no video writer here: said once, the film still goes out). The same tag = the same file: a film from memory is not
    encoded again."""
    try:
        import folder_paths
        name = f"succy_scene_film_{hashlib.sha1(str(tag).encode()).hexdigest()[:16]}.mp4"
        path = os.path.join(folder_paths.get_temp_directory(), name)
        with _PLAYER_LOCKS.setdefault(name, threading.Lock()):   # two ⟳ in a row = one writer per file, the second finds it made
            if cuts:
                _player_write(path, images, audio, fps, meta, cuts)
            else:
                _player_write(path, images, audio, fps, meta)
        n = int(images.shape[0])
        return {"filename": name, "subfolder": "", "type": "temp", "frames": n, "fps": float(fps), "duration": round(n / float(fps), 3)}
    except Exception as e:                  # a player is a convenience: never the reason a film stops
        if isinstance(e, RefreshStopped) or type(e).__name__ == "InterruptProcessingException":
            raise                           # D-703/D-704: her ✕ or ComfyUI's Stop is a stop, not "no video writer here"
        _say(f"player: no film file ({type(e).__name__}: {str(e)[-160:]})")   # the tail: the file name is what tells
        return None


def _latents_print(lats):
    """The same latents = the same stamp (the player's file is not encoded twice): shape and two sums, per scene."""
    out = []
    for x in lats:
        part = []
        for t in _flat(x.get("samples") if isinstance(x, dict) else x, []):   # H3: a nested AV latent = its tensors, each one
            try:
                f = t.float()
                part.append((tuple(t.shape), round(float(f.sum()), 3), round(float(f.abs().sum()), 3)))
            except Exception:
                part.append(("?", id(t)))
        out.append(tuple(part))
    return tuple(out)


def turn_of(ping_pong=False, reverse=False, audio_reverse=True, back_audio="repeat", mute_audio=False):
    """The Collect's turn widgets (INPUT_IS_LIST: each one wrapped) -> film_turn's keywords."""
    b = _one(back_audio)
    return {"ping_pong": bool(_one(ping_pong)), "reverse": bool(_one(reverse)), "audio_reverse": bool(_one(audio_reverse)),
            "back_audio": b if b in BACK_AUDIO else "repeat", "mute_audio": bool(_one(mute_audio))}


def turn_word(turn):
    """'ping pong · reverse · sound reversed' / '' (as glued): the Film line says what the outputs carry."""
    t = turn or {}
    if not (t.get("ping_pong") or t.get("reverse")):
        return "muted" if t.get("mute_audio") else ""
    sound = "sound reversed" if t.get("audio_reverse") else ("way back muted" if t.get("ping_pong") and t.get("back_audio") == "mute"
                                                             else "sound as made")
    return " · ".join([w for w, on in (("ping pong", t.get("ping_pong")), ("reverse", t.get("reverse"))) if on] + ["muted" if t.get("mute_audio") else sound])


def _turn_outputs(images, audio, fps, mute_audio=False, **turn):
    """Run and Refresh share this last step. Keep the glued film and pass latents intact."""
    images, audio = film_turn(images, audio, fps, **turn)
    if mute_audio and audio is not None:
        import torch
        audio = {**audio, "waveform": torch.zeros_like(audio["waveform"])}
    return images, audio


def _finished(images, audio, fps, fin, cuts, attaches, turn):
    """D-687/D-702/D-704: Finish, then the turn -> (images, audio, fps, finish word, (the player's frames, its fps)). A frame
    rate X2..X4 is made only for the player, frame by frame while it is written (her 30 scenes X2 = 86.7 GB at once, 04/12):
    the outputs keep the film at its own fps. The Run never asks for it: it is the ⟳'s (her 05/12, post-production)."""
    if not SF.is_active(fin):
        images, audio = _turn_outputs(images, audio, fps, **turn)
        return images, audio, fps, "Off", (images, fps)
    images = _unpack(images) if str(getattr(images, "dtype", "")) == "torch.uint8" else images   # D-724: Finish works in float
    mult = fin["fps_mult"]
    images, audio, fps, info = SF.apply_finish(images, audio, fps, {**fin, "fps_mult": 1}, scene_cuts=cuts, attaches=attaches)
    turned = turn.get("ping_pong") or turn.get("reverse")    # a turned film has no shots where they were: no cut guard
    images, audio = _turn_outputs(images, audio, fps, **turn)
    if mult == 1:
        return images, audio, fps, info["finish"], (images, fps)
    frames, _cuts, engine = SF.fps_frames(images, None if turned else info["cuts"], mult, fin["fps_engine"],
                                          fin["fps_cut_guard"] and not turned)
    return images, audio, fps, SF.finish_word(fin, used_fps_engine=engine), (frames, fps * mult)


def refresh_film(node_id, turn, job=None):
    """D-580/D-687 the face's ⟳ Refresh without a Run: the film this Collect glued last, finished & turned -> {film, turn, finish, frames, fps, s} or {error}.
    Only the player and ⬇ change; the nodes after the Collect get it at the next Queue (ComfyUI hands outputs on only in a Run)."""
    got = _RAW.get(str(node_id))
    if not got:
        return {"error": "no film in memory for this Collect (Memory Off, ComfyUI restarted, or pushed out): Run once with Memory RAM or Disk"}
    raw_turn = turn or {}
    t = turn_of(**{k: raw_turn.get(k) for k in ("ping_pong", "reverse", "audio_reverse", "back_audio", "mute_audio") if k in raw_turn})
    fin = SF.parse_finish(raw_turn["finish"] if "finish" in raw_turn else (got.get("finish") or {}))
    images, audio = got["film"]
    fin_active = SF.is_active(fin)
    _out, audio, _fps, fin_word, (images, fps) = _finished(images, audio, float(got["fps"]), fin, got.get("cuts") or [],
                                                          got.get("attaches") or [], t)   # only the player changes here
    player_tag = tuple(got["tag"]) + (meta_tag(got["meta"]), turn_word(t))
    if fin_active:
        player_tag = player_tag + ("finish", SF.finish_key(fin))
    if job is not None:                     # D-703: counted for the patina, her ✕ heard at every frame
        def poll():
            if job["stop"]:
                raise RefreshStopped()
        images = _Counted(images, job, poll)
    pf = player_file(images, audio, fps, player_tag, got["meta"])
    if not pf:
        return {"error": "no video writer here: the film could not be written"}
    n_frames = int(images.shape[0])
    return {
        "film": pf,
        "turn": turn_word(t),
        "finish": fin_word,
        "frames": n_frames,
        "fps": float(fps),
        "s": round(n_frames / float(fps), 2) if fps else 0,
    }


def refresh_start(node_id, turn):
    """D-703 (her 05/12: an X4 ⟳ ran past the browser's patience, the patina left, the film never came): ⟳ in the background.
    Answers at once; the face asks refresh_state until the film is there. A ⟳ still at work for this Collect is joined, never
    doubled (a reloaded page finds it again)."""
    job = _WORK.get(node_id)
    if job is None or "answer" in job:
        job = _WORK[node_id] = _work()
        threading.Thread(target=_refresh_job, args=(node_id, turn, job), daemon=True).start()
    return {"working": True}


def _refresh_job(node_id, turn, job):
    try:
        job["answer"] = refresh_film(node_id, turn, job)
    except RefreshStopped:
        job["answer"] = {"error": "stopped: the player keeps the film it had", "stopped": True}
    except Exception as e:                  # a thread's error has no one else to tell
        job["answer"] = {"error": f"{type(e).__name__}: {str(e)[-200:]}"}


def refresh_state(node_id):
    """-> {working, done, total, s, run} while a ⟳ (run: a Run's film) is being written, the ⟳'s answer once, else {idle}."""
    job = _WORK.get(node_id)
    if job is not None and "answer" in job:
        _WORK.pop(node_id, None)
        return job["answer"]
    run = job is None and node_id in _RUN_WORK
    job = job or _RUN_WORK.get(node_id)
    if job is None:
        return {"idle": True}
    return {"working": True, "done": job["done"], "total": job["total"], "s": round(time.time() - job["t0"], 1), "run": run}


def refresh_stop(node_id):
    """Her ✕ on a ⟳ (a Run stops with ComfyUI's own Stop)."""
    job = _WORK.get(node_id)
    if job is not None:
        job["stop"] = True
    return {"stopping": job is not None}


def _say(text):
    """A line she must act on (a ceiling, a hold not reached, a wire missing): always shown."""
    print(f"[Succy Scene] {text}")


def _talk(text):
    """D-699: the scene by scene progress: only with Console talk."""
    say(f"[Succy Scene] {text}")


FACE_EVENT = "succy-scene-run"              # the faces' live line (Succy_Scene_Run.js, through the kit's NodeFeed)
PREVIEW_EVENT = "succy-scene-preview"       # the sampler's steps on the Bridge's face (D-478, _succy_image.face_preview)


def _mem(phase):
    """D-710: what the process holds at each step of the film (Diagnostic lines): what to cut first, measured not guessed."""
    mi, vm = psutil.Process().memory_info(), psutil.virtual_memory()
    gb = lambda b: round(b / 1024 ** 3, 1)
    try:
        swap_gb = gb(psutil.swap_memory().used)
    except Exception:
        swap_gb = None
    trace("SUCCY_MEM " + json.dumps({"phase": phase, "rss_gb": gb(mi.rss), "commit_gb": gb(getattr(mi, "private", mi.vms)),
                                     "free_gb": gb(vm.available), "swap_used_gb": swap_gb,
                                     "takes_gb": gb(tensor_bytes(_flat(list(_TAKES.values()), []))), "words_gb": gb(tensor_bytes(_TEXTS.tensors() + _flat(list(_CONDS.values()), []))),
                                     "decodes_gb": gb(tensor_bytes(_FRAMES.tensors())), "refresh_gb": gb(tensor_bytes(_RAW.tensors()))}))


def _face(node_id, **payload):
    """A line for ONE face (the Bridge's or the Collect's shown id: a clone speaks with its original's id)."""
    if node_id is None:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(FACE_EVENT, {"node_id": str(node_id), **payload})
    except Exception:
        pass


def _pv(node_id, **payload):
    """A word for the preview box of ONE face (D-480: packing true / false around the Bridge's prepare)."""
    if node_id is None:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(PREVIEW_EVENT, {"node_id": str(node_id), **payload})
    except Exception:
        pass


def _ranges(nums):
    """[1, 2, 3, 5] -> '1-3, 5': what she reads, not a list."""
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


def redo_line(made, done=False):
    """The Collect's 'what it redoes': ['sampled', 'from memory', ...] -> 'redoes 1, 3 · 2 from memory'."""
    redo = [i + 1 for i, m in enumerate(made) if m == "sampled"]
    kept = [i + 1 for i, m in enumerate(made) if m != "sampled"]
    parts = ([("redid " if done else "redoes ") + _ranges(redo)] if redo else []) + ([_ranges(kept) + " from memory"] if kept else [])
    return " · ".join(parts) or "nothing yet"


def scene_seed(wire, k, base_seed):
    """D-470 (hers): the seed of scene k = its Scene's own Seed field, else base_seed + k. -> (seed, own?)."""
    chain = wire.get("scenes") if isinstance(wire, dict) else None
    sc = chain[k] if isinstance(chain, list) and k < len(chain) and isinstance(chain[k], dict) else {}
    own = sc.get("seed")
    if isinstance(own, int) and not isinstance(own, bool) and own >= 0:
        return own, True
    return int(base_seed) + k, False


def _seed_wired(dynprompt, bridge_id):
    """Is the Bridge's `seed` output read by anything? Unknown (no graph) = yes: a redo too many, never one too few."""
    ids = _node_ids(dynprompt) if dynprompt is not None else None
    if not ids:
        return True
    for nid in ids:
        try:
            ins = (dynprompt.get_node(nid) or {}).get("inputs") or {}
        except Exception:
            return True
        if any(is_link(v) and str(v[0]) == str(bridge_id) and v[1] == OUT["seed"] for v in ins.values()):
            return True
    return False


def _adapter_name(scenes):
    prof = scenes.get("profile") if isinstance(scenes, dict) else None
    mod = prof.get("module") if isinstance(prof, dict) else None
    return ADAPTERS.get(mod, "adapter_image")


def _adapter(name):
    return importlib.import_module(name if name in ADAPTERS.values() or name == "adapter_image" else "adapter_image")


def tunes_catalog(profile_or_adapter=None):
    """Return validated Director, Bridge & Collect tunes grouped by adapter module name (or for one requested profile/adapter)."""
    if profile_or_adapter is not None:
        key = ADAPTERS.get(profile_or_adapter, profile_or_adapter)
        names = [key if key in ADAPTERS.values() or key == "adapter_image" else "adapter_image"]
    else:
        names = sorted(set(ADAPTERS.values()) | {"adapter_image"})
    out = {}
    for mod_name in names:
        ad = _adapter(mod_name)
        out[mod_name] = {
            "name": ad.NAME,
            "has_audio": bool(getattr(ad, "HAS_AUDIO", False)),
            "director": ST.catalog(ad, "director"),
            "bridge": ST.catalog(ad, "bridge"),
            "collect": ST.catalog(ad, "collect"),
        }
    return out


def _merge_tunes(project, node_tunes="{}"):
    """Merge Director-level project['tunes'] with optional per-node overrides (local wins)."""
    merged = ST.parse((project or {}).get("tunes") if isinstance(project, dict) else {})
    local = ST.parse(node_tunes)
    if local:
        merged = {**merged, **local}
    return merged


def _need_negative(dynprompt, bridge_id):
    """Does anything read the Bridge's `negative` with a cfg other than 1? Only cfg 1 skips it (comfy.samplers.sampling_function,
    math.isclose): H3 then skips a second conditioning (its refs encoded again). cfg 0.5 reads it (audit 02). A cfg we cannot
    read (wired) = yes: slower, never wrong."""
    try:
        ids = list(dynprompt.all_node_ids())
    except Exception:
        return True
    for nid in ids:
        try:
            ins = (dynprompt.get_node(nid) or {}).get("inputs") or {}
        except Exception:
            continue
        if any(is_link(v) and str(v[0]) == str(bridge_id) and v[1] == OUT["negative"] for v in ins.values()):
            cfg = ins.get("cfg")
            if is_link(cfg) or not isinstance(cfg, (int, float)) or not math.isclose(float(cfg), 1.0):
                return True
    return False


# ---------------------------------------------------------------------------
# The print of the graph that makes a take (everything feeding the Collect except the Director side and the loop's own state)
# ---------------------------------------------------------------------------

# run (D-596, was `scenes`): each take carries its own prompt; state: the lap, not a setting; memory: where takes live, not what they are
# base_seed: what reaches the sampler is the scene's seed, in the key by itself (D-470: a Scene's own seed redoes only that scene)
# preview / preview_mode: what she watches, never what the take is (D-478: Show / Hide redoes no scene)
_SKIP_ON_BRIDGE = ("run", "state", "memory", "base_seed", "preview", "preview_mode",
                  "pass_audio", "tunes", "keep_img_refs", "keep_audio_refs", "edit_aspect")     # D-628/D-671/D-694: only active overrides enter the take key


def _run_family(graph, nid):
    """Follow the run wire for forecasts, where the executed adapter is not available. D-752: None = the Director takes its family
    from a wire, only the Run knows it (caps_of reads that as video: nothing is left out)."""
    seen = set()
    while nid not in seen:
        seen.add(nid)
        node = _node(graph, nid)
        inputs = node.get("inputs") or {}
        if node.get("class_type") == DIRECTOR_CLASS:
            return None if is_link(inputs.get("family")) else ST.parse(inputs.get("options")).get("family", "")
        link = inputs.get("run")
        if not is_link(link):
            break
        nid = link[0]
    return ""


def _still(ad):
    return not getattr(ad, "CAPS", {}).get("time", True)


def _image_graph(graph, nid):
    from h3_plan import caps_of
    return not caps_of(_run_family(graph, nid))["time"]


def _run_rows(dynprompt, collect_id, bridge_id, run):
    scenes = run.get("scenes") or []
    match = bool(scenes and (scenes[0].get("canvas") or {}).get("match"))
    return _print_rows(dynprompt, collect_id, bridge_id, run.get("adapter"), match=match)


def _print_rows(dynprompt, collect_id, bridge_id, adapter=None, match=False):
    """Sorted (class, settings, how it is wired) of every ancestor of the Collect, without ids: the original graph and its clones
    give the same print. A node reached only through the Bridge's `run` is the Director's business: left out."""
    if dynprompt is None:
        return []
    # D-597: a Bridge after a Collect reads neither its hidden size / frames nor clip / vae (the pass before's): not in its print
    skip = _SKIP_ON_BRIDGE + (_HIDDEN_LATER if _after_a_collect(dynprompt, (_node(dynprompt, bridge_id).get("inputs") or {}).get("run"))
                              else ())
    still = _still(_adapter(adapter)) if adapter else _image_graph(dynprompt, bridge_id)
    if match:
        # The effective canvas is in the H3 recipe, including a manual fallback on probe failure.
        skip += ("width", "height", "multiple_of")
    if still:
        skip += ("audio_vae", "frames")
    return _rows_up(dynprompt, collect_id, lambda nid, k: (nid == bridge_id and k in skip) or
                    (nid == collect_id and k in _COLLECT_OWN), through=_passes_through, wiring=True)


# the last row of a take's print: the whole graph above the Collect as one digest, each wire with its input name and its output
# slot, never an id. Two PrimitiveInt swapped between the Bridge's width and her sampler's seed = another print (audit 01)
WIRING = "wiring:"


def _node_rows(rows):
    return {r for r in rows or () if not r.startswith(WIRING)}


def _words_clip(dynprompt, bridge_id):
    """Audit 15: the print of the clip wired by hand on a later Bridge (its loader and what feeds it), else None. Out of the
    Bridge's own print (_HIDDEN_LATER): it is in the take key only for a scene whose new words it encodes."""
    link = (_node(dynprompt, bridge_id).get("inputs") or {}).get("clip")
    if not is_link(link):
        return None
    return _digest(_rows_up(dynprompt, link[0], lambda nid, k: False, through=_passes_through, wiring=True) + [str(link[1])])


_HIDDEN_LATER = ("clip", "vae", "audio_vae", "width", "height", "megapixels", "scale_by", "multiple_of", "frames")


# D-583: the Collect's own settings shape only the FILM, never a take: flipping Ping pong must not redo a scene (⟳'s light Queue)
# D-701: ✨ Finish too (it only works on the glued film): her X2 switched off had made all 30 scenes again
_COLLECT_OWN = ("ping_pong", "reverse", "audio_reverse", "back_audio", "tunes", "finish", "mute_audio", IMAGE_READ, VIDEO_ONLY)   # D-723/725


def _passes_through(ct):
    """A node that only hands its input on (a Reroute, the pack's Clean VRAM: SUCCY_PASSES_NONE) is no part of what a take is made
    of: taking it out of the graph must not redo the scenes (her 15/11: Clean VRAM removed = 4 scenes redone)."""
    if ct == "Reroute":
        return True
    try:
        import nodes
        return getattr((getattr(nodes, "NODE_CLASS_MAPPINGS", None) or {}).get(ct), "SUCCY_PASSES_NONE", False) is True
    except Exception:
        return False


def _same_number(v):
    """1.0 -> 1 (inside dicts and lists too). ComfyUI's validation turns a FLOAT widget's 1 into 1.0 in the prompt it RUNS, the
    frontend sends 1: the print before the Run (D-482) and the one at the Run must read the same number the same way (her
    `Succy_LLM_Request: ` maybe, 14/11)."""
    if isinstance(v, float) and v.is_integer() and abs(v) < 2 ** 53:
        return int(v)
    if isinstance(v, dict):
        return {k: _same_number(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_same_number(x) for x in v]
    return v


def _rows_up(dynprompt, start_id, skip, tidy=None, through=None, wiring=False):
    """The print of start_id and everything above it; skip(node id, input name) = that input is neither read nor followed;
    tidy(class, input name, value) = the value as the print keeps it (the Director side drops what only the face reads);
    through(class) = that node only passes its input on: no row, the wire goes to what feeds it; wiring = a last WIRING row,
    the digest of the whole graph from start_id.
    A wire says the parent's class, not which parent: when a node reads two DIFFERENT nodes of one class (W and H from two
    primitives), each of those wires also says what is above it, so swapping them is another print."""
    def skip_pass(link):
        for _ in range(64):                       # a chain of pass-through nodes (a Reroute behind a Clean VRAM...)
            try:
                node = dynprompt.get_node(link[0]) or {}
            except Exception:
                return link
            if not (through and through(node.get("class_type", "?"))):
                return link
            ups = [v for _k, v in sorted((node.get("inputs") or {}).items()) if is_link(v)]
            if len(ups) != 1:
                return link
            link = ups[0]
        return link

    found, stack = {}, [start_id]        # id -> (class, values, wires, {input: (parent id, where the walk goes on)})
    while stack:
        nid = stack.pop()
        if nid in found:
            continue
        try:
            node = dynprompt.get_node(nid) or {}
        except Exception:
            node = {}
        ct = node.get("class_type", "?")
        vals, wires, ups = {}, {}, {}
        for k, v in sorted((node.get("inputs") or {}).items()):
            if skip(nid, k):
                continue
            if is_link(v):
                v = skip_pass(v)
                try:
                    parent = (dynprompt.get_node(v[0]) or {}).get("class_type", "?")
                except Exception:
                    parent = "?"
                wires[k] = [parent, v[1]]                     # the wire as it always read (the keys of her kept takes)
                up = v
                for _ in range(64):                           # D-624: a Bridge's `model` = its `model` input as it came: the
                    try:                                      # walk goes on from there, never into that Bridge and its Director
                        un = dynprompt.get_node(up[0]) or {}
                    except Exception:
                        break
                    if un.get("class_type") not in BRIDGE_TYPES or up[1] != OUT["model"] or not is_link((un.get("inputs") or {}).get("model")):
                        break
                    up = skip_pass(un["inputs"]["model"])
                ups[k] = (v[0], up[0])
                stack.append(up[0])
            else:
                vals[k] = _same_number(tidy(ct, k, v) if tidy else v)
        found[nid] = (ct, vals, wires, ups)

    marks = {}

    def mark(nid):                      # everything above one node, without ids
        if nid not in marks:
            ct, vals, wires, ups = found[nid]
            marks[nid] = _digest([json.dumps([ct, vals, wires, {k: mark(u) for k, (_p, u) in ups.items()}],
                                             sort_keys=True, default=str)])
        return marks[nid]

    rows = []
    for ct, vals, wires, ups in found.values():
        alike = {}
        for k in ups:
            alike.setdefault(wires[k][0], []).append(k)
        told = dict(wires)              # only the doubtful wires change: every other key of her kept takes stays
        for keys in alike.values():
            if len({ups[k][0] for k in keys}) > 1 and len({mark(ups[k][1]) for k in keys}) > 1:
                told.update({k: [*wires[k], mark(ups[k][1])] for k in keys})
        rows.append(json.dumps([ct, vals, told], sort_keys=True, default=str))
    return sorted(rows) + ([WIRING + mark(start_id)] if wiring else [])


# ---------------------------------------------------------------------------
# The Director side, scene by scene (D-482): what each scene's PROMPT is made of, so a forecast before the Run knows which
# prompts stay as the last Run wrote them. Never the prompts themselves: those need the writer, and the forecast calls no one.
# ---------------------------------------------------------------------------

DIRECTOR_CLASS, SCENE_CLASS = "Succy_Director", "Succy_Scene"
INSPECTOR_CLASS = "Succy_Scene_Inspector"            # D-587: between the Director and the Bridge, the last word on each scene


def _inspector_edits(raw, family=""):
    """The Inspector's packed edits -> {n: digest} of the scenes it changes (only those: an edit on scene 2 is scene 2's)."""
    try:
        import director_inspect as I
    except Exception:
        return {}
    return {n: _digest([json.dumps({k: v for k, v in e.items() if k != "node"}, sort_keys=True)])
            for n, e in I.edits_of(I.edits_for(raw, family)).items() if I.touched(e)}
# scenes: the scenes before have their own print (D-496 A: was `prev`); scene_seed: the sampler's, never the writer's (D-470)
_SKIP_ON_SCENE = ("scenes", "scene_seed")


# what a packed `options` holds for the FACE only, never for the writer: a drawer folded or open (Scene, Character, D-471)
_FACE_ONLY = ("fold",)
# D-601: a Scene's ⇄ Ping pong shapes only the FILM (the glue) and the next scene's join, never its own take: out of its print;
# the scene joined after it keys on it through `prev_turn` (_take_key)
_TAKE_BLIND = ("ping_pong",)


def _tidy_director(ct, k, v):
    """A packed options string without what only the face reads; the Director's 🔒 text only while 🔒 is on (kept_of)."""
    if not (isinstance(v, str) and v[:1] == "{"):
        return v
    try:
        o = json.loads(v)
    except Exception:
        return v
    if not isinstance(o, dict):
        return v
    o = {x: y for x, y in o.items() if x not in _FACE_ONLY and not (ct == SCENE_CLASS and x in _TAKE_BLIND)}
    if ct == DIRECTOR_CLASS:
        for field in ("out_lock", "out_text"):
            if isinstance(o.get(field), dict):
                o[field] = o[field].get(o.get("family") or "MiniMax H3")
    if ct == DIRECTOR_CLASS and o.get("out_lock") is not True:
        o.pop("out_text", None)
    return o


def _what_changed(old_rows, new_rows):
    """'Succy_Subject: options.images_text, name' — which node, which setting, in her words (at most 3)."""
    old_rows, new_rows = old_rows or [], new_rows or []
    gone, new = [r for r in old_rows if r not in new_rows], [r for r in new_rows if r not in old_rows]
    out = []
    for r in new:
        try:
            ct, vals, wires = json.loads(r)
        except Exception:
            continue
        twin = None
        for g in gone:
            try:
                gc, gv, gw = json.loads(g)
            except Exception:
                continue
            if gc == ct:
                twin = (gv, gw)
                break
        if twin is None:
            out.append(f"{ct} (new)")
            continue
        keys = []
        for x in sorted(set(vals) | set(twin[0])):
            a, b = twin[0].get(x), vals.get(x)
            if a == b:
                continue
            if isinstance(a, dict) and isinstance(b, dict):
                keys += [f"{x}.{y}" for y in sorted(set(a) | set(b)) if a.get(y) != b.get(y)]
            else:
                keys.append(x)
        if twin[1] != wires:
            keys.append("wires")
        if not keys:
            keys.append("same values written another way")
        out.append(f"{ct}: " + ", ".join(keys[:4]))
    if len(gone) > len(new):
        out.append(f"{len(gone) - len(new)} node(s) gone")
    return "; ".join(out[:3]) or "?"


def _digest(rows):
    return hashlib.sha1("\n".join(rows).encode("utf-8")).hexdigest()[:16]


def _node(dynprompt, nid):
    try:
        return dynprompt.get_node(nid) or {}
    except Exception:
        return {}


def _edit_mask(scene):
    """The last plan tells Next Run which controls could not have changed this take."""
    eff = (scene.get("plan") or {}).get("effective") or {}
    if eff.get("edit_id"):
        return {"id": eff["edit_id"], "sound": eff.get("edit_sound", False)}


def _edit_options(options, mask, n):
    if not isinstance(options, dict):
        return options
    inactive = {"first_items", "last_items", "fit", "speech_fit"}
    if mask["sound"]:
        inactive.update(("audio_items", "audio_on", "audio_text", "start"))
    result = {k: v for k, v in options.items() if k not in inactive}
    for key in ("refs_items", "cast", "cast_hold"):
        if not isinstance(result.get(key), list):
            continue
        rows = []
        for row in result[key]:
            if isinstance(row, dict) and "intent" in row:
                if key == "refs_items":
                    edit = row.get("kind") == "clip" and mask["id"] == f"scene{n}_refs_clip{row.get('n')}_1"
                else:
                    edit = row.get("clip_role") == "edit"
                if edit:
                    row = {k: v for k, v in row.items() if k != "intent"}
            rows.append(row)
        result[key] = rows
    return result


def director_print(dynprompt, bridge_id, edit_masks=None):
    """-> {common, scenes: [one print per Scene, in film order], seeds: [int | None (auto) | "wire"], sources: [LLM / Text]},
    or None when the Bridge's `run` does not come from a Succy Director fed by Scenes or Stacks."""
    if dynprompt is None:
        return None
    link = (_node(dynprompt, bridge_id).get("inputs") or {}).get("run")
    if not is_link(link):
        return None
    did = link[0]
    d = _node(dynprompt, did)
    insp = {}
    if d.get("class_type") == INSPECTOR_CLASS:     # D-587: Director -> Scene Inspector -> Bridge: look through it
        up = (d.get("inputs") or {}).get("run")
        if not is_link(up):
            return None
        insp = _inspector_edits((d.get("inputs") or {}).get("edits"), _run_family(dynprompt, bridge_id))
        did = up[0]
        d = _node(dynprompt, did)
    if d.get("class_type") != DIRECTOR_CLASS:
        return None
    still = _image_graph(dynprompt, did)

    def inactive(nid, key):
        if not still:
            return False
        from director_inputs import inactive_input
        return inactive_input(_node(dynprompt, nid).get("class_type"), key)

    def tidy(ct, key, value):
        out = _tidy_director(ct, key, value)
        if still and key == "options" and isinstance(out, dict):
            from director_inputs import visual_options
            return visual_options(ct, out)
        if ct == SCENE_CLASS and key == "options" and isinstance(out, dict) and out.get("refs_items"):
            # A saved Image Edit has no effect on a video forecast.
            out["refs_items"] = [{k: v for k, v in r.items() if k != "image_role"} if isinstance(r, dict) else r
                                 for r in out["refs_items"]]
        return out

    common_rows = _rows_up(dynprompt, did, lambda nid, k: (nid == did and k == "scenes") or inactive(nid, k), tidy)
    common = _digest(common_rows)
    chain, seen, todo = [], set(), [(d.get("inputs") or {}).get("scenes")]
    while todo:
        cur = todo.pop()
        if not is_link(cur):
            continue
        sid = cur[0]
        if sid in seen:
            return None
        seen.add(sid)
        s = _node(dynprompt, sid)
        inputs = s.get("inputs") or {}
        if s.get("class_type") == "Succy_Scene_Stack":
            from director_cast import resolve_stack_entries
            from director_scene import MAX_STACK_SLOTS
            slots = [f"scene_{i}" for i in range(1, MAX_STACK_SLOTS + 1)]
            present = [k for k in slots if is_link(inputs.get(k))]
            entries = resolve_stack_entries(slots, inputs.get("stack"), present)
            todo.extend(inputs[e["slot"]] for e in entries if e["on"])
        elif s.get("class_type") == SCENE_CLASS:
            chain.append(sid)
            todo.append(inputs.get("scenes"))
        else:
            return None
    chain.reverse()
    out = {"common": common, "common_rows": common_rows, "scenes": [], "scene_rows": [], "seeds": [], "sources": [], "turns": []}
    out["insp"] = []
    for k, sid in enumerate(chain):
        ins = _node(dynprompt, sid).get("inputs") or {}
        mask = None if still else (edit_masks or {}).get(k)
        skip = _SKIP_ON_SCENE
        if mask:
            skip += ("duration", "first_frame", "last_frame", "fit") + (("audio",) if mask["sound"] else ())

        def scene_value(ct, key, value):
            out = tidy(ct, key, value)
            return _edit_options(out, mask, k + 1) if mask and ct == SCENE_CLASS and key == "options" else out

        srows = _rows_up(dynprompt, sid, lambda nid, key: (nid == sid and key in skip) or inactive(nid, key), scene_value)
        out["insp"].append(insp.get(k + 1, ""))
        out["scenes"].append(_digest(srows))
        out["scene_rows"].append(srows)
        v = ins.get("scene_seed", -1)
        out["seeds"].append("wire" if is_link(v) else (int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None))
        out["sources"].append(str(ins.get("prompt_source", "LLM")))
        out["turns"].append(0 if still else _ping_pong_of(ins.get("options")))
        d = ins.get("duration", 5.0)
        out.setdefault("durations", []).append(float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else 5.0)
        out.setdefault("attaches", []).append("New shot" if still else str(ins.get("attach", "")))
    if not chain:                       # no Scene wired: the Director's story IS scene 1, its print is the common one
        out.update(scenes=[""], scene_rows=[[]], seeds=[None], sources=["LLM"], insp=[insp.get(1, "")], turns=[False], durations=[5.0])
    return out


def _joined_turn(speed, attach):
    """D-601: adapter_h3._joined_turn (the same rule, the forecast's side): Last frame = 1 at any speed, + sound = the speed."""
    if not speed or attach == "New shot":
        return 0
    return int(speed) if attach == "Last frame + sound" else 1


def _ping_pong_of(raw):
    """D-601: a Scene's packed options -> its ⇄ Ping pong: 0 off, 1..3 the way back's speed (director_scene.options_of)."""
    try:
        o = json.loads(raw) if isinstance(raw, str) else (raw if isinstance(raw, dict) else {})
        v = o.get("ping_pong") if isinstance(o, dict) else 0
        return 1 if v is True else max(0, min(3, int(v or 0)))
    except Exception:
        return 0


def _ext_neg(scene, need_negative):
    plan = scene.get("plan") or {}
    neg = (plan.get("values") or {}).get("negative") or ""
    return neg if need_negative and neg and float(plan.get("cfg") or 1.0) <= 1.0 else None


def _take_key(run, rows):
    return hashlib.sha1(json.dumps(_key_parts(run, rows), sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _attach_of(run):
    """The Attach of the run's scene: the Bridge's runs carry the scene list, the forecasts' (and _LAST's) say it outright."""
    sc, k = run.get("scenes") or [], run.get("index")
    return run.get("attach") or (sc[k].get("attach") if isinstance(k, int) and 0 <= k < len(sc) else None)


def _key_parts(run, rows):
    """What a take's key is made of (D-698: kept beside a Disk take as its recipe, see _why)."""
    try:                                # D-539: a render switch that changes the take is part of its key (no stale "from memory")
        import h3_render as _R
        sw = bool(_R.RELAY_AUDIO_WITH_OWN_VOICE)
    except Exception:
        sw = None
    try:                                # D-553: the carried sound's length changes a Last frame + sound take; in its key only
        import h3_plan as _P             # there and when ON (D-714: relay / Last frame keys stay what they were)
        plus = bool(run.get("prev_key")) and _attach_of(run) == "Last frame + sound"
        snd = {"snd_cut": True} if (_P.SOUND_TAIL_MATCH_CUT and plus) else {}
        if _P.PLUS_SOUND_ON_RELAY_TAIL and plus:    # D-715: held on the relay's video tail, in the key only when on
            snd["snd_tail"] = True
    except Exception:
        snd = {}
    if run.get("prev_turn"):            # D-601: the scene before plays ping pong: this one starts on its FIRST frame (in the key only when on)
        snd = {**snd, "prev_turn": int(run["prev_turn"])}
    if run.get("p2"):                   # D-627: a later pass's held head (the take before in THIS pass) / Retain: in the key only when on
        snd = {**snd, "p2": run["p2"]}
    if run.get("mute"):                 # D-694: reference blocks switched off on a later Bridge (in the key only when on)
        snd = {**snd, "mute": run["mute"]}
    if run.get("ext_neg") is not None:  # a negative only the external sampler reads (project CFG 1): in the key only then
        snd = {**snd, "ext_neg": run["ext_neg"]}
    if run.get("tunes"):                # D-671: non-default Bridge tunes for this model (empty = backward-compatible key)
        snd = {**snd, "tunes": run["tunes"]}
    if run.get("words_clip"):           # audit 15: the clip on a later Bridge that encoded her new words (in the key only then)
        snd = {**snd, "words_clip": run["words_clip"]}
    return {**snd, "sw": sw, "prompt": run["prompt"], "scene": run.get("content"), "k": run["index"], "prev": run.get("prev_key"),
            "seed": run.get("seed"), "graph": "\n".join(rows)}


def _keep_recipe(key, run, rows):
    """D-698: a take made on Disk leaves what it was made of beside it. After a restart the RAM record (_LAST) is gone: her
    04/12 evening, pass 1 made again in full with its takes on the disk and nobody could say why. Now _why reads this."""
    SD.put_recipe(key, {"shown": str(run.get("shown_id")), "k": run["index"], "parts": _key_parts(run, rows)})


def _last_on_disk(run):
    """The record of _LAST rebuilt from the newest recipe of this Bridge's scene on Disk, or None."""
    rec = SD.last_recipe(str(run.get("shown_id")), run["index"])
    if rec is None:
        return None
    p = rec["parts"]
    return {"prompt": p.get("prompt"), "content": p.get("scene"), "prev": p.get("prev"), "seed": p.get("seed"),
            "rows": p["graph"].split("\n") if p.get("graph") else [], "prev_turn": int(p.get("prev_turn") or 0),
            "p2": p.get("p2"), "mute": p.get("mute"), "tunes": p.get("tunes"), "words_clip": p.get("words_clip"),
            "code": [p.get("sw"), bool(p.get("snd_cut"))]}


_TIMES = {}                                 # (Bridge shown id, scene) -> seconds of this Run: prepare (Bridge), sample (her sampler)
_LAST = OrderedDict()                       # (Bridge shown id, scene) -> what its last take was made of: to say WHY a scene is redone


def _why(run, rows):
    """Why scene k was sampled again, in her words: first time / its prompt / the scene before / which node's settings."""
    last = _LAST.get((str(run.get("shown_id")), run["index"]))
    on_disk = last is None and _disk(run)
    if on_disk:                         # D-698: after a restart, the newest recipe of this scene on Disk says what it was made of
        last = _last_on_disk(run)
        if last is None:
            return "no take of this scene on Disk (first Run here, or takes made before D-698 carry no recipe)"
        # the recipe went through JSON (tuples -> lists, int keys -> strings): what is compared to it goes through JSON too
        run = {**run, **json.loads(json.dumps({x: run.get(x) for x in ("prompt", "content", "prev_key", "seed", "p2", "mute", "tunes",
                                                                       "words_clip")}))}
    if last is None:                    # never in silence after a restart (PDF, Cache): RAM takes do not survive one
        return "not in memory yet (first Run, or ComfyUI restarted: RAM takes do not survive it)"
    why = []
    if (last.get("tunes") or {}) != (run.get("tunes") or {}):
        why.append("its Bridge tunes changed")
    if "code" in last:
        now = _key_parts(run, rows)
        if last["code"] != [now.get("sw"), bool(now.get("snd_cut"))]:
            why.append("a render switch of the pack changed (an update of the pack)")
    if last.get("words_clip") != run.get("words_clip"):
        why.append("the clip wired on this Bridge for its new words changed")
    if last["prompt"] != run["prompt"]:
        why.append("its prompt changed")
    elif last.get("content") != run.get("content"):
        why.append("the scene changed (media, duration or join)")
    if last.get("seed") != run.get("seed"):
        why.append(f"its seed changed ({last.get('seed')} -> {run.get('seed')})")
    if int(last.get("prev_turn") or 0) != int(run.get("prev_turn") or 0):
        why.append("the ping pong of the scene before changed (this one starts on its " + ("first" if run.get("prev_turn") else "last") + " frame)")
    lp, rp = last.get("p2") or {}, run.get("p2") or {}
    if lp.get("chain") != rp.get("chain") and (lp.get("chain") or rp.get("chain")):
        why.append("the scene it continues was redone in this pass" if lp.get("chain") and rp.get("chain")
                   else "its head is now held on the scene before (D-627)" if rp.get("chain") else "its head is no longer held")
    if lp.get("audio") != rp.get("audio"):
        why.append("its sound is now the pass before's (Retain audio)" if rp.get("audio") else "its sound is made again (Re-sample audio)")
    if (last.get("mute") or {}) != (run.get("mute") or {}):
        why.append("its reference switches changed (img / audio refs)")
    if last["prev"] != run.get("prev_key"):
        why.append("its take of the pass before changed" if _pass_no(run) > 1 else "the scene before was redone")
    gone, new = sorted(_node_rows(last["rows"]) - _node_rows(rows)), sorted(_node_rows(rows) - _node_rows(last["rows"]))
    if not gone and not new and set(last["rows"]) != set(rows):
        why.append("the same nodes, wired another way")
    seeded = _seed_only(gone, new)
    if seeded:                          # SPEC 13/11 n.3: a randomize seed on her sampler = nothing ever from memory, say so
        why.append(f"the seed of {seeded} changed (randomize?): wire the Bridge's `seed` output to it, scenes stay in memory")
        new = []
    for r in new[:2]:
        why.append("changed: " + r[:160])
    if gone and not new:
        why.append(f"{len(gone)} node(s) left the graph")
    if on_disk:
        return "Disk, after a restart: " + ("; ".join(why) or "the same recipe, its take left the Disk (ceiling trim, or emptied)")
    return "; ".join(why) or "the take was not in memory (Off, or pushed out)"


_SEEDS = ("seed", "noise_seed")


def _seed_only(gone, new):
    """The class whose ONLY change is a seed value (one row gone, one new, same class and wires), else ''."""
    if len(gone) != 1 or len(new) != 1:
        return ""
    try:
        (ca, va, wa), (cb, vb, wb) = json.loads(gone[0]), json.loads(new[0])
    except Exception:
        return ""
    diff = {k for k in set(va) | set(vb) if va.get(k) != vb.get(k)}
    return cb if (ca == cb and wa == wb and diff and diff <= set(_SEEDS)) else ""


def _remember(run, rows, dsig=None):
    """What scene k's take was made of (the why of a redo) + the Director side's prints (D-482: the forecast before the Run)."""
    k = run["index"]
    sc = (run.get("scenes") or [{}])[k] if k < len(run.get("scenes") or []) else {}
    own = dsig["scenes"][k] if dsig and k < len(dsig["scenes"]) else None
    _LAST[(str(run.get("shown_id")), k)] = {"prompt": run["prompt"], "content": run.get("content"),
                                           "canvas": sc.get("canvas"), "edit_time": _edit_frames(sc.get("time")),
                                           "edit_mask": _edit_mask(sc),
                                           "prev": run.get("prev_key"), "rows": rows, "seed": run.get("seed"),
                                           "prev_turn": int(run.get("prev_turn") or 0),
                                           "mute": run.get("mute"), "tunes": run.get("tunes"), "words_clip": run.get("words_clip"),
                                           "p2": run.get("p2"), "p2_src": run.get("p2_src"), "hold_on": bool(run.get("hold_on")), "locked": bool(run.get("locked")),
                                           "chained": bool(sc.get("chained")) and k > 0, "attach": sc.get("attach"),
                                           "common": dsig["common"] if dsig else None, "own": own,
                                           "insp": dsig["insp"][k] if dsig and k < len(dsig.get("insp") or []) else "",
                                           "common_rows": dsig["common_rows"] if dsig else None,
                                           "own_rows": dsig["scene_rows"][k] if dsig and k < len(dsig["scene_rows"]) else None}
    while len(_LAST) > 256:
        _LAST.popitem(last=False)


def film_report(run, takes, made, images, fps):
    """The Collect's face after the film: what it redid, the memory (RAM · 4 scenes · 120 MB) and the film (768×512 · 121 frames)."""
    n = len(made)
    nbytes = tensor_bytes(_flat(list(takes), []))
    mb = nbytes / 1e6
    mem = run.get("memory") or "RAM"
    kept = mem in ("RAM", "Disk")
    try:
        frames, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    except Exception:
        frames, h, w = 0, 0, 0
    return {"line": "done · " + redo_line(made, done=True), "made": list(made),
            "memory": {"mode": mem, "scenes": n if kept else 0, "mb": round(mb, 1) if kept else 0, "bytes": nbytes,
                       "mb_scene": round(mb / n, 1) if n else 0, **({"disk": _disk_report()} if mem == "Disk" else {})},
            "film": {"w": w, "h": h, "frames": frames, "fps": fps, "s": round(frames / fps, 2) if fps else 0}}


def _disk_report():
    """The disk on the Collect's face: never the folder's path (the report is saved in the workflow, and a workflow travels)."""
    st = SD.stats()
    return {k: st[k] for k in ("ready", "scenes", "gb", "ceiling_gb")}


def film_size(width, height, megapixels=0.0, scale_by=1.0, multiple_of=1):
    """The film's size, her rule of the Load (22/10): width x height make the shape, megapixels (0 = off) take that shape to its
    size, scale multiplies each side, then each side goes to the nearest multiple (D-472, the Resolution's Multiple of; never
    under one multiple). The family snaps it after (H3: down to a multiple of 32)."""
    w, h = max(1, int(width)), max(1, int(height))
    if megapixels and float(megapixels) > 0:
        from _succy_image import mp_size
        w, h = mp_size(w, h, float(megapixels))
    s = float(scale_by or 1.0)
    w, h = max(8, int(round(w * s))), max(8, int(round(h * s)))
    m = max(1, int(multiple_of or 1))
    return max(m, int(round(w / m)) * m), max(m, int(round(h / m)) * m)


def _is_run(run):
    return isinstance(run, dict) and run.get("_succy") == RUN_TAG


# ---------------------------------------------------------------------------
# The Bridge that does not encode a scene already in memory (D-468)
# ---------------------------------------------------------------------------
# A scene whose take is in memory never reaches her sampler (the Collect's lazy latent): encoding it again was 15-30 s of Qwen /
# CLIP for nothing (her Run, D-462: 31.6 s on scene 1). So the Bridge reads the take key the Collect will read and, when the take
# is there, hands on NO conditioning / latent ("hollow"). ComfyUI then keeps that hollow output in ITS cache: a later Run where the
# Bridge's inputs are the same but the key is not (her sampler's steps, a take let go) would give her sampler nothing. That case
# never reaches the sampler: the Collect sees a hollow run without its take and clones the body for the SAME scene with a Bridge
# told to be full (`state.full`: a new signature, so ComfyUI runs it). One clone, one encode, only when it is really needed.

_HOLLOW_SLOTS = (OUT["positive"], OUT["negative"], OUT["latent"])     # what a hollow Bridge leaves empty (run / model / seed stay)


def _node_ids(dynprompt):
    try:
        return list(dynprompt.all_node_ids())
    except Exception:
        return None


def _collect_of(dynprompt, bridge_id, ids):
    """The ONE Scene Collect fed by this Bridge's `run`, else None (two, none: the Bridge stays full)."""
    found = []
    for nid in ids:
        try:
            node = dynprompt.get_node(nid) or {}
        except Exception:
            continue
        v = (node.get("inputs") or {}).get("run")
        if is_link(v) and str(v[0]) == str(bridge_id) and v[1] == OUT["run"]:
            found.append(nid)
    return found[0] if len(found) == 1 else None


def _only_the_collect_reads(dynprompt, bridge_id, collect_id, ids, why=None):
    """True when nothing that will RUN reads positive / negative / latent: walking down from those three outputs, no output node
    (a Preview of the sampler, a Save) is met before the Collect, whose latent is lazy. A class ComfyUI does not know = no: a
    None never goes into a node that runs. why (a list) gets the reason of a False, in her words (D-482: her 58 s)."""
    why = why if why is not None else []
    try:
        import nodes
        known = getattr(nodes, "NODE_CLASS_MAPPINGS", None) or {}
    except Exception:
        why.append("ComfyUI's node list not readable")
        return False
    kids = {}
    for nid in ids:
        try:
            ins = (dynprompt.get_node(nid) or {}).get("inputs") or {}
        except Exception:
            return False
        for v in ins.values():
            if is_link(v):
                kids.setdefault(str(v[0]), []).append((v[1], nid))
    # (node, reached straight from the Bridge or through nodes that hand a None on untouched?) — D-482, her Run 14/11: the pack's
    # own Clean VRAM between the Bridge and her sampler is an output node, yet it only passes its input on (SUCCY_PASSES_NONE):
    # it may get the hollow None and give it on. Behind her sampler it may not: it would make the sampler run on that None.
    stack = [(n, True) for slot, n in kids.get(str(bridge_id), []) if slot in _HOLLOW_SLOTS]
    seen = set()
    while stack:
        nid, clear = stack.pop()
        if (nid, clear) in seen or str(nid) == str(collect_id):
            continue
        seen.add((nid, clear))
        try:
            ct = (dynprompt.get_node(nid) or {}).get("class_type")
        except Exception:
            return False
        cls = known.get(ct)
        if cls is None:
            why.append(f"{ct} (#{nid}) reads the Bridge's conditioning / latent and ComfyUI does not know its class")
            return False
        passes = getattr(cls, "SUCCY_PASSES_NONE", False) is True
        if getattr(cls, "OUTPUT_NODE", False) is True and not (passes and clear):
            why.append(f"{ct} (#{nid}) is an output node reading the Bridge's conditioning / latent (or your sampler's): it would run"
                       + (": put it after the Scene Collect" if passes else ""))
            return False
        stack.extend((n, passes and clear) for _slot, n in kids.get(str(nid), []))
    return True


def _hollow_key(run, dynprompt, bridge_id, why=None):
    """The key of this scene's take when the Bridge may stay hollow (RAM, one Collect, nobody else reads it), else None (and
    the reason in `why`, when a list is given)."""
    why = why if why is not None else []
    if not _keeps(run) or dynprompt is None:
        return None
    ids = _node_ids(dynprompt)
    if not ids:
        why.append("the graph's node list is not readable")
        return None
    cid = _collect_of(dynprompt, bridge_id, ids)
    if cid is None:
        why.append("not exactly one Scene Collect on `run`")
        return None
    if not _only_the_collect_reads(dynprompt, bridge_id, cid, ids, why):
        if _get_take(_take_key(run, _run_rows(dynprompt, cid, bridge_id, run)), _disk(run)) is None:
            why.clear()                 # not in memory anyway: encoding was needed, nothing to say
        return None
    return _take_key(run, _run_rows(dynprompt, cid, bridge_id, run))


def _to_make(run, sc_list, k, scenes, base_seed, wired, dynprompt, bridge_id):
    """The scenes this Run will really make from scene k on (k included), read like each clone's Collect will read them: the
    same print, the same seeds, the chain of keys. Memory Off, or a Bridge that may not stay hollow = every scene from k.
    A wrong guess costs time only: a scene missed here encodes its words at its turn (TextKept)."""
    every = list(range(k, len(sc_list)))
    if not _keeps(run) or dynprompt is None:
        return every
    ids = _node_ids(dynprompt)
    cid = _collect_of(dynprompt, bridge_id, ids) if ids else None
    if cid is None or not _only_the_collect_reads(dynprompt, bridge_id, cid, ids):
        return every
    rows = _run_rows(dynprompt, cid, bridge_id, run)
    need_negative = _need_negative(dynprompt, bridge_id)
    out, prev = [k], _take_key(run, rows)
    for j in range(k + 1, len(sc_list)):
        seed, _own = scene_seed(scenes, j, base_seed)
        rj = {"prompt": sc_list[j]["prompt"], "content": sc_list[j].get("key"), "index": j,
              "prev_key": prev if sc_list[j]["chained"] else None, "seed": seed if wired else None,
              "prev_turn": int(sc_list[j].get("prev_turn") or 0), "attach": sc_list[j].get("attach"),
              "ext_neg": _ext_neg(sc_list[j], need_negative)}
        prev = _take_key(rj, rows)
        if not _has_take(prev, _disk(run)):
            out.append(j)
    return out


def _words_first(ad, run, ctx, todo_of, encoding=None):
    """D-496 B, once per Run, at the first Bridge that encodes: the words of every scene to make (todo_of() -> their scene dicts),
    one text encoder load, then the TE leaves the VRAM (the video model stays).
    -> {"te_s", "ahead": [n], "later": [(n, why)], "encoded"} or None (not now)."""
    if not hasattr(ad, "texts_ahead") or ctx.get("clip") is None:
        return None
    tag = (str(run.get("shown_id")), run.get("t0"))
    if tag in _AHEAD:
        return None
    _AHEAD[tag] = True
    while len(_AHEAD) > 16:
        _AHEAD.popitem(last=False)
    t0 = time.time()
    rep = ad.texts_ahead(todo_of(), ctx, _TEXTS, encoding)
    rep["te_s"] = round(time.time() - t0, 1)
    if rep["encoded"]:
        unload_only(getattr(ctx["clip"], "patcher", None))
    later = "; ".join(f"scene {n} at its turn ({why})" for n, why in rep["later"])
    _talk(f"text encoder: the words of scene(s) {_ranges(rep['ahead']) or '-'} ready in {rep['te_s']} s "
         f"({rep['encoded']} encoded, the rest already kept), then let go" + (f" · {later}" if later else ""))
    return rep


# ---------------------------------------------------------------------------
# D-595 (SPEC_SCENE_INSPECTOR sez. 13 ter): the rerun = a second Bridge after a Collect. The SAME lap and memory as pass 1
# (Bridge -> her upscale -> her sampler -> Collect, lazy + expand): a scene whose pass-1 take, seed and words did not change is
# taken from memory, her sampler sleeps. Its take key = the key of its pass-1 take (`prev_key`: a scene redone in pass 1 is
# redone here) + its seed + its words + the print of the nodes between this Bridge and its Collect. No join in pass 2: the first
# frame, the guides and the relay's tail belong to pass 1 (stripped: STRIP_COND / _latent_clean), so an upscale in between holds.
# ---------------------------------------------------------------------------


def _pass_no(run):
    return int(run.get("pass") or 1) if isinstance(run, dict) else 1


HOLD_EXACT = 1e-3              # held rows come back as they went in (KSampler puts them back); over this = not held
_HOLD_MISS = {}                # Bridge shown id -> {scene numbers whose take in memory was NOT held}: the Collect's last line says it


def _hold_said(run, ad, latent, k, n):
    """D-627: after her sampler, were the held rows held? One SUCCY_HOLD line; a miss said loud (the model wire of her sampler
    does not come from this pass's Bridge, or a node between changed the latent): never a silent seam."""
    hold = run.get("hold")
    if not hold or not hasattr(ad, "later_check"):
        return
    try:
        got = ad.later_check(latent, hold.get("tail"), hold.get("audio"))
    except Exception as e:
        _say(f"pass {_pass_no(run)} · {k + 1}/{n} · the held rows could not be checked ({type(e).__name__}: {e})")
        return
    trace("SUCCY_HOLD " + json.dumps({"pass": _pass_no(run), "scene": k + 1, **{x: round(v, 5) for x, v in got.items()}}))
    miss = [x for x, v in got.items() if v > HOLD_EXACT]
    gone = _HOLD_MISS.setdefault(str(run.get("shown_id")), set())
    (gone.add if miss else gone.discard)(k + 1)
    while len(_HOLD_MISS) > 64:
        _HOLD_MISS.pop(next(iter(_HOLD_MISS)))
    if miss:
        what = " and ".join({"head": "its head (the scene before's tail)", "audio": "its sound (Retain audio)"}[x] for x in miss)
        _say(f"pass {_pass_no(run)} · {k + 1}/{n} · ⚠ {what} NOT held: wire your sampler's model from this pass's Scene Bridge "
             "(a LoRA between is fine)")


def _first_key(plan, k):
    """The key of scene k's take in the pass before (the Collect's own)."""
    keys = plan.get("keys")
    return keys[k] if isinstance(keys, list) and k < len(keys) else None


def _kept_words(plan, j, disk):
    """D-697: scene j's (positive, negative) kept by the pass before (RAM, else Disk), or (None, None). Audit 02: the negative
    is None when no sampler read it there."""
    conds = plan.get("conds") or []
    pair = conds[j] if j < len(conds) and conds[j] else (None, None)
    if pair[0] is None:
        pair = _cond_get(_first_key(plan, j), disk) or (None, None)
    return pair


def _later_todo(plan, k, disk, need_negative=False):
    """D-697: the scenes of a later pass, from scene k on, whose words must be encoded: her new words (Inspector), or none kept by
    the pass before (RAM, then Disk), or a negative her sampler reads now and the pass before never encoded (audit 02). Hollow
    scenes later on are encoded too (their take is not looked up here): the text encoder is loaded for scene k anyway, a few
    more encodes cost less than a second load."""
    todo = []
    for j in range(k, len(plan["scenes"])):
        words = str(((plan.get("edits") or {}).get(str(j + 1)) or {}).get("prompt") or "")
        pos, neg = (None, None) if words.strip() else _kept_words(plan, j, disk)
        if pos is not None and (neg is not None or not need_negative):
            continue
        todo.append(dict(plan["scenes"][j], prompt=words if words.strip() else plan["scenes"][j]["prompt"], attach="New shot"))
    return todo


def _check_bridge(ad, model, vae, graph, bid):
    ad.check_model(model)
    if not _still(ad):
        return
    import adapter_h3
    target = adapter_h3.model_config(model).get("pdd_steps")
    if getattr(vae, "not_video", None) is False:
        _say(f"{ad.NAME}: a video VAE is wired. Check that it supports single stills.")
    if not target:
        return
    # Only follow the current pass. A patch or an upscale may separate the scheduler
    # from the Bridge. Never execute an upstream node to produce a diagnostic.
    ids = _node_ids(graph) or ()
    collect = _collect_of(graph, bid, ids)
    body = graph_body(graph, bid, collect) if collect is not None else None
    for nid in ids:
        inputs = _node(graph, nid).get("inputs") or {}
        steps = inputs.get("steps")
        if steps is None or nid in (bid, collect):
            continue
        if body is not None:
            if nid not in body:
                continue
        elif not any(is_link(v) and str(v[0]) == str(bid) and v[1] in (OUT["model"], OUT["latent"], OUT["positive"])
                     for v in inputs.values()):
            continue
        if is_link(steps):
            source = _node(graph, steps[0])
            if source.get("class_type") == "PrimitiveInt":
                steps = (source.get("inputs") or {}).get("value")
        if type(steps) is int and steps != target:
            _say(f"{ad.NAME}: steps={steps}, pdd_steps={target}. The checkpoint's distilled grid uses {target} steps. "
                 "Continuing with your sampler settings.")


def _bridge_pass(model, clip, width, height, frames, base_seed, memory, preview, preview_mode, plan, st, unique_id, dynprompt,
                 pass_audio=PASS_AUDIO[0], tunes="{}", keep_img_refs=True, keep_audio_refs=True):
    """Scene k of a later pass -> (run, model, positive, negative, latent, seed): the latent of its take before (cleaned), its
    words (cleaned, or written again when an Inspector between gave it a new prompt), its seed (the Inspector's, else
    base_seed + k), the lap's state as in pass 1. In memory = hollow, like pass 1."""
    sc_list = list(plan.get("scenes") or [])
    lats = list(plan.get("latents") or [])
    if not sc_list or len(lats) != len(sc_list):
        raise RuntimeError("Scene Bridge: the Scene Collect's `run` carries no scenes (or not one latent per scene). Wire the "
                           "`run` of the Collect that ends the pass before.")
    k = int(st.get("index", 0))
    if not 0 <= k < len(sc_list):
        raise RuntimeError(f"Scene Bridge: scene {k + 1} asked, there are {len(sc_list)}.")
    # audit 16: every scene as this pass makes it, her Inspector's words in it. The Collect after hands these on, so the next
    # pass and its Inspector read the words of the take, not the pass before's
    edits = plan.get("edits") or {}
    for j, sc in enumerate(sc_list):
        said = str((edits.get(str(j + 1)) or {}).get("prompt") or "")
        if said.strip():
            sc_list[j] = dict(sc, prompt=said)
    name = plan.get("adapter") or "adapter_image"
    ad = _adapter(name)
    if _still(ad):
        plan = {**plan, "audio_vae": None}
        frames, pass_audio, keep_audio_refs = 1, PASS_AUDIO[0], True
    scene, p, n = sc_list[k], int(plan.get("pass") or 1) + 1, len(sc_list)
    # D-597 (rerun wiring, round 3): size and clip are the pass before's (Bridge 2's face hides them; D-623: memory is its own); a clip still wired
    # by hand (an old workflow) goes on to the next pass and encodes her new words (audit 15: its branch is then in the take key)
    own_clip = clip
    clip = clip if clip is not None else plan.get("clip")
    size = plan.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        width, height = int(size[0]), int(size[1])
    # D-623 (her 21/11: "the second pass must let me choose RAM / Disk / Off on ITS Bridge"): this Bridge's own Memory decides
    # its takes (the Collect after it stores them as `run` says); the pass before's only for a value that is not one
    memory = memory if memory in MEMORY else (plan.get("memory") or "RAM")
    if k == 0:
        _check_bridge(ad, model, plan.get("vae"), dynprompt, unique_id)
        if memory == "Disk" and not SD.ready():
            _say("Disk: choose a folder first (⚙ on the Bridge) · works as RAM until then")
    edit = edits.get(str(k + 1)) or {}
    own = edit.get("seed")
    own = own if isinstance(own, int) and not isinstance(own, bool) and own >= 0 else None
    seed = own if own is not None else int(base_seed) + k
    wired_seed = _seed_wired(dynprompt, unique_id)
    words = str(edit.get("prompt") or "")
    prompt = words if words.strip() else scene["prompt"]
    tunes_src = _merge_tunes(plan.get("project"), tunes)
    btunes = ST.resolve(ad, tunes_src, scope="bridge")
    btunes_ov = ST.overrides(ad, tunes_src, scope="bridge")
    need_negative = _need_negative(dynprompt, unique_id)
    run = {
        "_succy": RUN_TAG, "pass": p, "index": k, "total": n, "prompt": prompt, "content": {"pass": p, "scene": scene.get("key")},
        "ext_neg": _ext_neg(scene, need_negative),
        "source": "pass", "adapter": name, "scenes": sc_list, "project": plan.get("project"),
        "writer": plan.get("writer"), "profile": plan.get("profile"),      # her 20/11: on to a pass after this one
        "vae": plan.get("vae"), "audio_vae": plan.get("audio_vae"), "memory": memory, "fps": plan.get("fps") or ad.fps(),
        "clip": clip, "size": [int(width), int(height)],
        "bridge_id": unique_id, "shown_id": display_id(dynprompt, unique_id),
        "keys": list(st.get("keys") or []), "made": list(st.get("made") or []), "depth": int(st.get("depth") or 0),
        "prev_key": _first_key(plan, k), "state_prev": st.get("prev_key"), "t0": st.get("t0") or time.time(),
        "seed": seed if wired_seed else None,
        **({"tunes": btunes_ov} if btunes_ov else {}),
    }
    # D-627 (her 21/11): the family that can (H3) holds a Latent relay scene's head on the take before made in THIS pass, and with
    # Retain audio the pass before's sound; her graph stays as it is (written at her sampler's start, after her upscale)
    hold_on = bool(getattr(ad, "LATER_HOLD", False))
    locked = bool(((scene.get("plan") or {}).get("soundtrack") or {}).get("lock"))   # 🎤: its sound is the song, in every pass
    retain = hold_on and (locked or (pass_audio == PASS_AUDIO[1] and not words.strip()))
    src = ad.later_source(scene, k) if hold_on else None
    p2 = {}
    if src is not None:
        now = list(st.get("keys") or [])
        p2["chain"] = now[src] if src < len(now) else None
    if retain:
        p2["audio"] = "retain"
    if p2:
        run["p2"] = p2
    mute = _mutes(keep_img_refs, keep_audio_refs, retain, hold_on or _still(ad))       # D-694: only what is OFF (the key of before when all is kept)
    if mute:
        run["mute"] = mute
    run.update(p2_src=src, hold_on=hold_on, locked=locked)
    hold_txt = (f" · head held on scene {src + 1}" if src is not None else "") + (" · sound of pass " + str(p - 1) if retain else "")
    if pass_audio == PASS_AUDIO[1] and not retain:
        hold_txt += (" · Retain audio: MiniMax H3 only, ignored" if not hold_on else " · new words: its sound is made again")
    tag = f"pass {p} · {k + 1}/{n}"
    seed_txt = (f" · seed {seed}" + (" (Inspector)" if own is not None else "")) if wired_seed else (
        " · ⚠ the Inspector's seed does nothing: the `seed` output is not wired" if own is not None else "")
    face = {"p": p, "k": k + 1, "n": n, "family": ad.NAME, "w": int(width), "h": int(height)}
    # D-697: the words the pass before made (after a restart: on Disk, by its take's key)
    pos, neg = (None, None) if words.strip() else _kept_words(plan, k, _disk(run))
    # her new words, or the pass before kept none (a restart), or her sampler reads a negative never encoded (audit 02): encoded
    encode = bool(words.strip()) or pos is None or (need_negative and neg is None)
    # audit 15: her new words go through the clip wired on this Bridge, and its branch is in the take key; words encoded again
    # as they were go through the pass before's clip, the one that made them
    te_clip = own_clip if own_clip is not None and (words.strip() or plan.get("clip") is None) else plan.get("clip")
    words_clip = _words_clip(dynprompt, unique_id) if own_clip is not None and words.strip() else None
    if words_clip:
        run["words_clip"] = words_clip
    if encode and te_clip is None:
        raise RuntimeError(f"Scene Bridge: scene {k + 1} needs its words encoded and the pass before carries no clip: run the "
                           "pass before again (or wire a clip on this Bridge).")
    keep_img, keep_audio = bool(keep_img_refs), bool(keep_audio_refs) and not retain

    def muted(c):                                           # D-694: after _cond_clean, positive and negative; one line when something went
        pair = tuple(_mute_refs(_cond_clean(x), keep_img, keep_audio) for x in c)
        gone = [(_refs_n(c[0], kd) - _refs_n(pair[0], kd), w) for kd, w in (("image", "images"), ("audio", "audio"))]
        gone = [f"{n} {w}" + (" (Retain audio)" if retain and w == "audio" else "") for n, w in gone if n]
        if gone:
            _talk(f"{tag} · refs muted: {', '.join(gone)}")
        return pair
    kept = None if encode else muted((pos, neg))
    if k == 0:
        _room_check(run, n, lats[0])
    why_full = []
    key = None if st.get("full") else _hollow_key(run, dynprompt, unique_id, why_full)
    # D-690: after a restart any later pass encodes lazily only for scenes it actually samples
    if key is not None and _get_take(key, _disk(run)) is not None:
        run["hollow"] = key
        if kept is not None:
            run["cond"] = kept
        _TIMES[(str(run["shown_id"]), k)] = {"prepare_s": 0, "sample_s": 0, "not_encoded": True, "t_ready": time.time()}
        _talk(f"{tag} · scene in memory ({ad.NAME})")
        _face(run["shown_id"], line=f"scene in memory{seed_txt}", tone="ok", **face)
        if hold_on:                                         # nothing sampled: only a hold brought along on the model wire goes
            model = ad.later_hold(model, None, False)[0]
        return (run, model, None, None, None, seed)
    latent = _latent_clean(lats[k]) if lats[k] is not None else None
    if latent is None:
        raise RuntimeError(f"Scene Bridge: scene {k + 1} has no latent from the pass before (its take left the memory). Run again.")
    tp = time.time()
    if encode:                                              # no join in a later pass: the scene as a New shot, its anchors stripped
        ctx = {"clip": te_clip, "vae": plan.get("vae"), "audio_vae": plan.get("audio_vae"), "width": width, "height": height,
               "frames": frames, "prev": None, "project": plan.get("project"), "need_negative": need_negative,
               "seed": seed if wired_seed else "unwired (your sampler's own)", "prev_made": None, "tunes": btunes,
               "mute_images": not keep_img}                  # D-697: muted pictures are read by the text encoder, never VAE-encoded
        # D-697: every scene to encode, ONE text encoder load
        _words_first(ad, run, ctx, lambda: _later_todo(plan, k, _disk(run), need_negative))
        te = ad.kept_clip(te_clip, _TEXTS) if hasattr(ad, "kept_clip") else None
        if te is not None:
            ctx["clip"] = te
        pos, neg, _empty = ad.prepare(dict(scene, prompt=prompt, attach="New shot"), ctx)
        if te is not None and te.encoded:                   # words the TE could only see now: it came back, it goes again
            unload_only(getattr(te_clip, "patcher", None))
        kept = muted((pos, neg if need_negative else None))
    prep_s = round(time.time() - tp, 1)
    _TIMES[(str(run["shown_id"]), k)] = {"prepare_s": prep_s, "sample_s": 0, "t_ready": time.time()}
    how = f"its new words encoded in {prep_s} s" if encode else "the pass before's latent and words"
    if hold_on:
        tail = None
        ctx = {"vae": plan.get("vae"), "audio_vae": plan.get("audio_vae"), "project": plan.get("project")}
        if src is not None:
            took = _get_take(p2.get("chain"), _disk(run)) if p2.get("chain") else None
            if took is None:
                raise RuntimeError(f"Scene Bridge: scene {k + 1} continues scene {src + 1} of this pass, whose take is not in memory. Run again.")
            tail = ad.later_head(scene, took, ctx)      # D-711: a relay's tail, or a Last frame's picture made in THIS pass
            if not retain:                              # D-713: + sound hears the scene before as made in THIS pass
                kept = ad.later_sound(scene, took, ctx, kept, latent)
            if tail is None:
                raise RuntimeError(f"Scene Bridge: scene {src + 1} is too short to hand on a latent tail (it needs 22 frames). "
                                   f"Pick Last frame on scene {k + 1}.")
        window = None if retain else ad.window_of(scene, ctx)     # her effects stay where they sound, the rest made again
        model, hnote = ad.later_hold(model, tail, retain, say=lambda t: _say(f"{tag} · {t}"), window=window)
        if hnote:
            hold_txt += f" · {hnote}"
        run["hold"] = {"tail": tail, "audio": ad.audio_of(latent) if retain else None}
    how += hold_txt
    _talk(f"{tag} · {how}")
    note = ""
    if preview:
        from _succy_image import face_preview
        model, note = face_preview(model, run["shown_id"], PREVIEW_EVENT, label=f"pass {p} · scene {k + 1}/{n}",
                                   fps=run["fps"], mode=preview_mode, since=run["t0"])
    _face(run["shown_id"], line=f"{how}{seed_txt}" + (f" · {note}" if note else ""), tone="warn" if note else "info", **face)
    run["cond"] = kept
    # a sampler at cfg 1 never reads its negative, but a wired None would stop it: the positive goes there (audit 02)
    return (run, model, kept[0], kept[0] if kept[1] is None else kept[1], latent, seed)


# ---------------------------------------------------------------------------
# Succy Scene Bridge
# ---------------------------------------------------------------------------

class Succy_Scene_Bridge:
    """Prepares ONE scene for her sampler: conditioning (with the join to the scene before), empty latent, the model as it came,
    the pair wire, a seed per scene."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # D-596 (rerun wiring, round 2): ONE wire, first. The Director's `run` (or an Inspector after it) = pass 1; a Scene
                # Collect's `run` (or an Inspector after it) = the next pass, each scene's latent and words from the pass before.
                "run": ("SUCCY_RUN", {"tooltip": "From the Director (or a Scene Inspector after it): the scenes, their final prompts, their family. From a Scene Collect's `run` (or an Inspector after it): the next pass, each scene's latent and words from the pass before."}),
                "model": ("MODEL",),
                "width": ("INT", {"default": 768, "min": 64, "max": 8192, "step": 8,
                                  "tooltip": "The film's size (H3: down to a multiple of 32). Here, not on the Director: changing it rewrites no prompt."}),
                "height": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 8}),
                "frames": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Image-model families only: pictures per scene. H3 counts its frames from each Scene's duration."}),
                # NOT called `seed`: the frontend hangs its randomize control on any widget named seed, the base changed every Run
                # and every take with it (her test, 13/11). The `seed` OUTPUT is this + the scene number.
                "base_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                      "tooltip": "The `seed` output is this + the scene number, unless that Scene has its own Seed. Wire it to your sampler. Change it = every scene without its own Seed redone."}),
                "memory": (list(MEMORY), {"default": "RAM",
                                                    "tooltip": "RAM: the scenes made stay while ComfyUI is open (change a prompt: only that scene and the ones joined to it are made again); every Run decodes the film again; closing ComfyUI = back to zero.\nDisk: the same, plus each scene and its decoded film in YOUR folder (⚙): faster, still there after a restart, ~140 MB per 5 s at 768x512. No folder chosen = works as RAM.\nOff: no memory, every Run makes every scene."}),
                # D-471 (her rule of the Load): width x height make the shape, megapixels (0 = off) its size, scale the last word
                "megapixels": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.01,
                                         "tooltip": "Megapixels, same proportions as width x height (0 = off: width x height as they are)."}),
                "scale_by": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 8.0, "step": 0.01, "tooltip": "Then times this, on each side."}),
                # D-472 (her wish): the Resolution's Multiple of, last word on the size (H3 still goes down to 32 after)
                "multiple_of": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Each side goes to the nearest multiple of this (1 = as it is)."}),
                # D-478 (her wish): the sampler's steps on the Bridge's face. Not in the take key: Show / Hide redoes nothing
                "preview": ("BOOLEAN", {"default": True,
                                        "tooltip": "Show: your sampler's steps show on this Bridge (its own preview stays quiet). Hide: the model goes on as it came, the native preview is back."}),
                "preview_mode": (["Sharp", "Fast"], {"default": "Sharp",
                                                     "tooltip": "Sharp: ComfyUI's own previewer (TAESD if you have it), else Fast. Fast: the latent's colours, every frame of a video, always."}),
                # D-627 (her 21/11): after a Scene Collect, MiniMax H3 only. Last in `required`: the workflows saved before keep their places
                "pass_audio": (list(PASS_AUDIO), {"default": PASS_AUDIO[0],
                                                  "tooltip": "After a Scene Collect (MiniMax H3): Re-sample audio regenerates H3 sound. Retain audio holds the previous H3 sound. Both keep video_audio and Collect restores the Edit ♪ original (use a low denoise: the mouth must stay where the sound is; a scene to make again = Re-sample). Not faster: the sound is a small part of the work. Either way a Latent relay or Last frame scene starts held on the scene before as made in THIS pass (clean joins)."}),
            },
            "optional": {
                # D-597 (rerun wiring, round 3): optional so a Bridge of a later pass can do without them (its face hides them: the
                # pass before's clip / vae ride on the Collect's `run`). Pass 1 without them = a clear error, not ComfyUI's.
                "clip": ("CLIP", {"tooltip": "The text encoder. Pass 1: needed. After a Scene Collect: the pass before's (hidden)."}),
                "vae": ("VAE", {"tooltip": "The VAE. Pass 1: needed. After a Scene Collect: the pass before's (hidden)."}),
                "audio_vae": ("VAE", {"lazy": True, "tooltip": "MiniMax H3: its audio VAE (the sound is in the same latent)."}),
                "tunes": ("STRING", {"default": "{}", "tooltip": "Model-specific generation & relay switches (JSON, filtered by the model selected in Director). Leave '{}' for defaults."}),
                # D-694: after a Scene Collect (MiniMax H3), last: the workflows saved before keep their places
                "keep_img_refs": ("BOOLEAN", {"default": True, "tooltip": "After a Scene Collect (MiniMax H3): keep the pass before's image references in this pass. Off = they are dropped from the conditioning (this scene is made again)."}),
                "keep_audio_refs": ("BOOLEAN", {"default": True, "tooltip": "After a Scene Collect (MiniMax H3): keep standalone audio references. Retain audio drops them. Audio paired with video (video_audio) stays."}),
                "edit_aspect": ("STRING", {"default": "auto", "tooltip": "Match Edit or an explicit manual film format."}),
                "state": ("SUCCY_SCENE_STATE", {"tooltip": "The loop's own lap (the Collect writes it). Leave it unwired."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
        }

    RETURN_TYPES = tuple(t for _n, t in BRIDGE_OUT)
    RETURN_NAMES = tuple(n for n, _t in BRIDGE_OUT)
    FUNCTION = "bridge"
    SUCCY_CACHE = "none"           # ComfyUI's own cache: same inputs = same scene; the clones carry their lap in `state`
    CATEGORY = "Succy Pack"

    def check_lazy_status(self, run=None, **kw):
        if "audio_vae" not in kw or kw["audio_vae"] is not None or _is_plan(run):
            return []
        return [] if _still(_adapter(_adapter_name(run))) else ["audio_vae"]

    def bridge(self, run=None, model=None, clip=None, vae=None, width=768, height=512, frames=4, base_seed=0, memory="RAM",
               megapixels=0.0, scale_by=1.0, multiple_of=8, preview=True, preview_mode="Sharp", pass_audio=PASS_AUDIO[0],
               audio_vae=None, state=None, unique_id=None, dynprompt=None, tunes="{}", keep_img_refs=True, keep_audio_refs=True, edit_aspect="auto"):
        scenes = run                    # D-596: the wire is `run` now; inside, what it carries is still the film's scenes
        width, height = film_size(width, height, megapixels, scale_by, multiple_of)
        if _is_run(scenes):             # one scene's run, from another Bridge: the loop's own wire, never the film's
            raise RuntimeError("Scene Bridge: `run` comes from a Scene Bridge. Wire the Director's `run` (pass 1) or a Scene "
                               "Collect's `run` (the next pass).")
        if _is_plan(scenes):            # D-595: a Collect's `run` = pass 2 (same lap, same memory, A's latent instead of an empty one)
            return _bridge_pass(model, clip, width, height, frames, base_seed, memory, preview, preview_mode, scenes,
                                state if isinstance(state, dict) else {}, unique_id, dynprompt, pass_audio, tunes, keep_img_refs, keep_audio_refs)
        name = _adapter_name(scenes)
        ad = _adapter(name)
        if scenes is None:          # D-470 (hers): test_scenes retired; the scenes come from the Director, said
            raise RuntimeError("Scene Bridge: nothing on `run`. Wire the Director's `run` output.")
        if _still(ad):
            audio_vae, frames = None, 1
            width, height = (max(32, d // 32 * 32) for d in (width, height))
        if name in ("adapter_h3", "adapter_h3_image"):
            budget = {"manual": {"w": max(32, width // 32 * 32), "h": max(32, height // 32 * 32)},
                      "megapixels": megapixels, "scale_by": scale_by, "measured": True,
                      "override": edit_aspect in ("custom", "preset")}
            sc_list = ad.scenes(scenes, canvas=budget)
        else:
            sc_list = ad.scenes(scenes)
        if not sc_list:
            raise RuntimeError("Scene Bridge: no scenes. Wire the Director's `run` output.")
        missing = [nm for nm, v in (("clip", clip), ("vae", vae)) if v is None]
        if missing:                     # D-597: optional for the later passes, needed here
            raise RuntimeError(f"Scene Bridge: wire {' and '.join(missing)} (pass 1 encodes the words and the Collect decodes the "
                               "film with them; a Bridge after a Scene Collect takes the pass before's).")
        st = state if isinstance(state, dict) else {}
        k = int(st.get("index", 0))
        if not 0 <= k < len(sc_list):
            raise RuntimeError(f"Scene Bridge: scene {k + 1} asked, there are {len(sc_list)}.")
        scene = sc_list[k]
        canvas = scene.get("canvas")
        canvas_warn = ""
        if canvas:
            width, height = canvas["size"]["w"], canvas["size"]["h"]
            canvas_warn = " · ".join(x["text"] for x in canvas["notes"])
            if k == 0 and canvas_warn:
                _say(canvas_warn.replace("→", "->").replace("×", "x"))
        if k == 0:
            _check_bridge(ad, model, vae, dynprompt, unique_id)
            if memory == "Disk" and not SD.ready():
                _say("Disk: choose a folder first (⚙ on the Bridge) · works as RAM until then")
        before = st.get("prev_key")                              # the take of scene k-1 (the Collect just kept it)
        project = scenes.get("project") if isinstance(scenes, dict) else None
        seed, own_seed = scene_seed(scenes, k, base_seed)
        wired_seed = _seed_wired(dynprompt, unique_id)
        tunes_src = _merge_tunes(project, tunes)
        btunes = ST.resolve(ad, tunes_src, scope="bridge")
        btunes_ov = ST.overrides(ad, tunes_src, scope="bridge")
        need_negative = _need_negative(dynprompt, unique_id)
        run = {
            "_succy": RUN_TAG, "index": k, "total": len(sc_list), "prompt": scene["prompt"], "content": scene.get("key"),
            "ext_neg": _ext_neg(scene, need_negative),
            "source": scene.get("source", "Director"), "adapter": name, "scenes": sc_list, "project": project,
            "vae": vae, "audio_vae": audio_vae, "memory": memory, "fps": ad.fps(),
            "clip": clip, "size": [int(width), int(height)],      # D-597: what a Bridge of the next pass takes (its face hides them)
            # her 20/11: the Director's writer + profile ride on to the next pass (its Inspector's LLM request); never in a take key
            "writer": scenes.get("writer") if isinstance(scenes, dict) else None,
            "profile": scenes.get("profile") if isinstance(scenes, dict) else None,
            "bridge_id": unique_id, "shown_id": display_id(dynprompt, unique_id),
            "keys": list(st.get("keys") or []), "made": list(st.get("made") or []),
            "depth": int(st.get("depth") or 0),       # D-583: how many expands sit above this lap (the list outputs are wrapped as many times)
            "prev_key": before if scene["chained"] else None, "state_prev": before,
            "t0": st.get("t0") or time.time(),        # the Run's start: her live preview gestures count from here (D-478)
            "seed": seed if wired_seed else None,     # read by nobody = not in the key: changing it would redo for nothing
            **({"tunes": btunes_ov} if btunes_ov else {}),
        }
        join = f" · joins scene {k} by {scene['attach']}" if (k > 0 and scene["attach"] != "New shot") else ""
        seed_txt = (f" · seed {seed}" + (" (its Scene)" if own_seed else "")) if wired_seed else (
            " · ⚠ its Scene's seed does nothing: the `seed` output is not wired" if own_seed else "")
        if own_seed and not wired_seed:
            _say(f"scene {k + 1}: its Scene has a seed but the Bridge's `seed` output is not wired to your sampler: it does nothing")
        if scene.get("prev_turn"):      # D-601: joined to a ping pong scene = starts on its first frame (a key of its own)
            run["prev_turn"] = int(scene["prev_turn"])
            join += (f" (starts again where scene {k} started: rewind)" if scene.get("rewind") else " (its first frame: ping pong)")
        face = {"p": 1, "k": k + 1, "n": len(sc_list), "family": ad.NAME, "w": int(width), "h": int(height)}
        why_full = []
        key = None if st.get("full") else _hollow_key(run, dynprompt, unique_id, why_full)
        if why_full:                    # in memory, encoded all the same: say who forces it (her Run 14/11: 58 s + 33 s for nothing)
            _say(f"pass 1 · {k + 1}/{len(sc_list)} · in memory but encoded anyway: {why_full[0]}")
        # D-690: after a restart `_bridge_pass` encodes lazily only for scenes the next pass actually samples (no eager Pass 1 re-packing)
        took = _get_take(key, _disk(run)) if key is not None else None
        if took is not None:                                    # in memory: her sampler will not be asked, nothing to encode
            if k == 0:
                _room_check(run, len(sc_list), took.get("latent"))
            run["hollow"] = key
            _TIMES[(str(run["shown_id"]), k)] = {"prepare_s": 0, "sample_s": 0, "not_encoded": True, "t_ready": time.time()}
            _talk(f"pass 1 · {k + 1}/{len(sc_list)} · scene in memory: not encoded ({ad.NAME}{join})")
            _face(run["shown_id"], line=canvas_warn or f"scene in memory: not encoded{join}{seed_txt}",
                  tone="warn" if canvas_warn else "ok", **face)
            return (run, model, None, None, None, seed)

        prev = _get_take(before, _disk(run)) if (scene["chained"] and k > 0) else None
        ctx = {"clip": clip, "vae": vae, "audio_vae": audio_vae, "width": width, "height": height, "frames": frames,
               "prev": prev, "project": project, "need_negative": need_negative,
               "seed": seed if wired_seed else "unwired (your sampler's own)",          # D-541: SUCCY_RELAY says it
               "prev_made": (run["made"][k - 1] if 0 < k <= len(run["made"]) else None),
               "tunes": btunes}
        if scene.get("rewind") and k >= 2:      # D-604: a relay after a ping pong takes the tail the scene before was handed
            ctx["rewind_take"] = _get_take(run["keys"][k - 2], _disk(run)) if len(run["keys"]) >= k - 1 else None
            ctx["rewind_made"] = run["made"][k - 2] if len(run["made"]) >= k - 1 else None
        where = f"scene {k + 1}/{len(sc_list)}"
        words = hasattr(ad, "texts_ahead") and clip is not None and (str(run["shown_id"]), run["t0"]) not in _AHEAD   # _words_first will run
        def packing(text=f"packing {where} for your sampler · prompt, pictures, an empty latent…"):
            if preview:                                         # D-480: her packing animation in the preview box, the old film gone
                _pv(run["shown_id"], packing=True, text=text)
        packing()
        t0 = time.time()
        try:
            ahead = _words_first(ad, run, ctx, lambda: [sc_list[j] for j in _to_make(run, sc_list, k, scenes, base_seed, wired_seed, dynprompt, unique_id)],
                                 lambda: packing("Caching text encoder (all scenes, once per Run)…"))
            if ahead is not None and ahead["encoded"]:
                packing()
            kept = ad.kept_clip(clip, _TEXTS) if hasattr(ad, "kept_clip") else None
            if kept is not None:
                ctx["clip"] = kept
            tp = time.time()
            positive, negative, latent = ad.prepare(scene, ctx)
            if k == 0:
                _room_check(run, len(sc_list), latent)
        finally:
            if preview:                                         # done or fallen: the animation stops either way
                _pv(run["shown_id"], packing=False,
                    text=f"{where} {'ready' if words else 'packed'} in {round(time.time() - t0, 1)} s · your sampler is warming up")
        if kept is not None and kept.encoded:                   # words the TE could only see now: it came back, it goes again
            unload_only(getattr(clip, "patcher", None))
            _talk(f"pass 1 · {k + 1}/{len(sc_list)} · text encoder loaded again for this scene's words (seen only at its turn)")
        prep_s = round(time.time() - tp, 1)
        _TIMES[(str(run["shown_id"]), k)] = {"prepare_s": prep_s, "sample_s": 0, "t_ready": time.time()}
        if ahead is not None and (ahead["ahead"] or ahead["encoded"]):  # SUCCY_SCENE_RUN: the words' pass, once, on the scene it ran at
            _TIMES[(str(run["shown_id"]), k)].update(te_s=ahead["te_s"], te_ahead=ahead["ahead"], te_encoded=ahead["encoded"])
        if kept is not None and kept.encoded:
            _TIMES[(str(run["shown_id"]), k)].update(te_at_turn=kept.encoded)
        _talk(f"pass 1 · {k + 1}/{len(sc_list)} · scene ready in {prep_s} s ({ad.NAME}{join})")
        note = ""
        if preview:                                             # D-478: the sampler's steps on this face, only this sampler
            from _succy_image import face_preview
            model, note = face_preview(model, run["shown_id"], PREVIEW_EVENT, label=f"scene {k + 1}/{len(sc_list)}",
                                       fps=ad.fps(), mode=preview_mode, since=run["t0"])
        note = " · ".join(filter(None, (canvas_warn, note)))
        _face(run["shown_id"], line=f"encoded in {prep_s} s{join}{seed_txt}" + (f" · {note}" if note else ""),
              tone="warn" if note else "info", **face)
        # D-547: kept with the take by the Collect (RAM). Audit 02: a negative no sampler reads (cfg 1) is a copy of the positive
        # here, kept as None: a later pass whose sampler reads it encodes it, never the positive as its negative
        run["cond"] = (positive, negative if need_negative else None)
        return (run, model, positive, negative, latent, seed)


# ---------------------------------------------------------------------------
# Succy Scene Collect
# ---------------------------------------------------------------------------

def _one(v):
    """INPUT_IS_LIST hands every input wrapped ([x], (None,) for a lazy one not computed yet): the single thing inside, or v."""
    return v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v


def _is_plan(p):
    return isinstance(p, dict) and p.get("_succy") == PLAN_TAG


def _neg_missing(run, dynprompt):
    """Audit 02: ComfyUI handed back a Bridge it had cached when no sampler read its negative (cfg 1, the positive standing in)
    and her sampler reads it now: that scene is encoded again, never sampled with the positive as its negative."""
    cond = run.get("cond")
    return bool(cond) and cond[1] is None and dynprompt is not None and _need_negative(dynprompt, run.get("bridge_id"))


def _latent_wired(dynprompt, unique_id):
    """Is the `latent` socket wired? (never ask a socket nobody feeds: said by us, D-583)"""
    try:
        return is_link(((dynprompt.get_node(unique_id) or {}).get("inputs") or {}).get("latent"))
    except Exception:
        return False


class Succy_Scene_Collect:
    """Keeps each scene's take, runs the loop (expand), and at the end decodes and glues the film.
    D-596 (rerun wiring, round 2): ONE `run` in (from its Scene Bridge, any pass), ONE `run` out, first: the film's plan, for a
    Scene Bridge of the next pass. Bridge -> sampler -> Collect -> Bridge -> sampler -> Collect -> ... The Re-Collect is gone."""

    # D-580: ComfyUI hands lists to a class that asks for them: kept from the Re-Collect days (the one scene is unwrapped by
    # _one), so the expand's clones keep the shape every bench knows. Patience is a virtue; so is a list.
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "run": ("SUCCY_RUN", {"tooltip": "From the Scene Bridge whose scene goes through your sampler (any pass)."}),
                "latent": ("LATENT", {"lazy": True, "tooltip": "Your sampler's output. Not asked when the scene is already in memory."}),
                # D-580 (her 19/11): the film turned around, handed on to the nodes after it too (the next pass reads the takes as made)
                "ping_pong": ("BOOLEAN", {"default": False, "tooltip": "There and back: the film, then the film backwards (the turn frame once)."}),
                "reverse": ("BOOLEAN", {"default": False, "tooltip": "The film backwards."}),
                "audio_reverse": ("BOOLEAN", {"default": True, "tooltip": "The sound turns with the frames (\"ciao\" -> \"oaic\")."}),
                "back_audio": (list(BACK_AUDIO), {"default": "repeat", "tooltip": "Ping pong, sound not reversed: on the way back the sound plays again (repeat) or keeps quiet (mute)."}),
                "tunes": ("STRING", {"default": "{}", "tooltip": "Model & film audio switches (JSON, filtered by the model selected in Director). Changing these re-glues audio without re-sampling scenes."}),
                "finish": ("STRING", {"default": "{}", "tooltip": "Universal post-glue Finish settings (JSON): Color Lock (LAB), Cut De-stutter, Frame Rate (RIFE/Blend). All OFF by default; recalculates on ⟳ Refresh without re-sampling. Frame Rate X2..X4 is made after the film, for the face's player and its download only: the outputs keep the film's own fps."}),
                "mute_audio": ("BOOLEAN", {"default": False, "tooltip": "Silence the whole film in the player, download and audio output. Takes and later passes keep their sound."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT", "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = tuple(t for _n, t in COLLECT_OUT)
    RETURN_NAMES = tuple(n for n, _t in COLLECT_OUT)       # D-596: run first (the next pass's Bridge), then the film (D-470 order)
    # D-564 (her 18/11): a Collect at the end of a sampler is an END of the graph like a Preview: Queue starts it by itself
    OUTPUT_NODE = True
    FUNCTION = "collect"
    SUCCY_CACHE = "none"           # ComfyUI's cache for the whole film; the per-scene memory is ours (the takes)
    CATEGORY = "Succy Pack"

    def check_lazy_status(self, run=None, latent=None, unique_id=None, dynprompt=None, **_):
        """[] = the sampler stays asleep (take in memory); ["latent"] = ComfyUI runs her sampler for this scene."""
        run, unique_id, dynprompt = _one(run), _one(unique_id), _one(dynprompt)
        latent = _one(latent)
        if latent is not None or not _is_run(run):
            return []
        if _keeps(run) and _get_take(_take_key(run, _run_rows(dynprompt, unique_id, run.get("bridge_id"), run)), _disk(run)) is not None:
            return []
        _forget_film()                  # D-487: a scene is made again = the last film is old: it leaves the RAM BEFORE her sampler
        if run.get("hollow") or _neg_missing(run, dynprompt):   # the Bridge left this scene empty (or its negative) and its take
            return []                   # is gone: collect() makes it again, with a full Bridge. Never a hollow conditioning
        if dynprompt is not None and not _latent_wired(dynprompt, unique_id):   # D-583: optional now = said by us, not a KeyError
            raise RuntimeError("Scene Collect: wire `latent` from your sampler (the scene is not in memory: it must be made).")
        return ["latent"]

    def collect(self, run=None, latent=None, unique_id=None, dynprompt=None, prompt=None, extra_pnginfo=None,
                ping_pong=False, reverse=False, audio_reverse=True, back_audio="repeat", tunes="{}", finish="{}", mute_audio=False):
        run = _one(run)
        raw_tunes = _one(tunes)
        raw_finish = _one(finish)
        self._turn = turn_of(ping_pong, reverse, audio_reverse, back_audio, mute_audio)
        self._finish = SF.parse_finish(raw_finish)
        unique_id, dynprompt, prompt, extra_pnginfo = _one(unique_id), _one(dynprompt), _one(prompt), _one(extra_pnginfo)
        self._image_read = image_read(prompt, display_id(dynprompt, unique_id))
        guess = film_need(prompt).get(str(unique_id)) if isinstance(prompt, dict) else None     # D-725: the window's guess, beside the truth
        self._guess = {k: guess[k] for k in ("frames", "w", "h")} if guess else None
        if _is_plan(run):                                       # D-596: the Re-Collect is gone, a Bridge makes the next pass
            raise RuntimeError("Scene Collect: `run` comes from another Scene Collect. The next pass goes through a Scene Bridge: "
                               "Collect `run` -> Scene Bridge `run` -> (your upscale) -> your sampler -> Scene Collect.")
        latent = _one(latent)
        if not _is_run(run):
            raise RuntimeError("Scene Collect: wire `run` from the Scene Bridge whose scene goes through your sampler.")
        k, n = run["index"], run["total"]
        ad = _adapter(run.get("adapter") or "adapter_image")
        if _still(ad):
            self._image_read = True
        scene = run["scenes"][k]
        rows = _run_rows(dynprompt, unique_id, run.get("bridge_id"), run)
        key = _take_key(run, rows)
        if latent is not None and _neg_missing(run, dynprompt):   # an output node ran her sampler on that Bridge: never kept
            latent = None
        if latent is not None:
            # the take was ALREADY here and the sampler ran anyway = the check before the sampler saw something else (the executor
            # gave it other inputs): said loud, lazy + expand is what the whole pair leans on
            why = ("BUG: the take was in memory, the sampler was asked anyway" if _keeps(run) and _get_take(key) is not None
                   else _why(run, rows))
            _put_take(key, latent, ad.after(scene, latent), disk=_disk(run))
            if _disk(run):
                _keep_recipe(key, run, rows)
            how = "sampled"
            tm = _TIMES.get((str(run.get("shown_id")), k))
            if tm:                                              # Bridge ready -> latent here = her sampler (and what feeds it)
                tm["sample_s"] = round(time.time() - tm["t_ready"], 1)
            (_say if why.startswith("BUG") else _talk)(f"pass {_pass_no(run)} · {k + 1}/{n} · redone because: {why}")
            _hold_said(run, ad, latent, k, n)
        elif _get_take(key, _disk(run)) is not None:
            how = "from memory"
        elif run.get("hollow"):
            why = _why(run, rows) if key != run["hollow"] else "its take left the memory"
            _say(f"pass {_pass_no(run)} · {k + 1}/{n} · the Bridge had skipped it (was in memory), now {why}: encoded and made again")
            return self._again_full(run, unique_id, dynprompt)
        elif _neg_missing(run, dynprompt):
            _say(f"pass {_pass_no(run)} · {k + 1}/{n} · her sampler reads the negative now (cfg not 1), the Bridge had not encoded it: "
                 "encoded and made again")
            return self._again_full(run, unique_id, dynprompt)
        else:                                                   # evicted between the check and now: say it, never a black scene
            raise RuntimeError(f"Scene Collect: the take of scene {k + 1} left the memory before it was read. Run again.")
        _hold(run, key)                                         # audit 06: kept for this Run's film, whatever the ceilings say
        if run.get("cond"):
            _keep_cond(key, run["cond"], disk=_disk(run))         # D-547: this scene's words, for a later pass (D-697: Disk too)
        _remember(run, rows, director_print(dynprompt, run.get("bridge_id"), {k: _edit_mask(scene)}))
        keys, made = run["keys"] + [key], run["made"] + [how]
        _talk(f"pass {_pass_no(run)} · {k + 1}/{n} · {how}")
        if k < n - 1:
            _face(display_id(dynprompt, unique_id), p=_pass_no(run), k=k + 1, n=n, line=f"{how} · {redo_line(made)}", tone="info", done=False)

        if k < n - 1:                                           # scenes left: the body Bridge..Collect again, for scene k+1
            body = graph_body(dynprompt, run["bridge_id"], unique_id)
            if body is None:
                raise RuntimeError("Scene Collect: the `run` wire must come from the Scene Bridge whose scene goes through your sampler.")
            from comfy_execution.graph_utils import GraphBuilder
            graph = graph_clone(dynprompt, body, unique_id, GraphBuilder())
            graph.lookup_node(run["bridge_id"]).set_input("state", {"index": k + 1, "keys": keys, "made": made, "prev_key": key,
                                                                "depth": int(run.get("depth") or 0) + 1,
                                                                "t0": run.get("t0")})
            recurse = graph.lookup_node("Recurse")
            return {"result": tuple(recurse.out(i) for i in range(len(COLLECT_OUT))), "expand": graph.finalize()}

        return self._film(run, ad, keys, made, display_id(dynprompt, unique_id), dynprompt,
                          meta=workflow_meta(prompt, extra_pnginfo), tunes=raw_tunes)

    def _again_full(self, run, unique_id, dynprompt):
        """A hollow Bridge (ComfyUI gave its cached empty output back, or one without the negative her sampler reads now) and no
        take: the body again for the SAME scene, its Bridge told to encode (`full`). The clone's Collect samples it and carries
        the loop on, as if nothing had happened."""
        k = run["index"]
        body = graph_body(dynprompt, run["bridge_id"], unique_id)
        if body is None:
            raise RuntimeError("Scene Collect: the `run` wire must come from the Scene Bridge whose scene goes through your sampler.")
        from comfy_execution.graph_utils import GraphBuilder
        graph = graph_clone(dynprompt, body, unique_id, GraphBuilder())
        graph.lookup_node(run["bridge_id"]).set_input("state", {"index": k, "keys": run["keys"], "made": run["made"],
                                                                "depth": int(run.get("depth") or 0) + 1,
                                                                "prev_key": run.get("state_prev"), "full": True, "t0": run.get("t0")})
        recurse = graph.lookup_node("Recurse")
        return {"result": tuple(recurse.out(i) for i in range(len(COLLECT_OUT))), "expand": graph.finalize()}

    def _film(self, run, ad, keys, made, shown=None, dyn=None, meta=None, tunes="{}"):
        cut = json.dumps([[sc.get("time"), sc.get("attach")] + ([int(sc["ping_pong"])] if sc.get("ping_pong") else []) for sc in run["scenes"]],
                         sort_keys=True, default=str)      # D-601: a scene's ping pong = another glue of the same takes
        tunes_src = _merge_tunes(run.get("project"), tunes)
        ctunes = ST.resolve(ad, tunes_src, scope="collect")
        ctunes_ov = ST.overrides(ad, tunes_src, scope="collect")
        fkey = (ad.NAME, tuple(keys), float(run.get("fps") or ad.fps()), cut)
        atrack = (run.get("project") or {}).get("audio_track") if isinstance(run.get("project"), dict) else None
        if atrack:
            fkey = fkey + (str(atrack.get("source_hash") or ""), bool(atrack.get("original_audio")),
                           float(atrack.get("in_s") or 0.0), float(atrack.get("out_s") or 0.0),
                           json.dumps([[sl.get(k) for k in ("scene_n", "start_s", "end_s", "mode", "gain", "fade_in_s", "fade_out_s")]
                                       for sl in atrack.get("slices") or ()], default=str))   # D-683: vol / fades / cuts = a new film
        if ctunes_ov:
            fkey = fkey + (json.dumps(ctunes_ov, sort_keys=True),)
        packed = not getattr(self, "_image_read", True) and FRAMES_AS == "uint8"     # D-724: nobody reads IMAGE
        if packed:
            fkey = fkey + ("uint8",)                            # IMAGE wired later: glued again in float, never this one unpacked
        with _LOCK:                                             # a scene sampled in this Run = a new take, even under an old key
            kept = _FILM.get("key") == fkey and run.get("memory") != "Off" and "sampled" not in made
            film = _FILM.get("film") if kept else None
            if not kept:
                _FILM.clear()                                   # another film is coming: the old one goes BEFORE, never two in RAM
        if not kept:
            _RAW.clear()                                        # D-583: the Refresh's copy of the old film too
        if film is not None:                                    # the same takes as last time: the same film, not glued again
            if _disk(run):                                      # RAM -> Disk: their decodes go to her folder too (D-501)
                stamp = _vae_stamp(run)
                for tk in keys:
                    got = _FRAMES.get(tk)
                    if got is None:
                        continue
                    if SD.has_film(tk):
                        SD.touch(tk)
                    else:
                        _disk_say(SD.put_film(tk, stamp, got["frames"], got["audio"]))
            _name_film(film, fkey, run)
            return self._done(run, ad, keys, made, shown, film, None, 0.0, "memory", dyn=dyn, meta=meta)
        def phase(line):
            _mem(line)
            _face(shown, p=_pass_no(run), k=run["total"], n=run["total"], line=line, tone="info", done=False)
        _mem("Before the film")
        plan = self._pass(run, keys, dyn)                     # D-547: BEFORE Memory Off lets the takes go
        takes = []                                              # the last scene: the adapter decodes every take, one film
        for tk in keys:
            take = _get_take(tk, _disk(run))
            if take is None:
                raise RuntimeError("Scene Collect: a take left the memory before the end of the Run (ComfyUI let the RAM go?). "
                                   "Run again: with Memory Disk the takes wait in your folder.")
            takes.append(take)
        fctx = {"vae": run["vae"], "audio_vae": run.get("audio_vae"), "project": run.get("project"),
                "decoded": _decoded_memo(keys, run), "tunes": ctunes, "phase": phase, **({"pack": _pack} if packed else {})}
        t0 = time.time()
        images, audio = ad.film(run["scenes"], takes, fctx)
        film_s = round(time.time() - t0, 1)
        if run.get("memory") == "Off":
            _drop_takes(keys)
            _TEXTS.clear()                                      # Off: nothing of this Run stays, its words neither
        else:
            attaches = [sc.get("attach") or "New shot" for sc in (run.get("scenes") or [])]
            with _LOCK:
                _FILM.update(key=fkey, film=(images, audio), takes=takes, seam=list(fctx.get("seam") or []),
                             cuts=list(fctx.get("scene_cuts") or []), attaches=attaches)
        _name_film((images, audio), fkey, run)
        return self._done(run, ad, keys, made, shown, (images, audio), fctx, film_s, "glued", takes, dyn=dyn, plan=plan, meta=meta)

    def _done(self, run, ad, keys, made, shown, film, fctx, film_s, how, takes=None, dyn=None, plan=None, meta=None):
        """The film handed on (glued now or the last one again), its console lines and the faces' report."""
        n = run["total"]
        images, audio = film
        if takes is None:                                       # the film from memory: its takes and its seams as they were
            with _LOCK:
                takes = _FILM.get("takes") or []
                fctx = {"seam": _FILM.get("seam") or [],
                        "scene_cuts": _FILM.get("cuts") or [],
                        "attaches": _FILM.get("attaches") or []}
        report = film_report(run, takes, made, images, float(run.get("fps") or ad.fps()))
        if _still(ad):
            report["film"]["images"] = n
            report["line"] += f" · {n} images"
        elif (run.get("project") or {}).get("scene_movie"):
            sizes = []
            for sc in run["scenes"]:
                size = sc["time"]["keep"]
                speed = sc.get("ping_pong") or 0
                sizes.append(size + ((size-1 + speed-1)//speed if speed else 0))
            report["movie_cuts"] = sizes
        sampled = sum(1 for m in made if m == "sampled")
        _talk(f"pass {_pass_no(run)} · {n}/{n} · done: {sampled} sampled, {n - sampled} from memory")
        joins = [sc["attach"] for sc in run["scenes"][1:]]
        trace("SUCCY_SCENE_RUN " + json.dumps({"family": ad.NAME, "scenes": n, "made": made, "joins": joins,
                                               "frames": int(images.shape[0]), "fps": run.get("fps"), "takes_kept": len(_TAKES), "film": how,
                                               "image_read": getattr(self, "_image_read", True), "guess": getattr(self, "_guess", None),
                                               "decoded": list((fctx or {}).get("decoded_n") or []),
                                               "times": [{x: v for x, v in (_TIMES.get((str(run.get("shown_id")), i)) or {}).items()
                                                          if x != "t_ready"} for i in range(n)], "film_s": film_s}))
        for seam in fctx.get("seam") or []:                     # the seam, frame by frame: where a flash really falls
            trace("SUCCY_SEAM " + json.dumps(seam))
        missed = sorted(_HOLD_MISS.get(str(run.get("shown_id"))) or ())
        if missed:                                              # D-628: a hold that never reached her sampler, on the face too
            report["line"] += f" · ⚠ scene {_ranges(missed)} NOT held (your sampler's model is not from this pass's Bridge)"
        plan = self._pass(run, keys, dyn) if plan is None else plan
        _let_go(run)
        fps = float(run.get("fps") or ad.fps())
        scene_cuts = list((fctx or {}).get("scene_cuts") or [])
        attaches = list((fctx or {}).get("attaches") or [sc.get("attach") or "New shot" for sc in (run.get("scenes") or [])])
        if _still(ad):
            # A gallery of stills has no player movie, turns, frame interpolation or sound.
            previews = still_gallery(images)
            images.succy_stills = True
            _face(shown, p=_pass_no(run), k=n, n=n, line=report["line"], tone="ok", done=True, report=report)
            _face(run.get("shown_id"), mb_scene=report["memory"]["mb_scene"], memory=run.get("memory"))
            return {"ui": {"scene_run_report": [json.dumps(report)], "scene_images": previews},
                    "result": (plan, images, None, fps)}
        _mem("Writing the player video")
        _face(shown, p=_pass_no(run), k=n, n=n, line="Writing the player video", tone="info", done=False)   # D-709
        images, audio, fps, pf = self._turned(
            shown, images, audio, fps, ("film", tuple(keys), run.get("fps")), meta, report,
            run.get("memory") or "RAM", cuts=scene_cuts, attaches=attaches,
        )
        _mem("Done")
        _face(shown, p=_pass_no(run), k=n, n=n, line=report["line"], tone="warn" if missed else "ok", done=True, report=report)
        _face(run.get("shown_id"), mb_scene=report["memory"]["mb_scene"], memory=run.get("memory"))   # the Bridge's tooltip: N MB
        return {"ui": {"scene_run_report": [json.dumps(report)], **({"scene_film": [pf]} if pf else {})},
                "result": (plan, images if getattr(self, "_image_read", True) else _blocked(), audio, fps)}   # D-724: no one reads it

    def _turned(self, shown, images, audio, fps, tag, meta, report=None, mode="RAM", cuts=None, attaches=None):
        """D-580/D-687: the film as glued kept for the face's Refresh, finished & turned for outputs and player."""
        turn = getattr(self, "_turn", None) or turn_of()
        fin = getattr(self, "_finish", None) or SF.parse_finish({})
        old = _WORK.pop(str(shown), None) if shown is not None else None
        if old is not None:                                     # D-704: a ⟳ still at work on the film before: it stops here
            old["stop"] = True
        if shown is not None and mode != "Off":                 # Memory Off: nothing of this Run stays (⟳ asks for a Run)
            _RAW.put(str(shown), {
                "film": (images, audio),
                "fps": float(fps),
                "tag": tag,
                "meta": meta,
                "report": report,
                "cuts": list(cuts or []),
                "attaches": list(attaches or []),
                "finish": dict(fin),
            })
        fin = {**fin, "fps_mult": 1}                            # D-704: X2..X4 is the ⟳'s only (post-production), never a Run's
        fin_active = SF.is_active(fin)
        images, audio, fps, fin_word, (shown_frames, shown_fps) = _finished(images, audio, fps, fin, cuts, attaches, turn)
        if report is not None:
            report["turn"] = turn_word(turn)
            report["finish"] = fin_word
            if fin_active and isinstance(report.get("film"), dict):
                nf = int(images.shape[0])
                report["film"]["frames"] = nf
                report["film"]["fps"] = float(fps)
                report["film"]["s"] = round(nf / float(fps), 2) if fps else 0
        player_tag = tag + (meta_tag(meta), turn_word(turn))
        if fin_active:
            player_tag = player_tag + ("finish", SF.finish_key(fin))
        movie_cuts = (report or {}).get("movie_cuts")
        frames = _stoppable(shown_frames)                       # D-698: Stop reaches the player's encoding (D-702: and the X2 made for it)
        if movie_cuts and not fin_active and not turn.get("reverse") and not turn.get("ping_pong"):
            pf = player_file(frames, audio, shown_fps, player_tag + ("scene-copy", tuple(movie_cuts)), meta, movie_cuts)
        elif shown is None:
            pf = player_file(frames, audio, shown_fps, player_tag, meta)
        else:                                                   # D-703: the face's patina counts it too
            _RUN_WORK[str(shown)] = job = _work()
            faults = getattr(psutil.Process().memory_info(), "num_page_faults", 0)   # Windows only
            try:
                pf = player_file(_Counted(frames, job), audio, shown_fps, player_tag, meta)
            finally:
                _RUN_WORK.pop(str(shown), None)
            trace("SUCCY_WRITE " + json.dumps({"frames": job["done"], "pull_s": round(job["pull_s"], 1), "write_s": round(job["write_s"], 1),
                                               "total_s": round(time.time() - job["t0"], 1),
                                               "page_faults": getattr(psutil.Process().memory_info(), "num_page_faults", 0) - faults}))
        return images, audio, float(fps), pf

    def _pass(self, run, keys, dyn):
        """D-547 / D-596: the film as a new beginning: the plan a Bridge of the next pass reads (each scene's take key, latent and
        words), handed on the `run` wire: nothing per scene on the wires."""
        lats, conds, missing = [], [], []
        for i, tk in enumerate(keys):
            take = _get_take(tk, _disk(run))
            lats.append(take["latent"] if take else None)
            with _LOCK:
                c = _CONDS.get(tk)
            if take is None:
                missing.append(i + 1)
            conds.append(c or (None, None))
        if missing and _cond_wanted(dyn):
            raise RuntimeError(f"Scene Collect: scene(s) {_ranges(missing)} have no take in memory for the next pass "
                               "(ComfyUI restarted, or pushed out). Run again.")
        # D-595: `keys` = each scene's take key: a Bridge after this Collect keys its pass on them (a scene redone here = redone there)
        plan = {"_succy": PLAN_TAG, "pass": _pass_no(run), "adapter": run.get("adapter"), "scenes": run["scenes"], "vae": run["vae"],
                "audio_vae": run.get("audio_vae"), "project": run.get("project"), "fps": run.get("fps"), "memory": run.get("memory"),
                "clip": run.get("clip"), "size": run.get("size"),        # D-597: the next Bridge hides its own
                "writer": run.get("writer"), "profile": run.get("profile"),   # her 20/11: the next Inspector's LLM request
                "latents": lats, "conds": conds, "keys": list(keys)}
        return plan


# ---------------------------------------------------------------------------
# "What it redoes" BEFORE the Run (D-482, SPEC_SCENE_RUN_FORECAST.md): the take key through a route
# ---------------------------------------------------------------------------
# The frontend sends the prompt it would queue now; the same print, the same seeds and, for every scene whose Director side is
# as the last Run left it, the same prompt -> the very key the Run will compute. Where the writer may write again: "maybe".
# Nothing runs, nothing is called: a look at the memory, not a rehearsal.

class PromptGraph:
    """A frontend prompt ({id: {class_type, inputs}}) read like ComfyUI's dynprompt: same ids, same values."""

    def __init__(self, prompt):
        self.prompt = prompt if isinstance(prompt, dict) else {}

    def get_node(self, nid):
        n = self.prompt.get(str(nid))
        return n if isinstance(n, dict) else None

    def all_node_ids(self):
        return list(self.prompt.keys())


def forecast_line(wills):
    """['memory', 'redo', 'maybe'] -> 'redoes 2 · 1 from memory · 3 maybe'."""
    def nums(w):
        return [i + 1 for i, x in enumerate(wills) if x == w]
    redo, kept, maybe = nums("redo"), nums("memory"), nums("maybe")
    parts = (["redoes " + _ranges(redo)] if redo else []) + ([_ranges(kept) + " from memory"] if kept else []) + \
        ([_ranges(maybe) + " maybe (the writer may write again)"] if maybe else [])
    return " · ".join(parts) or "no scenes"


def _after_a_collect(g, link):
    """Is this `run` wire a Scene Collect's (straight, or through an Inspector)?"""
    for _ in range(8):
        if not is_link(link):
            return False
        node = g.get_node(link[0]) or {}
        if node.get("class_type") in COLLECT_TYPES:
            return True
        if node.get("class_type") != INSPECTOR_CLASS:
            return False
        link = (node.get("inputs") or {}).get("run")
    return False


def _edit_frames(t):
    if t and t.get("edit"):
        return {k: t[k] for k in ("keep", "render")}


def _preview_edit(node, n):
    """Missing map = legacy query. An explicit unknown duration waits for the probe."""
    seconds = (node.get("_succy_edit_seconds") or {}).get(str(n), False)
    if seconds is False:
        return None
    if type(seconds) not in (int, float) or not 0 < seconds <= 16:
        return {}
    import h3_plan
    return _edit_frames(h3_plan.edit_timing(seconds)[0]) or {}


def _forecast_bridge(g, bid, depth=0):
    node = g.get_node(bid) or {}
    if node.get("class_type") != "Succy_Scene_Bridge":
        return {"line": "", "tone": "mute", "scenes": []}
    ins = node.get("inputs") or {}
    ids = g.all_node_ids()
    cid = _collect_of(g, bid, ids)
    masks = {i: v.get("edit_mask") for (b, i), v in list(_LAST.items()) if b == str(bid)}
    ds = director_print(g, bid, masks)
    if ds is None and _after_a_collect(g, ins.get("run")):    # D-597: a later pass, read off the pass before's own forecast
        return _forecast_later(g, bid, ins, ids, cid, depth)
    if cid is None or ds is None:
        return {"line": "wire the Director's `run` and one Scene Collect: then it says what the Run redoes", "tone": "mute",
                "scenes": []}
    if _run_family(g, bid) is None:     # D-752: the family shapes every scene and every take
        return {"line": "the Director's model family comes from a wire: what the Run redoes is known only at the Run", "tone": "mute",
                "scenes": []}
    preview = node.get("_succy_edit_size")
    rows = _print_rows(g, cid, bid, match=bool(preview) and ins.get("edit_aspect") not in ("custom", "preset"))
    memory, base = ins.get("memory", "RAM"), ins.get("base_seed", 0)
    keeps, disk = memory in ("RAM", "Disk"), memory == "Disk" and SD.ready()
    seen = any(k[0] == str(bid) for k in list(_LAST))         # this Bridge ran since ComfyUI started
    on_disk = SD.stats()["scenes"] if (disk and not seen) else 0
    wired = _seed_wired(g, bid)
    # The browser attaches the preview only to forecast/memory queries, never to a queued prompt.
    # A changed Edit can resize even an earlier New shot whose own Scene did not change.
    with_last = 0
    scenes, prev_key, prev_will, changed_before = [], None, None, None
    keys, base_prompts = [], []         # D-597: what a Bridge of the next pass keys on (its forecast reads them), never shown
    for k in range(len(ds["scenes"])):
        last = _LAST.get((str(bid), k))
        timing = _preview_edit(node, k + 1)
        own = ds["seeds"][k]
        seed = "?" if (own == "wire" or (own is None and not isinstance(base, int))) else (own if own is not None else int(base) + k)
        key, will, why = None, "redo", ""
        if not keeps:
            why = "Memory is Off: every scene is made again"
        elif last is None and on_disk:              # D-501: after a restart the prompts are not known before the writer: maybe
            will, why = "maybe", "ComfyUI restarted: from your folder if nothing changed (known at the Run)"
        elif last is None:
            why = "not made yet (a new scene, or no Run since ComfyUI started)"
        else:
            with_last += 1
            pk = prev_key if last.get("chained") else None
            previous = last.get("canvas") or {}
            if timing == {}:
                will, why = "maybe", "Edit duration unavailable. Check the source at Run"
            elif timing and timing != last.get("edit_time"):
                why = "the Edit changed the scene length"
            elif preview == []:
                will, why = "maybe", "Match Edit: the film size will be measured at Run"
            elif preview and preview != previous.get("size"):
                why = "the Edit changed the film size"
            elif previous and (preview is None or previous["match"] != (ins.get("edit_aspect") not in ("custom", "preset"))):
                will, why = "maybe", "the Edit format changed: the Bridge will check the film size"
            elif last.get("common") != ds["common"]:
                will, why = "maybe", ("the Director, its engine or the cast changed (" +
                                      _what_changed(last.get("common_rows"), ds["common_rows"]) + "): the writer may write it again")
            elif last.get("own") != ds["scenes"][k]:
                why = "its Scene changed (" + _what_changed(last.get("own_rows"), ds["scene_rows"][k]) + "): written again"
            elif last.get("insp", "") != ds["insp"][k] and ds["insp"][k]:
                why = "your Scene Inspector changed it: made again"
            elif last.get("insp", "") != ds["insp"][k]:     # Restore: the Director's text again, its old take may still be kept
                will, why = "maybe", "back to the Director's text: from memory if its take is still kept"
            elif changed_before is not None and ds["sources"][k] == "LLM" and not _image_graph(g, bid):
                will, why = "maybe", f"scene {changed_before} changed: the writer reads it before writing this one"
            elif seed == "?":
                will, why = "maybe", "its seed comes from a wire: known only at the Run"
            elif last.get("chained") and prev_key is None:
                will = "maybe" if prev_will == "maybe" else "redo"
                why = f"joined to scene {k}, which " + ("may be redone" if will == "maybe" else "is redone")
            else:
                turns, atts = ds.get("turns") or [], ds.get("attaches") or []
                run = {"shown_id": bid, "index": k, "prompt": last["prompt"], "content": last.get("content"), "prev_key": pk,
                       "seed": seed if wired else None, "attach": atts[k] if k < len(atts) else None,
                       "prev_turn": _joined_turn(turns[k - 1], atts[k] if k < len(atts) else "") if (
                           pk is not None and k > 0 and k - 1 < len(turns)) else 0}
                key = _take_key(run, rows)
                will = "memory" if _has_take(key, disk) else "redo"
                why = "in memory" if will == "memory" else _why(run, rows)
        keys.append(key)
        base_prompts.append(last["prompt"] if key is not None else None)
        if last is not None and last.get("own") != ds["scenes"][k] and changed_before is None:
            changed_before = k + 1
        scenes.append({"n": k + 1, "will": will, "why": why, **(timing or {})})
        prev_key, prev_will = key, will
    wills = [s["will"] for s in scenes]
    line = forecast_line(wills)
    if keeps and not with_last and scenes and on_disk:
        line = f"your folder has {on_disk} scene(s) on disk · known at the Run"
    elif keeps and not with_last and scenes:
        line = f"redoes 1-{len(scenes)} · nothing in memory yet" if len(scenes) > 1 else "redoes 1 · nothing in memory yet"
    elif not keeps:
        line += " · Memory is Off"
    tone = "warn" if "maybe" in wills else ("ok" if wills and all(w == "memory" for w in wills) else "info")
    return {"line": line, "tone": tone, "scenes": scenes, "_keys": keys, "_base": base_prompts, "_memory": memory, "_pass": 1}


def _later_edits(g, link):
    """The Inspectors between a Bridge and the Collect before it -> (Collect id, {n: {seed, text}}): the nearest one has the say
    (director_inspect.inspect_pass merges them so)."""
    import director_inspect as I
    edits = {}
    for _ in range(8):
        if not is_link(link):
            return None, edits
        node = g.get_node(link[0]) or {}
        if node.get("class_type") in COLLECT_TYPES:
            return str(link[0]), edits
        if node.get("class_type") != INSPECTOR_CLASS:
            return None, edits
        packed = I.edits_for((node.get("inputs") or {}).get("edits"), _run_family(g, link[0]))
        for n, e in I.pass_edits_of(packed).items():
            edits.setdefault(n, e)
        link = (node.get("inputs") or {}).get("run")
    return None, edits


def _forecast_later(g, bid, ins, ids, cid, depth=0):
    """D-597: the next Run of a Bridge after a Scene Collect (pass 2+), before it. Its take key = the pass before's take key of the
    scene + its seed + its words + the print of its own body (_bridge_pass): the pass before's forecast gives the first, the
    Inspector between gives the others. A scene the pass before redoes or may redo = the same here."""
    ca, edits = _later_edits(g, ins.get("run"))
    ba = (g.get_node(ca) or {}).get("inputs", {}).get("run") if ca else None
    if not is_link(ba) or (g.get_node(ba[0]) or {}).get("class_type") != "Succy_Scene_Bridge" or depth > 6:
        return {"line": "wire the Collect of the pass before (its Bridge, its Director): then it says what the Run redoes",
                "tone": "mute", "scenes": []}
    a = _forecast_bridge(g, str(ba[0]), depth + 1)
    if cid is None:
        return {"line": "wire one Scene Collect after this Bridge: then it says what the Run redoes", "tone": "mute", "scenes": []}
    if not a.get("scenes"):
        return {"line": "the pass before can't tell yet: " + (a.get("line") or "?"), "tone": "mute", "scenes": []}
    p = int(a.get("_pass") or 1) + 1
    own = ins.get("memory")                             # D-623: this Bridge's own Memory, as the Run reads it
    memory = own if own in MEMORY else (a.get("_memory") or "RAM")
    keeps, disk = memory in ("RAM", "Disk"), memory == "Disk" and SD.ready()
    rows = _print_rows(g, cid, bid)
    base, wired = ins.get("base_seed", 0), _seed_wired(g, bid)
    scenes, keys, bases, with_last = [], [], [], 0
    clip_print = _words_clip(g, bid)                    # audit 15: a clip wired on this Bridge, in the key of her new words
    for k, sa in enumerate(a["scenes"]):
        ka = a["_keys"][k] if k < len(a.get("_keys") or []) else None
        last = _LAST.get((str(bid), k))
        e = edits.get(k + 1) or {}
        own = e.get("seed")
        seed = own if own is not None else ("?" if not isinstance(base, int) else int(base) + k)
        words = str(e.get("text") or "").strip()
        prompt = words or (a["_base"][k] if k < len(a.get("_base") or []) else None)
        bases.append(prompt)                            # audit 16: the words this pass makes, the next pass's base
        key, will, why = None, "redo", ""
        if last is not None:
            with_last += 1
        if not keeps:
            why = "Memory is Off on this Bridge: every scene is made again"
        elif ka is None:
            will = "maybe" if sa["will"] == "maybe" else "redo"
            why = f"pass {p - 1} {'may redo' if will == 'maybe' else 'redoes'} it: its latent changes"
        elif last is None:
            why = f"not made in pass {p} yet (a new scene, or no Run since ComfyUI started)"
        elif seed == "?":
            will, why = "maybe", "its seed comes from a wire: known only at the Run"
        elif prompt is None:
            will, why = "maybe", "known at the Run"
        elif e.get("ask") and not words:                    # her 20/11: the Inspector asks the writer here: its words come at the Run
            will, why = "maybe", "the writer may write it again (the Inspector's request)"
        else:
            run = {"shown_id": bid, "index": k, "prompt": prompt, "content": last.get("content"), "prev_key": ka, "attach": last.get("attach"),
                   "seed": seed if wired else None, "pass": p}
            if words and clip_print:
                run["words_clip"] = clip_print
            src = last.get("p2_src")                    # D-627: what the Run's Bridge will put in the key (_bridge_pass)
            p2 = {"chain": keys[src]} if src is not None and src < len(keys) else {}
            if last.get("hold_on") and (last.get("locked") or (ins.get("pass_audio") == PASS_AUDIO[1] and not words)):
                p2["audio"] = "retain"
            if p2:
                run["p2"] = p2
            still = _image_graph(g, bid)
            mute = _mutes(ins.get("keep_img_refs", True), still or ins.get("keep_audio_refs", True),
                          p2.get("audio") == "retain", still or bool(last.get("hold_on")))
            if mute:
                run["mute"] = mute
            if src is not None and p2.get("chain") is None:
                will = scenes[src]["will"] if src < len(scenes) and scenes[src]["will"] == "maybe" else "redo"
                why = f"it continues scene {src + 1}, which this pass {'may redo' if will == 'maybe' else 'redoes'}"
            else:
                key = _take_key(run, rows)
                will = "memory" if _has_take(key, disk) else "redo"
                why = "in memory" if will == "memory" else _why(run, rows)
        keys.append(key)
        scenes.append({"n": k + 1, "will": will, "why": why, **{x: sa[x] for x in ("keep", "render") if x in sa}})
    wills = [s["will"] for s in scenes]
    line = f"pass {p} · " + forecast_line(wills)
    if keeps and not with_last and all(w == "redo" for w in wills):
        line = f"pass {p} · redoes " + (f"1-{len(scenes)}" if len(scenes) > 1 else "1") + " · nothing in memory yet"
    elif not keeps:
        line += " · Memory is Off"
    tone = "warn" if "maybe" in wills else ("ok" if wills and all(w == "memory" for w in wills) else "info")
    return {"line": line, "tone": tone, "scenes": scenes, "_keys": keys, "_base": bases, "_memory": memory, "_pass": p}


def forecast(prompt, bridges):
    """{bridge id: {line, tone, scenes: [{n, will: memory / redo / maybe, why}]}} for the prompt the frontend would queue now."""
    g = PromptGraph(prompt)
    out = {}
    for b in list(bridges or [])[:16]:
        try:
            out[str(b)] = {k: v for k, v in _forecast_bridge(g, str(b)).items() if not k.startswith("_")}
        except Exception as e:          # a forecast never breaks the page: it says it could not tell
            out[str(b)] = {"line": f"can't tell before the Run ({type(e).__name__})", "tone": "mute", "scenes": []}
    return out


# ---------------------------------------------------------------------------
# D-725: the window before her Queue. What each Scene Collect's film will weigh, from the prompt the frontend would send, against
# the RAM free now and the page file left. The film's frames: each Scene's seconds at H3's 24 fps (an image family makes far fewer:
# it only ever weighs less than said). The takes are latents (a few MB a scene): the film is the weight.
RESERVE_GB = 4.0                            # ComfyUI, the browser and Windows grow during a Run too
FILM_FPS = 24


def _film_shape(g, cid):
    """(frames, w, h) of pass 1's film behind this Collect (a later pass weighs the same film), None when it can't be read."""
    link = ((g.get_node(cid) or {}).get("inputs") or {}).get("run")
    for _ in range(8):
        b = g.get_node(link[0]) if is_link(link) else None
        if not b or b.get("class_type") != "Succy_Scene_Bridge":
            return None
        bi = b.get("inputs") or {}
        ds = director_print(g, str(link[0]))
        if ds is not None:
            try:
                w, h = film_size(bi.get("width", 768), bi.get("height", 512), bi.get("megapixels", 0.0), bi.get("scale_by", 1.0),
                                 bi.get("multiple_of", 8))
            except (TypeError, ValueError):     # a size on a wire: known only at the Run
                return None
            if _image_graph(g, link[0]):
                return len(ds["scenes"]), max(32, w // 32 * 32), max(32, h // 32 * 32)
            preview = b.get("_succy_edit_size")
            if preview == []:
                return None
            if isinstance(preview, dict) and all(type(preview.get(k)) is int and preview[k] > 0 for k in ("w", "h")):
                w, h = preview["w"], preview["h"]
            frames = 0
            for i, (d, turn) in enumerate(zip(ds["durations"], ds["turns"]), 1):
                timing = _preview_edit(b, i)
                if timing == {}:
                    return None
                f = timing["keep"] if timing else round(d * FILM_FPS)
                frames += f + ((f + turn - 2) // turn if turn else 0)
            return frames, w, h
        up = bi.get("run")
        while is_link(up) and (g.get_node(up[0]) or {}).get("class_type") == INSPECTOR_CLASS:
            up = ((g.get_node(up[0]) or {}).get("inputs") or {}).get("run")
        if not is_link(up) or (g.get_node(up[0]) or {}).get("class_type") not in COLLECT_TYPES:
            return None
        link = ((g.get_node(up[0]) or {}).get("inputs") or {}).get("run")
    return None


def film_need(prompt):
    """{collect id: {frames, w, h, gb, gb_video_only}}: gb = what its film weighs as this prompt is wired (uint8 when nobody reads
    IMAGE, float when someone does); Finish works on a float film of its own (X2 is made frame by frame for the player: not
    counted), Video Only can't save that."""
    g, read = PromptGraph(prompt), _image_readers(prompt if isinstance(prompt, dict) else {})
    out = {}
    for cid in g.all_node_ids():
        n = g.get_node(cid) or {}
        if n.get("class_type") not in COLLECT_TYPES:
            continue
        shape = _film_shape(g, cid)
        if shape is None:
            continue
        frames, w, h = shape
        ins = n.get("inputs") or {}
        if _image_graph(g, cid):
            size = frames * w * h * 3 * 4 / 1024 ** 3
            out[str(cid)] = {"frames": frames, "w": w, "h": h, "gb_video_only": size, "gb": size}
            continue
        if ins.get("ping_pong") is True:
            frames = frames * 2 - 1
        frame_gb = w * h * 3 / 1024 ** 3
        fin = SF.parse_finish(ins.get("finish"))
        finish = frames * frame_gb * 4 if SF.is_active(fin) else 0.0
        packed = frames * frame_gb * (1 if FRAMES_AS == "uint8" else 4) + finish
        out[str(cid)] = {"frames": frames, "w": w, "h": h, "gb_video_only": packed,
                         "gb": frames * frame_gb * 4 + finish if str(cid) in read else packed}
    return out


def memory_verdict(need_gb, video_gb, free_gb, page_gb):
    """-> {case: None (room to spare) / close / page (only with the page file: slow) / wont, video_only: it makes the case better,
    after: the case with Video Only}."""
    def case(gb):
        room = free_gb - RESERVE_GB
        if gb <= room * 0.85:
            return None
        if gb <= room:
            return "close"
        return "page" if gb <= room + page_gb else "wont"
    rank = (None, "close", "page", "wont")
    now, after = case(need_gb), case(video_gb)
    return {"case": now, "after": after, "video_only": now is not None and rank.index(after) < rank.index(now)}


def memory_check(prompt):
    """The pre-Queue window's answer: the case, the numbers it shows, and the Collects Video Only would stamp. The film held from
    the last Run counts as free: it goes before the new one comes (`_film`)."""
    need = film_need(prompt)
    if not need:
        return {"case": None}
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    free = (vm.available + tensor_bytes(_film_tensors())) / 1024 ** 3
    page = max(0, sw.total - sw.used) / 1024 ** 3
    total, video = sum(n["gb"] for n in need.values()), sum(n["gb_video_only"] for n in need.values())
    return {**memory_verdict(total, video, free, page), "film_gb": round(total, 1), "video_gb": round(video, 1),
            "free_gb": round(free, 1), "page_gb": round(page, 1),
            "collects": [cid for cid, n in need.items() if n["gb_video_only"] < n["gb"]]}


# ---------------------------------------------------------------------------
# Memory Disk options (D-501, SPEC_SCENE_DISK.md sez. 4): the Bridge's ⚙ asks and changes them through one route. A setting of THIS
# PC, never of the workflow: no Ctrl+Z step, a workflow handed to someone else carries no path of her disk.
# ---------------------------------------------------------------------------

def disk_api(body=None):
    """None = the state. {folder} / {ceiling_gb} / {frames} = saved (a folder must exist and be writable); {empty: true} = only
    our files in succy_scene_takes/ go. -> {stats, ...} or {error, stats}."""
    out = {}
    try:
        if body:
            if not isinstance(body, dict):
                raise ValueError("bad body")
            changes = {k: body[k] for k in ("folder", "ceiling_gb", "frames") if k in body}
            if "folder" in changes and not isinstance(changes["folder"], str):
                raise ValueError("folder must be text")
            if changes:
                SD.save_settings(**changes)
                gone = SD.trim()
                if gone:
                    out["trimmed"] = gone
            if body.get("empty") is True:
                out["emptied"] = SD.empty()
    except ValueError as e:
        out["error"] = str(e)
    out["stats"] = SD.stats()
    return out


try:
    from aiohttp import web
    from server import PromptServer
except Exception:                           # pragma: no cover (tests, the bench)
    PromptServer = None

if PromptServer is not None and getattr(PromptServer, "instance", None) is not None \
        and not getattr(PromptServer.instance, "_succy_scene_run_routes", False):
    PromptServer.instance._succy_scene_run_routes = True
    PromptServer.instance.add_on_prompt_handler(stamp_image_read)

    @PromptServer.instance.routes.post("/succy/scene_run/forecast")
    async def _scene_run_forecast(request):
        # D-482: {prompt, bridges: [id]} -> what the next Run redoes, per Bridge (read only: no node runs, no take moves)
        from _succy_common import refused, same_origin
        import re
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        prompt, ids = (body or {}).get("prompt"), (body or {}).get("bridges")
        if not isinstance(prompt, dict) or not isinstance(ids, list) or \
                not all(isinstance(i, (str, int)) and re.fullmatch(r"[\w:.-]{1,64}", str(i)) for i in ids):
            return web.json_response({"error": "bad prompt / bridges"}, status=400)
        import asyncio
        return web.json_response({"bridges": await asyncio.to_thread(forecast, prompt, ids[:16])})   # D-501: it may read the disk

    @PromptServer.instance.routes.post("/succy/scene_run/memory_check")
    async def _scene_run_memory_check(request):
        # D-725: {prompt} -> will her film fit in RAM (read only, before the Queue leaves)
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        prompt = (body or {}).get("prompt") if isinstance(body, dict) else None
        if not isinstance(prompt, dict):
            return web.json_response({"error": "bad prompt"}, status=400)
        import asyncio
        return web.json_response(await asyncio.to_thread(memory_check, prompt))

    @PromptServer.instance.routes.post("/succy/scene_run/refresh")
    async def _scene_run_refresh(request):
        # D-580: {node_id, ping_pong, reverse, audio_reverse, back_audio} -> the last film of that Collect turned again, in TEMP only
        from _succy_common import refused, same_origin
        import re
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        nid = (body or {}).get("node_id") if isinstance(body, dict) else None
        if not isinstance(nid, (str, int)) or not re.fullmatch(r"[\w:.-]{1,64}", str(nid)):
            return web.json_response({"error": "bad node_id"}, status=400)
        return web.json_response(refresh_start(str(nid), body))      # D-703: at once; the film comes through GET

    @PromptServer.instance.routes.get("/succy/scene_run/refresh")
    async def _scene_run_refresh_state(request):
        # D-703: ?node_id= -> how far the ⟳ (or a Run's film) is, or the ⟳'s answer once it is over
        from _succy_common import refused, same_origin
        import re
        if not same_origin(request):
            return refused()
        nid = request.query.get("node_id", "")
        if not re.fullmatch(r"[\w:.-]{1,64}", nid):
            return web.json_response({"error": "bad node_id"}, status=400)
        return web.json_response(refresh_state(nid))

    @PromptServer.instance.routes.post("/succy/scene_run/refresh_stop")
    async def _scene_run_refresh_stop(request):
        # D-703: {node_id} -> her ✕ on the ⟳ patina
        from _succy_common import refused, same_origin
        import re
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        nid = (body or {}).get("node_id") if isinstance(body, dict) else None
        if not isinstance(nid, (str, int)) or not re.fullmatch(r"[\w:.-]{1,64}", str(nid)):
            return web.json_response({"error": "bad node_id"}, status=400)
        return web.json_response(refresh_stop(str(nid)))

    @PromptServer.instance.routes.get("/succy/scene_run/disk")
    async def _scene_run_disk_get(request):
        # D-501: the Memory Disk state (folder, scenes, GB, ceiling) for the Bridge's line and its ⚙
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        import asyncio
        return web.json_response(await asyncio.to_thread(disk_api, None))

    @PromptServer.instance.routes.post("/succy/scene_run/disk")
    async def _scene_run_disk_post(request):
        # D-501: {folder} / {ceiling_gb} / {frames} / {empty: true}. Deletes only our files, only inside succy_scene_takes/
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad JSON"}, status=400)
        import asyncio
        return web.json_response(await asyncio.to_thread(disk_api, body if isinstance(body, dict) else {"bad": 1}))

    @PromptServer.instance.routes.get("/succy/scene_run/tunes")
    async def _scene_run_tunes_get(request):
        # D-672: per-model Bridge & Collect tunes catalog for the collapsible UI drawer
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        import asyncio
        return web.json_response({"ok": True, "catalog": await asyncio.to_thread(tunes_catalog)})

    @PromptServer.instance.routes.get("/succy/scene_run/finish_caps")
    async def _scene_run_finish_caps_get(request):
        # D-687: lightweight capability probe for the universal Finish drawer (RIFE availability)
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        import asyncio
        return web.json_response({"ok": True, **(await asyncio.to_thread(SF.rife_info))})
