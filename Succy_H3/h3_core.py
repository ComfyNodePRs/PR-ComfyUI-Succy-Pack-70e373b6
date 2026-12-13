# ====================================================================== #
#  h3_core.py — the ONLY file that knows ComfyUI's MiniMax H3 nodes      #
#  (SPEC_H3 sec. 4, D-391). Everything else in Succy_H3 asks here: the   #
#  frame grid, the constants, the slot limits (read from the schema of   #
#  MiniMaxH3ReferenceToVideo, never typed by hand) and contract(): are   #
#  the core nodes still shaped the way we use them? If ComfyUI changes,  #
#  this file is the one place to fix. Without ComfyUI (tests, the bench) #
#  the same numbers come from a fallback that says so (source=fallback). #
#  S5 (D-392): the calls too. The Run asks HERE for conditioning, guides, #
#  the latent relay (in place), the shift, the AV split, the tail.     #
#  She reads the fine print before signing, darling: then she signs.    #
# ====================================================================== #
import importlib
import math

MODULE = "comfy_extras.nodes_minimax_h3"
MODEL_MODULE = "comfy.ldm.minimax.model"

# What we call, and the inputs we pass by name (S5). A missing node or input = the contract is broken.
NODES = {
    "MiniMaxH3ReferenceToVideo": ("clip", "vae", "audio_vae", "prompt", "width", "height", "length", "ref_image_size",
                                  "ref_images", "ref_videos", "ref_video_audios", "ref_audios"),
    "MiniMaxH3ImageToVideo": ("clip", "vae", "prompt", "width", "height", "length", "first_frame", "last_frame"),
    "MiniMaxH3AddGuide": ("positive", "vae", "audio_vae", "latent", "image", "audio", "frame_idx"),
    "MiniMaxH3SigmaShift": ("model", "shift_video", "shift_audio"),
}
# Autogrow groups of ReferenceToVideo -> our slot kind. Their prefix and max are read from the schema.
GROUPS = {"ref_images": "image", "ref_videos": "video", "ref_video_audios": "video_audio", "ref_audios": "audio"}
HELPERS = ("align_frame_count", "temporal_shape", "video_latent_t")
CONSTANTS = ("FPS", "AUDIO_LATENT_FPS", "CANVAS_MULTIPLE")

# The fallback: what the core said on 9-10/11/2026 (53986ff / 61e524b). Used ONLY when the core can't be imported.
FALLBACK = {
    "FPS": 24, "AUDIO_LATENT_FPS": 40, "CANVAS_MULTIPLE": 32, "FRAME_RESCALE": 5 / 3, "FRAME_PER_TOKEN": (1, 4, 4, 4, 4),
    "slots": {"image": 9, "video": 3, "video_audio": 3, "audio": 3},
    "prefix": {"image": "ref_image_", "video": "ref_video_", "video_audio": "ref_video_audio_", "audio": "ref_audio_"},
}

_state = {"mod": None, "model": None, "tried": False, "contract": None}


def _load():
    """The core modules, imported once (None outside ComfyUI). Lazy: ComfyUI loads its extras after us, sometimes."""
    if not _state["tried"]:
        _state["tried"] = True
        try:
            _state["mod"] = importlib.import_module(MODULE)
        except Exception:
            _state["mod"] = None
        try:
            _state["model"] = importlib.import_module(MODEL_MODULE)
        except Exception:
            _state["model"] = None
    return _state["mod"]


def use(module=None, model=None, absent=False):
    """Point the contract at a given core (tests: a stand-in shaped like the real one). use() = forget, look again.
    absent=True (D-445, tests): as if this ComfyUI had no H3 nodes, even where it has them (her PC: the real core is there)."""
    _state.update(mod=module, model=model, tried=module is not None or absent, contract=None)


def const(name):
    """FPS, AUDIO_LATENT_FPS, CANVAS_MULTIPLE (from the core module), FRAME_RESCALE / FRAME_PER_TOKEN (from the core model)."""
    _load()
    src = _state["model"] if name in ("FRAME_RESCALE", "FRAME_PER_TOKEN") else _state["mod"]
    val = getattr(src, name, None) if src is not None else None
    return FALLBACK[name] if val is None else val


def align_frame_count(n):
    """The next valid H3 frame count >= n (17k + 5). The core's own function when it is there."""
    mod = _load()
    fn = getattr(mod, "align_frame_count", None) if mod is not None else None
    if fn is not None:
        return int(fn(int(n)))
    n = int(n)
    while n % 17 != 5:
        n += 1
    return n


def trim_clip(n):
    """A clip of n frames as the core cuts it: < 5 = unusable (0), else down to 17k + 5 (5, 22, 39...)."""
    n = int(n)
    if n < 5:
        return 0
    while n % 17 != 5:
        n -= 1
    return n


def _schema(cls):
    try:
        return cls.define_schema()
    except Exception as e:                         # pragma: no cover - a core that can't even describe itself
        raise RuntimeError(f"{cls.__name__}.define_schema failed: {e}")


def contract(force=False):
    """Are ComfyUI's H3 nodes the shape we use? -> {ok, source, problems[], slots{kind: max}, prefix{kind: socket prefix}}.
    ~0 ms, cached. source = "core" (read from ComfyUI) or "fallback" (no ComfyUI here: numbers from FALLBACK, ok=False)."""
    if _state["contract"] is not None and not force:
        return _state["contract"]
    mod = _load()
    out = {"ok": False, "source": "fallback", "problems": [], "slots": dict(FALLBACK["slots"]),
           "prefix": dict(FALLBACK["prefix"])}
    if mod is None:
        out["problems"].append("no H3 nodes in this ComfyUI")
        _state["contract"] = out
        return out
    out["source"] = "core"
    for node, wanted in NODES.items():
        cls = getattr(mod, node, None)
        if cls is None:
            out["problems"].append(f"{node} is gone")
            continue
        try:
            schema = _schema(cls)
        except RuntimeError as e:
            out["problems"].append(str(e))
            continue
        inputs = {getattr(i, "id", None): i for i in (getattr(schema, "inputs", None) or [])}
        missing = [w for w in wanted if w not in inputs]
        if missing:
            out["problems"].append(f"{node} lost {', '.join(missing)}")
        if node == "MiniMaxH3ReferenceToVideo":
            for group, kind in GROUPS.items():
                tpl = getattr(inputs.get(group), "template", None)
                mx, pre = getattr(tpl, "max", None), getattr(tpl, "prefix", None)
                if isinstance(mx, int) and mx > 0 and isinstance(pre, str):
                    out["slots"][kind], out["prefix"][kind] = mx, pre
                elif group in inputs:
                    out["problems"].append(f"{group} has no readable slot limit")
    for h in HELPERS:
        if not callable(getattr(mod, h, None)):
            out["problems"].append(f"{h}() is gone")
    for c in CONSTANTS:
        if getattr(mod, c, None) is None:
            out["problems"].append(f"{c} is gone")
    for c in ("FRAME_RESCALE", "FRAME_PER_TOKEN"):
        if getattr(_state["model"], c, None) is None:
            out["problems"].append(f"{c} is gone (comfy.ldm.minimax.model)")
    out["ok"] = not out["problems"]
    _state["contract"] = out
    return out


def contract_text(c=None):
    """The line the Director and the Preflight show when the contract is red ('' when green)."""
    c = c or contract()
    if c["ok"]:
        return ""
    if c["source"] == "fallback":
        return "MiniMax H3 nodes not found in this ComfyUI. Update ComfyUI."
    return f"ComfyUI's H3 nodes changed: {'; '.join(c['problems'])}. Update the pack."


def socket(kind, i, c=None):
    """The core's input name for the i-th FILLED slot of a kind (i from 1): ref_image_0 for picture 1 (the core counts from 0)."""
    c = c or contract()
    return f"{c['prefix'][kind]}{int(i) - 1}"


# ================================================================ the calls (S5, D-392) ================================
# Every function below runs INSIDE ComfyUI (torch tensors in, torch tensors out). The Run (h3_render) never imports the core.

def _cls(name):
    mod = _load()
    cls = getattr(mod, name, None) if mod is not None else None
    if cls is None:
        raise RuntimeError(contract_text() or f"{name} is gone. Update the pack.")
    return cls


def _call(name, **kw):
    """A core node's execute(), its outputs as a tuple (io.NodeOutput.result, or the tuple of an older ComfyUI)."""
    out = _cls(name).execute(**kw)
    res = getattr(out, "result", out)
    return tuple(res) if isinstance(res, (tuple, list)) else (res,)


def sockets(kind, values, c=None):
    """[v1, v2, None, v3] -> {"ref_image_0": v1, "ref_image_1": v2, "ref_image_2": v3}: compact, as the core counts (from 0)."""
    vals = [v for v in values if v is not None]
    return {socket(kind, i, c): v for i, v in enumerate(vals, 1)} or None


def image_conditioning(clip, prompt, width, height, vae, images):
    """The core owns both reference scales, picture labels and the PDD latent layout."""
    return _call("MiniMaxH3ImageConditioning", clip=clip, prompt=prompt, width=width, height=height,
                 vae=vae, images=images)


def text_or_frames(clip, vae, prompt, width, height, length, first=None, last=None):
    """t2va / fl2va: MiniMaxH3ImageToVideo -> (positive, latent). No frames = Text only."""
    kw = dict(clip=clip, vae=vae, prompt=prompt, width=int(width), height=int(height), length=int(length))
    if first is not None:
        kw["first_frame"] = first
    if last is not None:
        kw["last_frame"] = last
    pos, latent = _call("MiniMaxH3ImageToVideo", **kw)[:2]
    return pos, latent


class _NoImageLatents:
    """D-697: the VAE as the Reference node sees it, minus the pictures: a single frame (the node encodes each image as `img[:1]`;
    a video is 5 frames or more) comes back as None instead of being encoded. The text encoder never touches the VAE, so the words
    do not move; the blocks it makes for the pictures carry no latent and the Bridge's mute drops them. — Succubus"""

    def __init__(self, vae):
        self._vae = vae

    def encode(self, x):
        return None if x.shape[0] == 1 else self._vae.encode(x)

    def __getattr__(self, name):
        return getattr(self._vae, name)


def reference(clip, vae, audio_vae, prompt, width, height, length, ref_size="match", images=(), videos=(), audios=(),
              skip_image_latents=False):
    """ref2va: MiniMaxH3ReferenceToVideo -> (positive, latent). videos = [(frames, sound or None)]: a video's sound goes in
    the socket with ITS number (ref_video_audio_N belongs to ref_video_N), so the pair is kept even when slots are compact.
    skip_image_latents: the pictures are in the words but are not VAE-encoded (a later pass that mutes them)."""
    c = contract()
    if skip_image_latents and vae is not None:
        vae = _NoImageLatents(vae)
    audios = list(audios or ())
    vids = [v for v in videos if v is not None and v[0] is not None]
    if audio_vae is None and not isinstance(clip, TextAhead) and (any(a is not None for a in audios) or any(v[1] is not None for v in vids)):
        print("[Succy H3] WARNING: reference audio with no Audio VAE: only the <Audio N> labels reach the text encoder, "
              "the voices / track themselves will not shape the sound. Wire an Audio VAE to the Bridge.")
    pos, latent = _call("MiniMaxH3ReferenceToVideo", clip=clip, vae=vae, audio_vae=audio_vae, prompt=prompt,
                        width=int(width), height=int(height), length=int(length), ref_image_size=ref_size,
                        ref_images=sockets("image", images, c), ref_videos=sockets("video", [v[0] for v in vids], c),
                        ref_video_audios={socket("video_audio", i, c): v[1] for i, v in enumerate(vids, 1)
                                          if v[1] is not None} or None,
                        ref_audios=sockets("audio", audios, c))[:2]
    return pos, latent


def add_guide(positive, latent, frame_idx, vae=None, audio_vae=None, image=None, audio=None):
    """MiniMaxH3AddGuide: an image / clip / sound anchored at a pixel frame (chainable, works on both conditionings)."""
    return _call("MiniMaxH3AddGuide", positive=positive, latent=latent, frame_idx=int(frame_idx), vae=vae,
                 audio_vae=audio_vae, image=image, audio=audio)[0]


def shift(model, video, audio):
    """MiniMaxH3SigmaShift (the core's ModelSamplingMiniMaxH3)."""
    return _call("MiniMaxH3SigmaShift", model=model, shift_video=float(video), shift_audio=float(audio))[0]


def split(latent):
    """An H3 AV latent -> (video [B,24,T,h,w], audio [B,32,2,Ta])."""
    s = latent["samples"]
    if not getattr(s, "is_nested", False):
        raise ValueError("Not a MiniMax H3 AV latent.")
    v, a = s.unbind()[:2]
    return v, a


def tail_slices(latent_t, audio_t, render, frames):
    """Where the last `frames` pixel frames (17k + 5) start inside a latent of `render` frames -> (video index, audio index).
    The video tail keeps whole 5-latent chunks (pattern 1,4,4,4,4 from its first latent: what vae.encode gives for 17k + 5
    frames), so the core takes it as a guide clip. Pure arithmetic: tested without torch."""
    per = const("FRAME_PER_TOKEN")
    need, n = 0, 0
    while need < frames:                       # latents of a fresh 17k+5 clip, counted from its start
        need += per[n % 5]
        n += 1
    if need != frames:
        raise ValueError(f"{frames} frames is not a valid H3 clip length (5, 22, 39...).")
    if n > latent_t:
        raise ValueError(f"The take has {latent_t} latents, the tail needs {n}.")
    v0 = latent_t - n
    if v0 % 5:
        raise ValueError(f"Tail at latent {v0}: not on a chunk start (render {render} frames).")
    a0 = int(round(const("FRAME_RESCALE") * (render - frames)))
    return v0, max(0, min(a0, audio_t - 1))


def tail(latent, render, frames, tail_drop=0):
    """The last `frames` frames of a rendered take, still latent, on the CPU -> {"video", "audio", "frames"} (tail.latent)."""
    v, a = split(latent)
    if tail_drop:
        end = render - tail_drop
        v_end = v.shape[2] - 5  # one 17-frame H3 chunk
        v0, a0 = tail_slices(v_end, a.shape[-1], end, frames)
        join = round(const("FRAME_RESCALE") * end)
        return {"video": v[:, :, v0:v_end].detach().cpu().clone(),
                "audio": a[..., a0:join+12].detach().cpu().clone(), "frames": int(frames), "release_at": join-a0}
    v0, a0 = tail_slices(v.shape[2], a.shape[-1], render, frames)
    au_tail = a[..., a0:].detach().cpu().clone()
    return {"video": v[:, :, v0:].detach().cpu().clone(), "audio": au_tail,
            "frames": int(frames), "release_at": max(1, int(au_tail.shape[-1]) - 8)}


def _like(x, ref):
    """x on ref's device and dtype (the tail sleeps on the CPU in float32; the empty latent may live elsewhere)."""
    if hasattr(x, "to") and hasattr(ref, "device"):
        return x.to(device=ref.device, dtype=ref.dtype)
    return x


def continue_from(latent, tail_, keep_audio=True, soft_release=True):
    """Latent relay, the canonical way (D-463): the take before's last frames ARE this take's first ones. Its tail is written
    IN PLACE at the head of the empty AV latent (video latents 0..n, audio 0..m) and a noise_mask holds those rows still (0 =
    keep, 1 = generate): ComfyUI's own masked-latent path for H3 (model_base.MiniMaxH3: preserved rows re-injected every step at
    the condition timestep, their velocity x 0), so the sampler continues from them instead of repainting them. The film cuts
    exactly those frames (TRIM): what scene 2 adds starts where scene 1 ended, nothing redrawn, no fade, no levelling.
    The input latent is not touched. Video tail on chunk starts (tail_slices), so the 1,4,4,4,4 pattern lines up."""
    import comfy.nested_tensor
    import torch
    v, a = split(latent)
    tv, ta = tail_["video"], tail_["audio"]
    n, m = int(tv.shape[2]), min(int(ta.shape[-1]), int(a.shape[-1]))
    if n >= v.shape[2]:
        raise ValueError(f"The tail ({n} latents) is as long as the take ({v.shape[2]}): nothing left to continue.")
    v, a = v.clone(), a.clone()
    v[:, :, :n] = _like(tv, v)
    if not keep_audio:                         # D-539: the voice of THIS scene is generated, not continued from the take before
        m = 0
    else:
        a[..., :m] = _like(ta, a)[..., :m]
    vm = torch.ones(v.shape[0], 1, v.shape[2], v.shape[3], v.shape[4])
    am = torch.ones(a.shape[0], 1, a.shape[2], a.shape[3])
    vm[:, :, :n] = 0.0
    if m:
        am[..., :m] = 0.0
        start = min(m, tail_.get("release_at", m)) if soft_release else m
        if start < m:
            steps = m - start
            if hasattr(torch, "arange") and hasattr(am, "device"):
                am[..., start:m] = torch.arange(1, steps + 1, device=am.device, dtype=am.dtype) / (steps + 1)
            else:
                for j in range(steps):
                    am[..., start + j] = (j + 1) / (steps + 1)
    out = {k: x for k, x in latent.items() if k != "noise_mask"}
    out["samples"] = comfy.nested_tensor.NestedTensor((v, a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((vm, am))
    return out


def _stream_audio(latent, audio_vae, audio):
    """(video, audio, `audio` encoded to the rows of the audio stream) of a take's latent."""
    encode = getattr(_load(), "_encode_ref_audio", None)
    if encode is None:
        raise RuntimeError("[Succy H3] this ComfyUI cannot encode a sound for the lock (_encode_ref_audio is gone).")
    v, a = split(latent)
    z = encode(audio_vae, audio)[0]
    rows = int(a.shape[-1])
    if int(z.shape[-1]) < rows:
        raise RuntimeError(f"[Succy H3] the locked sound encodes to {int(z.shape[-1])} rows, the take needs {rows}.")
    return v, a, z[..., :rows]


def lock_audio(latent, audio_vae, audio):
    """🎤: the song encoded into the take's own audio stream and held (noise_mask 0 on the whole of it): H3 makes only the
    picture, to this sound. `audio` must cover the stream (rows / AUDIO_LATENT_FPS seconds). The video mask stays as it came."""
    import comfy.nested_tensor
    import torch
    v, a, z = _stream_audio(latent, audio_vae, audio)
    a = a.clone()
    a[..., :] = _like(z, a)
    if "noise_mask" in latent:                          # a Latent relay: its video head stays held
        vm = latent["noise_mask"].unbind()[0]
    else:
        vm = torch.ones(v.shape[0], 1, v.shape[2], v.shape[3], v.shape[4])
    am = torch.zeros(a.shape[0], 1, a.shape[2], a.shape[3])
    out = {k: x for k, x in latent.items() if k != "noise_mask"}
    out["samples"] = comfy.nested_tensor.NestedTensor((v, a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((vm, am))
    return out


# Her effect held only where its file sounds. The idea and the margins are badgids/ComfyUI-H3-ExactAudioLock (MIT, (c) 2026
# Alan Guice), written our way.
FX_BEFORE_S, FX_AFTER_S, FX_RAMP_S = 0.2, 0.25, 0.1


def _held_rows(a_s, b_s):
    """[a_s, b_s] rounded outward on the latent rows, the margins before and after held too -> (first, end)."""
    r = const("AUDIO_LATENT_FPS")
    return (math.floor(a_s * r + 1e-6) - math.ceil(FX_BEFORE_S * r),
            math.ceil(b_s * r - 1e-6) + math.ceil(FX_AFTER_S * r))


def held_seconds(spans):
    """The seconds each window holds on the latent rows -> [(first, end)], and the length of the ramp on each side."""
    r = const("AUDIO_LATENT_FPS")
    return [(lo / r, hi / r) for lo, hi in (_held_rows(a, b) for a, b in spans)], FX_RAMP_S


def merge_spans(spans):
    """[(a_s, b_s)] of sounds -> the windows: two whose held rows touch or overlap are one."""
    out = []
    for a, b in sorted(spans):
        if out and _held_rows(a, b)[0] <= _held_rows(*out[-1])[1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def window_rows(spans, rows):
    """The audio noise_mask of the windows, one value per latent row (0 = held, 1 = made), a ramp on each side of each."""
    ramp = math.ceil(FX_RAMP_S * const("AUDIO_LATENT_FPS")) + 1
    held = [_held_rows(a, b) for a, b in spans]
    return [min([1.0] + [0.0 if lo <= i < hi else max(lo - i, i - hi + 1) / ramp for lo, hi in held]) for i in range(int(rows))]


def lock_window(latent, audio_vae, audio, spans):
    """`audio` (on the take's own clock, covering the stream) written into the audio stream where a window is not fully
    generative and held there by the noise_mask; the rest is H3's. What a Latent relay already holds stays."""
    import comfy.nested_tensor
    import torch
    v, a, z = _stream_audio(latent, audio_vae, audio)
    if "noise_mask" in latent:
        vm, am = latent["noise_mask"].unbind()[:2]
    else:
        vm = torch.ones(v.shape[0], 1, v.shape[2], v.shape[3], v.shape[4])
        am = torch.ones(a.shape[0], 1, a.shape[2], a.shape[3])
    win = torch.tensor(window_rows(spans, a.shape[-1])).to(am)
    a = torch.where(((win < 1) & (am >= 1)).to(a.device), _like(z, a), a)      # whole on the ramp: the sampler blends by mask
    out = {k: x for k, x in latent.items() if k != "noise_mask"}
    out["samples"] = comfy.nested_tensor.NestedTensor((v, a))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((vm, torch.minimum(am, win)))
    return out


def hold(v, a, tail_=None, retain=False, window=None):
    """D-627, a later pass (the latent her sampler REALLY gets, after her upscale): the video and audio streams -> (v, a, video mask,
    audio mask), 1 = generate, 0 = held. tail_ = the take before's tail in THIS pass (a Latent relay scene): written at the head
    and held, the pass-1 way (continue_from). retain = the whole audio held as it came (the pass before's sound, Retain audio).
    window = [(a_s, b_s)] of her effects: those rows are held as the pass before left them, the rest is made again.
    A tail of another size (a later Bridge that inherited the wrapper, an upscale that changed the size between) = ValueError."""
    import comfy.nested_tensor
    import torch
    source_audio = a
    if tail_ is not None:
        tv = tail_["video"]
        if tuple(tv.shape[:2]) != tuple(v.shape[:2]) or tuple(tv.shape[3:]) != tuple(v.shape[3:]):
            raise ValueError(f"the tail is {tuple(tv.shape[3:])} latents wide, this latent {tuple(v.shape[3:])}: not the same size")
        out = continue_from({"samples": comfy.nested_tensor.NestedTensor((v, a))}, tail_, keep_audio=not retain)
        v, a = out["samples"].unbind()[:2]
        vm, am = out["noise_mask"].unbind()[:2]
    else:
        vm = torch.ones(v.shape[0], 1, v.shape[2], v.shape[3], v.shape[4])
        am = torch.ones(a.shape[0], 1, a.shape[2], a.shape[3])
    if retain:
        am = am * 0.0
    elif window is not None:
        release = torch.tensor(window_rows(window, a.shape[-1])).to(am)
        if tail_ is not None:
            # Keep the effect from this take across the relay overlap. — Succubus
            a = torch.lerp(source_audio, a, release.to(a))
        am = torch.minimum(am, release)
    return v, a, vm, am


def ref_count(positive):
    """How many reference blocks the core packed (minimax_refs): for the report, read only."""
    try:
        return len(positive[0][1].get("minimax_refs") or [])
    except Exception:
        return 0


# ================================================================ the text ahead (D-496 B) ===============================
# The core's nodes encode a scene's words WITH its pictures (clip.tokenize(prompt, images= / minimax_ref_items=), then
# clip.encode_from_tokens_scheduled): the text encoder (Qwen3-VL, ~15 GB) came back for every scene, between two samplers.
# Two clip stand-ins, so the core's own resize / token logic is never copied: AHEAD runs the core node with no VAE before the
# first sampler (every scene to make, one TE load) and stops it once the words are encoded; KEPT is handed to the real call at
# the scene's turn and answers from what AHEAD kept, or encodes for real when what the TE sees is not what was kept.
# The key = what the TE sees (prompt, every picture's bytes, the call's own options) + the clip (its base and its patches):
# change the sampler's seed and no word is encoded twice. She says it once, darling; he remembers.

class Ahead(Exception):
    """AHEAD's stop: the words are kept, the rest of the core node (VAE, latent) is not wanted now."""


class Foreign(Exception):
    """The core node asked the stand-in something it does not know: that scene is encoded at its turn, the real way."""


def _feed(h, v):
    """Every value the TE sees into one hash: tensors by shape + bytes, dicts / lists walked, the rest by repr."""
    import hashlib  # noqa: F401  (h is a hashlib object)
    if isinstance(v, dict):
        h.update(b"{")
        for k in sorted(v, key=str):
            h.update(str(k).encode())
            _feed(h, v[k])
        h.update(b"}")
    elif isinstance(v, (list, tuple)):
        h.update(b"[")
        for x in v:
            _feed(h, x)
        h.update(b"]")
    elif hasattr(v, "shape") and hasattr(v, "dtype"):
        x = v
        try:
            x = x.detach().cpu().contiguous().float().numpy()
        except Exception:
            import numpy as np
            x = np.ascontiguousarray(np.asarray(x, dtype="float32"))
        h.update(repr(tuple(x.shape)).encode())
        h.update(x.tobytes())
    else:
        h.update(repr(v).encode())


def clip_print(clip):
    """Who encodes: the clip's base model (ComfyUI's clone_base_uuid, unique per load) + its patches (a LoRA on the clip)."""
    pt = getattr(clip, "patcher", None)
    base = getattr(pt, "clone_base_uuid", None) or f"id{id(clip)}"
    rows = []
    for k, ps in sorted((getattr(pt, "patches", None) or {}).items(), key=lambda kv: str(kv[0])):
        rows.append((str(k), tuple((repr(p[0]), repr(p[2]) if len(p) > 2 else "") for p in ps)))
    # patches_uuid: ComfyUI renews it on every add_patches (another LoRA at the same strength); layer_idx: CLIP Set Last Layer
    return f"{base}|{getattr(pt, 'patches_uuid', '')}|{getattr(clip, 'layer_idx', '')}|{hash(tuple(rows)) if rows else 0}"


def text_key(clip, text, kw):
    import hashlib
    h = hashlib.sha1()
    _feed(h, [clip_print(clip), str(text), kw])
    return h.hexdigest()


def _cpu_cond(v):
    """A conditioning on the CPU (ComfyUI keeps conditionings there between nodes anyway): lists / dicts walked."""
    if isinstance(v, dict):
        return {k: _cpu_cond(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_cpu_cond(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_cpu_cond(x) for x in v)
    if hasattr(v, "detach") and hasattr(v, "device"):
        try:
            return v.detach().to("cpu")
        except Exception:
            return v
    return v


def _copy_cond(cond):
    """The kept conditioning, a fresh outer list / dict per call (the core adds its keys on a copy, but never on ours)."""
    return [[c[0], dict(c[1])] if isinstance(c, (list, tuple)) and len(c) > 1 and isinstance(c[1], dict) else c for c in cond]


class _Keyed:
    """What tokenize hands the core: the key of what the TE saw, and the real tokens (None = already kept)."""
    __slots__ = ("key", "tokens", "cond")

    def __init__(self, key, tokens, cond=None):
        self.key, self.tokens, self.cond = key, tokens, cond


class TextAhead:
    """The clip AHEAD of the samplers: keeps the words' conditioning in `store` (get / put), then stops the core node (Ahead).
    Words already kept stop it before the tokenizer. Anything else asked of it = Foreign."""

    def __init__(self, clip, store, encoding=None):
        self._clip, self._store, self._encoding, self.encoded = clip, store, encoding, 0

    def tokenize(self, text, return_word_ids=False, **kw):
        if return_word_ids:
            raise Foreign("tokenize(return_word_ids)")
        key = text_key(self._clip, text, kw)
        if self._store.get(key) is not None:
            raise Ahead(key)
        if self._encoding:                      # said once, and only when some words really need the text encoder
            self._encoding()
            self._encoding = None
        return _Keyed(key, self._clip.tokenize(text, **kw))

    def encode_from_tokens_scheduled(self, tokens, **kw):
        if kw or not isinstance(tokens, _Keyed):
            raise Foreign("encode_from_tokens_scheduled(" + ", ".join(kw) + ")")
        self._store.put(tokens.key, _cpu_cond(self._clip.encode_from_tokens_scheduled(tokens.tokens)))
        self.encoded += 1
        raise Ahead(tokens.key)

    def __getattr__(self, name):
        raise Foreign(name)


class TextKept:
    """The clip at the scene's turn: the words AHEAD kept, else the real encode (kept too, counted in `encoded`). Anything
    else the core asks goes to the real clip."""

    def __init__(self, clip, store):
        self._clip, self._store, self.encoded, self.kept = clip, store, 0, 0

    def tokenize(self, text, return_word_ids=False, **kw):
        if return_word_ids:
            return self._clip.tokenize(text, return_word_ids=True, **kw)
        key = text_key(self._clip, text, kw)
        got = self._store.get(key)
        if got is not None:                     # held HERE: the store may let it go before the encode asks
            return _Keyed(key, None, got)
        return _Keyed(key, self._clip.tokenize(text, **kw))

    def encode_from_tokens_scheduled(self, tokens, **kw):
        if not isinstance(tokens, _Keyed):
            return self._clip.encode_from_tokens_scheduled(tokens, **kw)
        if tokens.cond is not None and not kw:
            self.kept += 1
            return _copy_cond(tokens.cond)
        if tokens.tokens is None:
            raise Foreign("kept words asked again with options")
        cond = self._clip.encode_from_tokens_scheduled(tokens.tokens, **kw)
        self.encoded += 1
        if not kw:
            self._store.put(tokens.key, _cpu_cond(cond))
        return cond

    def __getattr__(self, name):
        return getattr(self._clip, name)
