"""Universal post-glue finish pipeline for Succy_Scene_Collect (D-687).

100% model-agnostic: operates strictly on glued IMAGE tensors ``[N, H, W, 3]``
in float32 ``[0, 1]``, audio, fps, ``scene_cuts``, and ``attaches``.
"""

import hashlib
import importlib.util
import json
import sys


DEFAULTS = {
    "color_lock": False,
    "color_strength": 0.65,
    "color_ref": "First",        # "First" | "Median"
    "color_scope": "All",        # "All" | "Continuation"
    "destutter": False,
    "destutter_mode": "Blend",   # "Blend" | "Drop"
    "destutter_thresh": 0.025,
    "fps_mult": 1,               # 1 | 2 | 3 | 4
    "fps_engine": "Auto",        # "Auto" | "RIFE" | "Blend"
    "fps_cut_guard": True,
}

COLOR_REFS = ("First", "Median")
COLOR_SCOPES = ("All", "Continuation")
DESTUTTER_MODES = ("Blend", "Drop")
FPS_MULTS = (1, 2, 3, 4)
FPS_ENGINES = ("Auto", "RIFE", "Blend")

_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA3 = _LAB_DELTA ** 3          # ~0.008856451679035631
_LAB_FACTOR = 1.0 / (3.0 * (_LAB_DELTA ** 2))
_LAB_OFFSET = 4.0 / 29.0
_D65_WHITE = (0.95047, 1.00000, 1.08883)
_SCALE_MIN = 0.6
_SCALE_MAX = 1.6

# Optional test/runtime hook: callable(f0, f1, t) -> [1|B, H, W, 3]
_RIFE_RUNNER = None


def _as_bool(v, default):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
    return default


def _as_float(v, default, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x != x:  # NaN
        return default
    return max(lo, min(hi, x))


def _as_choice(v, choices, default):
    return v if isinstance(v, str) and v in choices else default


def _as_mult(v, default):
    try:
        m = int(v)
    except (TypeError, ValueError):
        return default
    return m if m in FPS_MULTS else default


def parse_finish(raw):
    """Normalize dict or JSON string into canonical Finish settings dict."""
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            data = {}
        else:
            try:
                loaded = json.loads(s)
                data = loaded if isinstance(loaded, dict) else {}
            except (ValueError, TypeError):
                data = {}
    elif isinstance(raw, dict):
        data = raw
    else:
        data = {}

    return {
        "color_lock": _as_bool(data.get("color_lock"), DEFAULTS["color_lock"]),
        "color_strength": round(_as_float(data.get("color_strength"), DEFAULTS["color_strength"], 0.0, 1.0), 4),
        "color_ref": _as_choice(data.get("color_ref"), COLOR_REFS, DEFAULTS["color_ref"]),
        "color_scope": _as_choice(data.get("color_scope"), COLOR_SCOPES, DEFAULTS["color_scope"]),
        "destutter": _as_bool(data.get("destutter"), DEFAULTS["destutter"]),
        "destutter_mode": _as_choice(data.get("destutter_mode"), DESTUTTER_MODES, DEFAULTS["destutter_mode"]),
        "destutter_thresh": round(_as_float(data.get("destutter_thresh"), DEFAULTS["destutter_thresh"], 0.005, 0.15), 4),
        "fps_mult": _as_mult(data.get("fps_mult"), DEFAULTS["fps_mult"]),
        "fps_engine": _as_choice(data.get("fps_engine"), FPS_ENGINES, DEFAULTS["fps_engine"]),
        "fps_cut_guard": _as_bool(data.get("fps_cut_guard"), DEFAULTS["fps_cut_guard"]),
    }


def is_active(cfg):
    """True when at least one Finish stage modifies frames."""
    c = parse_finish(cfg)
    return bool(
        (c["color_lock"] and c["color_strength"] > 0.0)
        or c["destutter"]
        or c["fps_mult"] > 1
    )


def finish_key(cfg):
    """Stable short key for cache / player filename tagging ('off' when inactive)."""
    c = parse_finish(cfg)
    if not is_active(c):
        return "off"
    blob = json.dumps(c, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def finish_word(cfg, used_fps_engine=None):
    """Human-readable summary for the Collect status bar and report."""
    c = parse_finish(cfg)
    if not is_active(c):
        return "Off"
    parts = []
    if c["color_lock"] and c["color_strength"] > 0.0:
        pct = int(round(c["color_strength"] * 100))
        parts.append(f"LAB {pct}%")
    if c["destutter"]:
        parts.append("De-stutter")
    if c["fps_mult"] > 1:
        eng = used_fps_engine or c["fps_engine"]
        parts.append(f"{c['fps_mult']}x {eng}")
    return " · ".join(parts)


def _find_rife_runner():
    """Return a loaded callable ``(frame_a, frame_b, t) -> [H, W, 3]`` or None."""
    if callable(_RIFE_RUNNER):
        return _RIFE_RUNNER
    for mod_name in ("comfyui_frame_interpolation", "rife"):
        mod = sys.modules.get(mod_name)
        fn = getattr(mod, "interpolate_pair", None) if mod is not None else None
        if callable(fn):
            return fn
    return None


def rife_info():
    """Lightweight probe for RIFE availability (no downloads or GPU alloc)."""
    if callable(_RIFE_RUNNER):
        return {"rife": True, "backend": "rife_hook"}
    if _find_rife_runner() is not None:
        return {"rife": True, "backend": "rife"}
    for mod_name in ("comfyui_frame_interpolation", "rife"):
        if importlib.util.find_spec(mod_name) is not None:
            return {"rife": True, "backend": mod_name}
    return {"rife": False, "backend": "blend"}


def _segments(n_frames, scene_cuts):
    """Convert per-scene frame counts into ``[(start, end), ...]`` covering ``n_frames``."""
    if n_frames <= 0:
        return []
    if scene_cuts:
        counts = []
        for c in scene_cuts:
            try:
                ci = int(c)
            except (TypeError, ValueError):
                ci = 0
            if ci > 0:
                counts.append(ci)
        if sum(counts) == n_frames and counts:
            segs = []
            pos = 0
            for ci in counts:
                segs.append((pos, pos + ci))
                pos += ci
            return segs
    return [(0, n_frames)]


def rgb_to_lab(rgb):
    """Convert float RGB tensor ``[..., 3]`` in ``[0, 1]`` to CIE L*a*b* (D65)."""
    import torch

    x = torch.clamp(rgb.float(), 0.0, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, torch.pow((x + 0.055) / 1.055, 2.4))

    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]

    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _D65_WHITE[0]
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _D65_WHITE[1]
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _D65_WHITE[2]

    xyz = torch.stack((X, Y, Z), dim=-1)
    xyz = torch.clamp(xyz, min=0.0)
    f = torch.where(xyz > _LAB_DELTA3, torch.pow(torch.clamp(xyz, min=_LAB_DELTA3), 1.0 / 3.0),
                    _LAB_FACTOR * xyz + _LAB_OFFSET)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    bb = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack((L, a, bb), dim=-1)


def lab_to_rgb(lab):
    """Convert CIE L*a*b* tensor ``[..., 3]`` (D65) back to sRGB clamped to ``[0, 1]``."""
    import torch

    L = lab[..., 0]
    a = lab[..., 1]
    bb = lab[..., 2]

    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - bb / 200.0

    fxyz = torch.stack((fx, fy, fz), dim=-1)
    xyz = torch.where(fxyz > _LAB_DELTA, torch.pow(fxyz, 3.0), (fxyz - _LAB_OFFSET) / _LAB_FACTOR)

    X = xyz[..., 0] * _D65_WHITE[0]
    Y = xyz[..., 1] * _D65_WHITE[1]
    Z = xyz[..., 2] * _D65_WHITE[2]

    r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    b = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z

    lin = torch.clamp(torch.stack((r, g, b), dim=-1), min=0.0)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92,
                       1.055 * torch.pow(torch.clamp(lin, min=0.0031308), 1.0 / 2.4) - 0.055)
    return torch.clamp(srgb, 0.0, 1.0)


def _segment_lab_stats(frames, chunk_size=32):
    """Streaming per-channel mean and std in CIE L*a*b* across ``frames``."""
    import torch

    n = int(frames.shape[0])
    total_px = 0
    sum_c = None
    sq_c = None
    for s in range(0, n, chunk_size):
        lab = rgb_to_lab(frames[s:min(n, s + chunk_size)]).reshape(-1, 3)
        px = int(lab.shape[0])
        s1 = lab.sum(dim=0, dtype=torch.float64)
        s2 = (lab.double() ** 2).sum(dim=0)
        if sum_c is None:
            sum_c = s1
            sq_c = s2
        else:
            sum_c = sum_c + s1
            sq_c = sq_c + s2
        total_px += px
    mean = (sum_c / max(1, total_px)).float()
    var = torch.clamp((sq_c / max(1, total_px)) - mean.double() ** 2, min=0.0)
    std = torch.sqrt(var).float()
    return mean, std


def _is_continuation_attach(att):
    if not isinstance(att, str):
        return False
    low = att.strip().lower()
    return low.startswith("continue") or low.startswith("chain")


def apply_color_lock(images, scene_cuts=None, attaches=None, strength=0.65,
                     ref_mode="First", scope="All", chunk_size=32):
    """Per-shot Reinhard LAB color transfer toward shot 0 or median statistics."""
    import torch

    if images is None or images.ndim != 4 or images.shape[0] == 0:
        return images
    strength = _as_float(strength, 0.65, 0.0, 1.0)
    if strength <= 0.0:
        return images

    segs = _segments(int(images.shape[0]), scene_cuts)
    if len(segs) <= 1:
        return images

    stats = [_segment_lab_stats(images[s:e], chunk_size=chunk_size) for s, e in segs]

    if ref_mode == "Median":
        ref_mean = torch.median(torch.stack([m for m, _ in stats], dim=0), dim=0).values
        ref_std = torch.median(torch.stack([sd for _, sd in stats], dim=0), dim=0).values
    else:
        ref_mean, ref_std = stats[0]

    targets = []
    for idx in range(len(segs)):
        if ref_mode == "First" and idx == 0:
            continue
        if scope == "Continuation":
            att = attaches[idx] if attaches and idx < len(attaches) else ""
            if not _is_continuation_attach(att):
                continue
        targets.append(idx)

    if not targets:
        return images

    out = images.clone()
    orig_dtype = images.dtype
    for idx in targets:
        s, e = segs[idx]
        tgt_mean, tgt_std = stats[idx]
        scale = torch.clamp(ref_std / torch.clamp(tgt_std, min=1e-4), _SCALE_MIN, _SCALE_MAX)
        for cs in range(s, e, chunk_size):
            ce = min(e, cs + chunk_size)
            src_chunk = out[cs:ce]
            lab = rgb_to_lab(src_chunk)
            matched_lab = (lab - tgt_mean) * scale + ref_mean
            matched_rgb = lab_to_rgb(matched_lab)
            blended = torch.clamp(src_chunk.float() * (1.0 - strength) + matched_rgb * strength, 0.0, 1.0)
            out[cs:ce] = blended.to(dtype=orig_dtype)
    return out


def apply_destutter(images, scene_cuts=None, mode="Blend", thresh=0.025):
    """Smooth or remove duplicate stutter frames at scene cut boundaries."""
    import torch

    if images is None or images.ndim != 4 or images.shape[0] < 2:
        return images, list(scene_cuts) if scene_cuts else []
    segs = _segments(int(images.shape[0]), scene_cuts)
    if len(segs) <= 1:
        return images, [int(images.shape[0])]

    counts = [e - s for s, e in segs]

    if mode == "Drop":
        thresh = _as_float(thresh, DEFAULTS["destutter_thresh"], 0.005, 0.15)
        keep_indices = []
        new_counts = list(counts)
        for i, (s, e) in enumerate(segs):
            if i == 0:
                keep_indices.extend(range(s, e))
                continue
            prev_last = images[keep_indices[-1]]
            dropped = 0
            cur = s
            # Drop leading near-duplicate seam frames while preserving >= 1 frame in segment i.
            while cur < e - 1 and dropped < 2:
                diff = float(torch.mean(torch.abs(images[cur].float() - prev_last.float())).item())
                if diff <= thresh:
                    cur += 1
                    dropped += 1
                else:
                    break
            new_counts[i] -= dropped
            keep_indices.extend(range(cur, e))
        if len(keep_indices) == int(images.shape[0]):
            return images, counts
        idx_t = torch.tensor(keep_indices, dtype=torch.long, device=images.device)
        return images.index_select(0, idx_t), new_counts

    # "Blend": ease seam transition on the first frame of shot i+1 without altering frame count.
    out = images.clone()
    for i in range(len(segs) - 1):
        _s0, e0 = segs[i]
        s1, e1 = segs[i + 1]
        prev_frame = out[e0 - 1].float()
        if (e1 - s1) >= 2:
            anchor_next = out[s1 + 1].float()
        else:
            anchor_next = out[s1].float()
        mixed = torch.clamp(0.5 * (prev_frame + anchor_next), 0.0, 1.0)
        out[s1] = mixed.to(dtype=images.dtype)
    return out, counts


def _blend_pair(f0, f1, t):
    import torch

    return torch.clamp(f0.float() * (1.0 - t) + f1.float() * t, 0.0, 1.0).to(dtype=f0.dtype)


class _FpsFrames:
    """The multiplied film, made as it is read: ``shape`` like the tensor it stands for, iterated frame by frame (what a video
    writer does), so no more than the two frames being blended is ever held."""

    def __init__(self, images, segs, mult, interp_fn):
        self.images, self.segs, self.mult, self.interp_fn = images, segs, mult, interp_fn
        self.shape = (int(images.shape[0]) * mult, *images.shape[1:])
        self.dtype, self.device = images.dtype, images.device

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        images, mult = self.images, self.mult
        for s, e in self.segs:
            for k in range(s, e):
                fa = images[k]
                yield fa
                if k + 1 == e:                  # the last frame of a shot is held, never blended into the next one
                    for _ in range(mult - 1):
                        yield fa
                    continue
                fb = images[k + 1]
                for m in range(1, mult):
                    mid = self.interp_fn(fa, fb, float(m) / float(mult))
                    yield (mid[0] if mid.ndim == 4 else mid).to(dtype=images.dtype, device=images.device)


def fps_frames(images, scene_cuts=None, mult=1, engine="Auto", cut_guard=True):
    """D-702: the film with ``mult`` times its frames, one at a time -> (frames, new scene cuts, engine used). A 30-scene film
    X2 is ~87 GB as one tensor (her 04/12): a video writer reads it frame by frame from here instead."""
    n = int(images.shape[0])
    base_segs = _segments(n, scene_cuts)
    rife_fn = _find_rife_runner() if engine in ("Auto", "RIFE") else None
    frames = _FpsFrames(images, base_segs if cut_guard else [(0, n)], mult, rife_fn or _blend_pair)
    raw_counts = [e - s for s, e in base_segs]
    return frames, [c * mult for c in raw_counts] if raw_counts else [n * mult], "RIFE" if rife_fn is not None else "Blend"


def apply_fps(images, fps, scene_cuts=None, mult=1, engine="Auto", cut_guard=True):
    """Temporally multiply FPS by ``mult`` while preserving exact duration alignment."""
    import torch

    fps = float(fps or 24.0)
    mult = _as_mult(mult, 1)
    if images is None or images.ndim != 4 or images.shape[0] < 2 or mult <= 1:
        return images, fps, list(scene_cuts) if scene_cuts else [], "off"
    frames, new_cuts, used_engine = fps_frames(images, scene_cuts, mult, engine, cut_guard)
    out = torch.empty(frames.shape, dtype=images.dtype, device=images.device)   # one film, not a list of frames + its stack
    for i, f in enumerate(frames):
        out[i] = f
    return out, fps * mult, new_cuts, used_engine


def apply_finish(images, audio, fps, cfg, scene_cuts=None, attaches=None):
    """Apply active Finish stages in order: Color Lock -> Cut De-stutter -> FPS.

    Returns ``(images, audio, fps, info_dict)``.
    No-op when inactive so existing pipelines remain untouched.
    """
    c = parse_finish(cfg)
    fps = float(fps or 24.0)
    if not is_active(c) or images is None or images.ndim != 4 or images.shape[0] == 0:
        return images, audio, fps, {
            "active": False,
            "finish": "Off",
            "frames": int(images.shape[0]) if images is not None and images.ndim >= 1 else 0,
            "fps": fps,
            "cuts": list(scene_cuts) if scene_cuts else [],
            "fps_engine": "off",
        }

    cuts = list(scene_cuts) if scene_cuts else []
    cur = images
    used_engine = c["fps_engine"]

    if c["color_lock"] and c["color_strength"] > 0.0:
        cur = apply_color_lock(
            cur,
            scene_cuts=cuts,
            attaches=attaches,
            strength=c["color_strength"],
            ref_mode=c["color_ref"],
            scope=c["color_scope"],
        )

    if c["destutter"]:
        cur, cuts = apply_destutter(
            cur,
            scene_cuts=cuts,
            mode=c["destutter_mode"],
            thresh=c["destutter_thresh"],
        )

    if c["fps_mult"] > 1:
        cur, fps, cuts, used_engine = apply_fps(
            cur,
            fps,
            scene_cuts=cuts,
            mult=c["fps_mult"],
            engine=c["fps_engine"],
            cut_guard=c["fps_cut_guard"],
        )

    return cur, audio, fps, {
        "active": True,
        "finish": finish_word(c, used_fps_engine=used_engine),
        "frames": int(cur.shape[0]),
        "fps": fps,
        "cuts": cuts,
        "fps_engine": used_engine,
    }
