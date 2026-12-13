"""Core waveform analysis, slicing, temp WAV helpers, and HTTP routes for Succy_Audio_Track."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import threading
import wave
from collections import OrderedDict
from typing import Any

import torch

_LOCK = threading.Lock()
_WIRED_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_WIRED_MAX = 8
_ROUTES_DONE = False

# D-683: the track's Role. Guide = H3 gets the piece locked as the scene's sound (the old "Exclusive" / 🎤 sync path);
# Under = H3 never gets it, the Collect lays it under the take's own sound at `under_vol` (the old "Shared" / mix path).
ROLES = ("Guide", "Under")
DEFAULT_ROLE = "Guide"
PIECE_ROLES = ("inherit", "Guide", "Under")
PIECE_ENHANCES = ("inherit", "on", "off")
ROLE_MODE = {"Guide": "Exclusive", "Under": "Shared"}       # what director_run / adapter_h3 already understand
MIN_PIECE_S = 0.1
FIRST_CUT_S = 5.0                                           # the cut a new track is born with (track-model.js)
DEFAULT_UNDER_VOL = 35
# legacy names (D-680 workflows, tests): still read
DEFAULT_MODE = "Exclusive"
VALID_MODES = ("Exclusive", "Shared")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _mono_1d(waveform: torch.Tensor) -> torch.Tensor:
    w = waveform.detach().float().cpu()
    while w.ndim > 2:
        w = w[0]
    if w.ndim == 2:
        w = w.mean(dim=0)
    return w.reshape(-1)


def parse_skip(raw: Any) -> list[int]:
    """"4, 5,9" | [4, 5] -> sorted unique scene numbers >= 1 (lib/track-model.js parseSkip)."""
    import re
    src = raw if isinstance(raw, (list, tuple)) else re.split(r"[^\d]+", str(raw or ""))
    out = set()
    for x in src:
        try:
            n = int(float(x))
        except (TypeError, ValueError):
            continue
        if n >= 1:
            out.add(n)
    return sorted(out)


def parse_track_data(raw: Any, total_s: float = 0.0) -> dict[str, Any]:
    """track_data JSON -> {in_s, out_s, ends, slices[{note, role}]} (lib/track-model.js parseTrackData).
    Each cut stores only its END; a D-680 `cuts` list (inner boundaries) is read as ends + out_s."""
    data: dict[str, Any] = {}
    if isinstance(raw, dict):
        data = dict(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}

    cap = float(total_s) if total_s and total_s > 0 else 0.0
    in_s = max(0.0, float(data.get("in_s") or 0.0))
    if cap:
        in_s = min(in_s, max(0.0, cap - MIN_PIECE_S))
    out_raw = float(data.get("out_s") or 0.0)
    out_s = out_raw if out_raw > in_s + MIN_PIECE_S else (cap or in_s + 10.0)
    if cap:
        out_s = min(out_s, cap)

    if isinstance(data.get("ends"), list):
        src = data["ends"]
        rows = [
            {
                "note": x.get("note"),
                "role": x.get("role"),
                "enhance": x.get("enhance"),
                "focus": x.get("focus"),
                "seen": x.get("seen"),
            }
            for x in data.get("slices") or [] if isinstance(x, dict)
        ]
    elif isinstance(data.get("cuts"), list):                    # D-680 data
        src = [*data["cuts"], out_s]
        rows = [{"note": x.get("note"), "role": {"Exclusive": "Guide", "Shared": "Under"}.get(x.get("mode"), "inherit")}
                for x in data.get("slices") or [] if isinstance(x, dict)]
    else:
        src, rows = [], []
    vals = []
    for x in src:
        try:
            vals.append(float(x))
        except (TypeError, ValueError):
            continue
    ends: list[float] = []
    for x in sorted(vals):
        lo = (ends[-1] if ends else in_s) + MIN_PIECE_S - 1e-6
        if lo <= x <= out_s + 1e-6:
            ends.append(round(x, 3))
    slices = []
    for i in range(len(ends) + 1):
        row = rows[i] if i < len(rows) else {}
        role = row.get("role") if row.get("role") in PIECE_ROLES else "inherit"
        enh = row.get("enhance") if row.get("enhance") in PIECE_ENHANCES else "inherit"
        slices.append({
            "note": str(row.get("note") or "").strip(),
            "role": role,
            "enhance": enh,
            "focus": str(row.get("focus") or "").strip(),
            "seen": str(row.get("seen") or "").strip(),
        })
    return {
        "in_s": round(in_s, 3),
        "out_s": round(out_s, 3),
        "ends": ends,
        "slices": slices,
        "enhance_on": bool(data.get("enhance_on")),
        "focus": str(data.get("focus") or "").strip(),
        "system": str(data.get("system") or "").strip(),
    }


def seed_first_cut(raw: Any, total_s: float) -> dict[str, Any]:
    """parse_track_data, plus the first cut when track_data was never edited (no `ends` / `cuts`): a wired AUDIO run before
    the face knew its length. An emptied list (`ends: []`) stays empty."""
    parsed = parse_track_data(raw, total_s=total_s)
    try:
        data = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except ValueError:
        data = {}
    if "ends" in data or "cuts" in data:
        return parsed
    # floored under the real length, not the 3-decimal out_s (3.4568 s -> 3.457 would land past the file and be dropped)
    end = math.floor(min(parsed["in_s"] + FIRST_CUT_S, parsed["out_s"], float(total_s)) * 1000 + 1e-6) / 1000
    if end < parsed["in_s"] + MIN_PIECE_S - 1e-6:
        print(f"[Succy] ⚠ Audio Track: {max(0.0, float(total_s) - parsed['in_s']):.3f} s of sound after In, a cut needs "
              f"{MIN_PIECE_S} s at least: no cut.")
        return parsed
    return parse_track_data({**parsed, "ends": [end]}, total_s=total_s)


def scene_numbers(count: int, skip: Any) -> list[int]:
    """Scene number (1-based) of each piece: in order, jumping the skipped scenes."""
    sk = set(parse_skip(skip))
    out, n = [], 1
    while len(out) < max(0, int(count)):
        if n not in sk:
            out.append(n)
        n += 1
    return out


def build_slices(
    total_s: float,
    track_data: Any,
    role: str = DEFAULT_ROLE,
    under_vol: int = DEFAULT_UNDER_VOL,
    skip_scenes: Any = "",
    fade_out: int = 0,
    fade_in: int = 0,
) -> list[dict[str, Any]]:
    """The finished pieces -> ordered slice dicts for director_run (scene_n, times, note, mode, gain, fades).
    The waiting piece and everything after the last end are not sent: those Scenes stay untouched."""
    parsed = parse_track_data(track_data, total_s=total_s)
    g = role if role in ROLES else ({"Exclusive": "Guide", "Shared": "Under"}.get(role) or DEFAULT_ROLE)
    skip = parse_skip(skip_scenes)
    sk = set(skip)
    nums = scene_numbers(len(parsed["ends"]), skip)
    gain = _clamp(float(under_vol if under_vol is not None else DEFAULT_UNDER_VOL), 0.0, 100.0) / 100.0
    f_out = _clamp(float(fade_out or 0), 0.0, 50.0) / 100.0
    f_in = _clamp(float(fade_in or 0), 0.0, 50.0) / 100.0
    global_enh = bool(parsed["enhance_on"])
    global_focus = parsed["focus"]
    out = []
    for i, b in enumerate(parsed["ends"]):
        a = parsed["ends"][i - 1] if i else parsed["in_s"]
        meta = parsed["slices"][i]
        r = g if meta["role"] == "inherit" else meta["role"]
        enh_mode = meta["enhance"]
        enh_on = True if enh_mode == "on" else (False if enh_mode == "off" else global_enh)
        n = nums[i]
        dur = round(max(0.05, b - a), 4)
        out.append({
            "index": i,
            "scene_n": n,
            "start_s": round(float(a), 4),
            "end_s": round(float(b), 4),
            "duration_s": dur,
            "note": meta["note"],
            "role": r,
            "mode": ROLE_MODE[r],
            "enhance": enh_mode,
            "enhance_on": enh_on,
            "focus": meta["focus"] or global_focus,
            "seen": meta["seen"],
            "gain": round(gain, 4),
            "fade_out_s": round(dur * f_out, 4) if (n + 1) in sk else 0.0,   # the music stops for a skipped scene
            "fade_in_s": round(dur * f_in, 4) if (n - 1) in sk else 0.0,     # ... and comes back after it
        })
    return out


def compute_peaks(waveform: torch.Tensor, bars: int = 240) -> list[float]:
    """Downsample waveform peak amplitudes to `bars` normalized floats in [0.0, 1.0]."""
    channels = waveform.detach().float().cpu()
    if channels.ndim == 3:
        channels = channels[0]
    levels = torch.nan_to_num(channels, nan=0.0, posinf=1.0, neginf=-1.0).abs()
    mono = levels.amax(dim=0) if levels.ndim == 2 else levels.flatten()
    n = int(mono.numel())
    bars = max(8, int(bars))
    if n == 0:
        return [0.0] * bars
    step = max(1, n // bars)
    peaks = []
    for i in range(bars):
        a = min(n - 1, int(i * n / bars))
        b = min(n, max(a + 1, int((i + 1) * n / bars)))
        peaks.append(float(mono[a:b].max().item()))
    top = max(peaks) if peaks else 0.0
    if top > 1e-8:
        peaks = [round(p / top, 4) for p in peaks]
    else:
        peaks = [0.0] * len(peaks)
    return peaks


def split_equal(in_s: float, out_s: float, count: int) -> list[float]:
    """Return `count - 1` evenly spaced cut timestamps strictly inside (in_s, out_s)."""
    c = max(1, int(count))
    span = float(out_s) - float(in_s)
    if c <= 1 or span <= 0.1:
        return []
    return [round(float(in_s) + span * i / c, 4) for i in range(1, c)]


def auto_cut_pause(
    waveform: torch.Tensor,
    sample_rate: int,
    in_s: float,
    out_s: float,
    target_s: float = 6.0,
    min_s: float = 2.0,
    max_s: float = 14.0,
) -> list[float]:
    """Place cuts inside the quietest RMS pause valleys respecting min/max scene bounds."""
    sr = max(100, int(sample_rate))
    mono = _mono_1d(waveform)
    total_s = mono.numel() / float(sr)
    in_s = _clamp(in_s, 0.0, total_s)
    out_s = _clamp(out_s if out_s > in_s else total_s, in_s, total_s)
    if out_s - in_s <= max(min_s * 1.5, target_s * 1.25):
        return []

    hop = max(1, int(round(sr * 0.01)))  # 10 ms RMS frames
    n_frames = max(1, mono.numel() // hop)
    trimmed = mono[: n_frames * hop].view(n_frames, hop)
    rms = torch.sqrt((trimmed * trimmed).mean(dim=1) + 1e-12)
    # Smooth over ~150 ms so single-sample dips don't win over real pauses
    win = min(15, rms.numel())
    if win >= 3:
        pad = win // 2
        padded = torch.nn.functional.pad(rms.view(1, 1, -1), (pad, pad), mode="replicate")
        smooth = torch.nn.functional.avg_pool1d(padded, kernel_size=win, stride=1).view(-1)[: rms.numel()]
    else:
        smooth = rms
    peak = max(1e-6, float(smooth.max().item()))
    norm_rms = smooth / peak

    cuts: list[float] = []
    cur = float(in_s)
    stop_span = max(float(max_s), float(target_s) * 1.25)
    while out_s - cur > stop_span:
        lo_t = cur + float(min_s)
        hi_t = min(out_s - float(min_s), cur + float(max_s))
        if hi_t <= lo_t + 0.05:
            break
        lo_i = max(0, min(norm_rms.numel() - 1, int(round(lo_t / 0.01))))
        hi_i = max(lo_i + 1, min(norm_rms.numel(), int(round(hi_t / 0.01)) + 1))
        seg = norm_rms[lo_i:hi_i]
        times = torch.arange(lo_i, hi_i, dtype=torch.float32) * 0.01
        goal = min(hi_t, max(lo_t, cur + float(target_s)))
        score = seg + 1e-3 * ((times - goal) ** 2)
        best_i = lo_i + int(torch.argmin(score).item())
        cut_t = round(best_i * 0.01, 4)
        cuts.append(cut_t)
        cur = cut_t
    return cuts


def auto_cut_beat(
    waveform: torch.Tensor,
    sample_rate: int,
    in_s: float,
    out_s: float,
    target_s: float = 6.0,
    min_s: float = 2.0,
    max_s: float = 14.0,
) -> list[float]:
    """Place cuts on strong onset/beat energy peaks near target_s using pure PyTorch rFFT."""
    sr = max(100, int(sample_rate))
    mono = _mono_1d(waveform)
    total_s = mono.numel() / float(sr)
    in_s = _clamp(in_s, 0.0, total_s)
    out_s = _clamp(out_s if out_s > in_s else total_s, in_s, total_s)
    if out_s - in_s <= max(min_s * 1.5, target_s * 1.25):
        return []

    hop = max(1, int(round(sr * 0.01)))  # 10 ms frames
    win_n = max(64, int(round(sr * 0.025)))
    if mono.numel() < win_n:
        return split_equal(in_s, out_s, max(1, int(round((out_s - in_s) / max(1.0, target_s)))))

    frames = mono.unfold(0, win_n, hop)
    hann = torch.hann_window(win_n, dtype=frames.dtype)
    mag = torch.fft.rfft(frames * hann, dim=-1).abs()
    flux = torch.zeros(mag.shape[0], dtype=torch.float32)
    if mag.shape[0] > 1:
        diff = torch.clamp(mag[1:] - mag[:-1], min=0.0)
        flux[1:] = diff.mean(dim=-1)
    top = max(1e-6, float(flux.max().item()))
    onset = flux / top

    cuts: list[float] = []
    cur = float(in_s)
    stop_span = max(float(max_s), float(target_s) * 1.25)
    while out_s - cur > stop_span:
        lo_t = cur + float(min_s)
        hi_t = min(out_s - float(min_s), cur + float(max_s))
        if hi_t <= lo_t + 0.05:
            break
        lo_i = max(0, min(onset.numel() - 1, int(round(lo_t / 0.01))))
        hi_i = max(lo_i + 1, min(onset.numel(), int(round(hi_t / 0.01)) + 1))
        seg = onset[lo_i:hi_i]
        times = torch.arange(lo_i, hi_i, dtype=torch.float32) * 0.01
        goal = min(hi_t, max(lo_t, cur + float(target_s)))
        score = seg - 0.02 * ((times - goal) ** 2)
        best_i = lo_i + int(torch.argmax(score).item())
        cut_t = round(best_i * 0.01, 4)
        cuts.append(cut_t)
        cur = cut_t
    return cuts


def _resolve_input_audio(rel_path: str) -> str:
    clean = str(rel_path or "").strip()
    if not clean:
        raise ValueError("No audio file selected.")
    try:
        import folder_paths
        base = folder_paths.get_input_directory()
    except Exception:
        base = ""
    candidates = [os.path.join(base, clean), os.path.join(base, "succy", clean)] if base else [clean]
    if os.path.isabs(clean):
        candidates.insert(0, clean)
    for path in candidates:
        real = os.path.realpath(path)
        if base:                                                  # D-683: inside ComfyUI's input folder only, absolute paths too
            real_base = os.path.realpath(base)
            if not (real == real_base or real.startswith(real_base + os.sep)):
                continue
        if os.path.isfile(real):
            return real
    raise FileNotFoundError(f"Audio file not found in ComfyUI input: {clean}")


def decode_audio_file(rel_path: str) -> tuple[torch.Tensor, int]:
    """Decode local audio file to [1, C, S] float32 waveform + sample_rate."""
    path = _resolve_input_audio(rel_path)
    try:
        import av
        container = av.open(path)
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream in {rel_path}")
        chunks = []
        sr = int(stream.rate or 44100)
        # PLANAR ("fltp") on purpose: packed "flt" stereo comes out of to_ndarray() as ONE interleaved row [1, 2*S],
        # which read as mono doubles the length and plays the song at half speed (her Run, 03/12: slow-motion music).
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="stereo", rate=sr)
        frames_in = list(container.decode(stream)) + [None]     # None = flush what the resampler still holds
        for frame in frames_in:
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()                           # [2, n]
                chunks.append(torch.from_numpy(arr.copy()).float())
        container.close()
        if not chunks:
            raise ValueError(f"Empty audio file: {rel_path}")
        wave_2d = torch.cat(chunks, dim=-1)
        if wave_2d.ndim == 1:
            wave_2d = wave_2d.unsqueeze(0)
        return wave_2d.unsqueeze(0), sr
    except ImportError:
        pass

    try:
        import torchaudio
        w, sr = torchaudio.load(path)
        if w.ndim == 2:
            w = w.unsqueeze(0)
        return w.float(), int(sr)
    except Exception:
        pass

    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        t = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768.0
    elif sampwidth == 4:
        t = torch.frombuffer(bytearray(raw), dtype=torch.int32).float() / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV bit depth ({sampwidth * 8}-bit) for {rel_path}")
    t = t.view(-1, n_ch).transpose(0, 1).unsqueeze(0).contiguous()
    return t, int(sr)


def encode_wav_bytes(waveform: torch.Tensor, sample_rate: int) -> bytes:
    """Encode [B, C, S] float waveform to PCM-16 WAV bytes in RAM."""
    w = waveform.detach().float().cpu()
    if w.ndim == 3:
        w = w[0]
    elif w.ndim == 1:
        w = w.unsqueeze(0)
    pcm = (w.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).transpose(0, 1).contiguous()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(int(w.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.numpy().tobytes())
    return buf.getvalue()


def _temp_dir() -> str:
    try:
        import director_llm
        sub = os.path.join(director_llm.user_dir("director", "media"), "track")
    except Exception:
        try:
            import folder_paths
            sub = os.path.join(folder_paths.get_user_directory(), "succy", "director", "media", "track")
        except Exception:
            sub = os.path.join(tempfile.gettempdir(), "succy_track")
    os.makedirs(sub, exist_ok=True)
    return sub


def write_temp_wav(waveform: torch.Tensor, sample_rate: int, tag: str) -> str:
    """Write cached WAV inside Director media folder (user/succy/director/media/track, D-462 compliant); returns absolute path."""
    path = os.path.join(_temp_dir(), f"track_{tag[:16]}.wav")
    if not os.path.isfile(path):
        data = encode_wav_bytes(waveform, sample_rate)
        with open(path, "wb") as f:
            f.write(data)
    return path


def cache_wired_audio(node_id: str, waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    """Store wired AUDIO in bounded RAM cache for live waveform/player inspection."""
    nid = str(node_id or "default")
    w_cpu = waveform.detach().float().cpu()
    sr = max(1, int(sample_rate))
    dur = round(w_cpu.shape[-1] / float(sr), 4)
    peaks = compute_peaks(w_cpu, bars=1200)
    entry = {"waveform": w_cpu, "sample_rate": sr, "duration_s": dur, "peaks": peaks}
    with _LOCK:
        _WIRED_CACHE[nid] = entry
        _WIRED_CACHE.move_to_end(nid)
        while len(_WIRED_CACHE) > _WIRED_MAX:
            _WIRED_CACHE.popitem(last=False)
    return entry


def get_cached_wired(node_id: str) -> dict[str, Any] | None:
    with _LOCK:
        return _WIRED_CACHE.get(str(node_id or "default"))


def source_hash(waveform: torch.Tensor, sample_rate: int, extra: str = "") -> str:
    w = waveform.detach().float().cpu()
    buf = w.contiguous().numpy().tobytes()
    h = hashlib.sha1()
    h.update(f"{tuple(w.shape)}:{sample_rate}:{extra}".encode("utf-8"))
    h.update(buf)
    return h.hexdigest()[:16]


def register_routes() -> None:
    """Attach /succy/track/analyze and /succy/track/audio to ComfyUI PromptServer when running."""
    global _ROUTES_DONE
    if _ROUTES_DONE:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return

    ps = getattr(PromptServer, "instance", None)
    if ps is None or getattr(ps, "routes", None) is None:
        return
    _ROUTES_DONE = True

    @ps.routes.post("/succy/track/analyze")
    async def track_analyze(request):
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        try:
            body = await request.json()
        except Exception:
            body = {}
        import asyncio
        return await asyncio.to_thread(_analyze, body if isinstance(body, dict) else {})

    def _analyze(body):                      # off the server's loop: decoding a long song must not freeze ComfyUI
        action = str(body.get("action") or "peaks")
        node_id = str(body.get("node_id") or "")
        file_rel = str(body.get("file") or "")
        try:
            cached = get_cached_wired(node_id) if node_id else None
            if cached is not None and not file_rel:
                wave_t, sr = cached["waveform"], cached["sample_rate"]
            elif file_rel:
                wave_t, sr = decode_audio_file(file_rel)
            elif cached is not None:
                wave_t, sr = cached["waveform"], cached["sample_rate"]
            else:
                return web.json_response({"ok": False, "error": "No audio file or cached wired audio yet."})

            total_s = round(wave_t.shape[-1] / float(sr), 4)
            in_s = float(body.get("in_s") or 0.0)
            out_s = float(body.get("out_s") or total_s)
            if out_s <= in_s:
                out_s = total_s

            cuts: list[float] | None = None
            if action == "pause":
                cuts = auto_cut_pause(
                    wave_t, sr, in_s, out_s,
                    target_s=float(body.get("target_s") or 6.0),
                    min_s=float(body.get("min_s") or 2.0),
                    max_s=float(body.get("max_s") or 14.0),
                )
            elif action == "beat":
                cuts = auto_cut_beat(
                    wave_t, sr, in_s, out_s,
                    target_s=float(body.get("target_s") or 6.0),
                    min_s=float(body.get("min_s") or 2.0),
                    max_s=float(body.get("max_s") or 14.0),
                )
            elif action == "equal":
                cuts = split_equal(in_s, out_s, int(body.get("count") or 2))

            peaks = compute_peaks(wave_t, bars=max(16, min(4000, int(body.get("bars") or 240))))
            return web.json_response({
                "ok": True,
                "duration_s": total_s,
                "sample_rate": int(sr),
                "peaks": peaks,
                **({"cuts": cuts} if cuts is not None else {}),
            })
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    @ps.routes.get("/succy/track/audio")
    async def track_audio(request):
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        nid = str(request.query.get("node_id") or "")
        cached = get_cached_wired(nid)
        if cached is None:
            return web.Response(status=404, text="No cached wired audio")
        wav_bytes = encode_wav_bytes(cached["waveform"], cached["sample_rate"])
        return web.Response(body=wav_bytes, content_type="audio/wav")
