# ====================================================================== #
#  director_media.py — ComfyUI media -> files on disk, by content        #
#  (D-415, moved here in D-416: the Character and the Scene both use     #
#  it). Same picture = same PNG = same hash = same cache, every Run.     #
#    save_images(IMAGE batch, folder)   one PNG per picture              #
#    save_voices(AUDIO, folder)         one WAV per item of the batch    #
#    trim_of(VIDEO)                     its trim {in_s, out_s}           #
#    video_length(path, in_s, out_s)    the seconds of its own frames    #
#    clip_of(VIDEO)                     a VIDEO loaded from a file ->    #
#                                       {file, hash, has_sound?, dur_s?} #
#    clip_seconds(path)                 a clip's frame duration    #
#    wav_piece(path, start, dur, dir)   D-467: the part of a WAV a scene #
#                                       uses (what the ✨ hears)          #
#    sound_onset(path)                  D-572: when the loud event of a  #
#                                       sound file starts (an FX)        #
#  numpy + PIL only (no torch import: a tensor is read with .detach()).  #
#  Nothing is ever written twice. She hates repeating herself.           #
# ====================================================================== #
from functools import lru_cache
import hashlib
import io
import os

import av

import director_llm as L


def _np(t):
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else t


def keep(data, ext, folder):
    """Bytes -> a file named by their hash (written once) -> {file, hash}."""
    h = hashlib.sha1(data).hexdigest()[:16]
    path = os.path.join(folder, h + ext)
    if not os.path.isfile(path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return {"file": path, "hash": h}


def save_images(images, folder):
    """IMAGE batch [N, H, W, C] (floats 0..1) -> one PNG per picture, by content."""
    import numpy as np
    from PIL import Image
    if images is None:
        return []
    a = _np(images)
    a = a if a.ndim == 4 else a[None]
    out = []
    for i in range(a.shape[0]):
        px = np.clip(np.asarray(a[i], dtype=np.float32), 0.0, 1.0)
        if px.shape[-1] == 1:
            px = np.repeat(px, 3, axis=-1)
        buf = io.BytesIO()
        Image.fromarray((px[..., :3] * 255.0 + 0.5).astype(np.uint8)).save(buf, "PNG")
        out.append(dict(keep(buf.getvalue(), ".png", folder), w=px.shape[1], h=px.shape[0]))
    return out


def save_voices(audio, folder):
    """AUDIO {waveform [B, C, N], sample_rate} -> one WAV per item of the batch, by content (+ its length in seconds)."""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return []
    w = _np(audio["waveform"])
    w = w if w.ndim == 3 else w[None]
    rate = int(audio.get("sample_rate") or 44100)
    return [{**keep(L.wav_from_samples(w[i], rate), ".wav", folder), "dur_s": round(w.shape[-1] / float(rate), 4)}
            for i in range(w.shape[0])]


def clip_of(video):
    """A ComfyUI VIDEO loaded from a file -> {file, hash, dur_s?} (hash = size + its first 4 MB: never the whole clip read).
    A video that is not a file (made in the graph) -> None: the face says it."""
    src = getattr(video, "get_stream_source", None)
    try:
        path = src() if callable(src) else None
    except Exception:
        path = None
    if not isinstance(path, str) or not os.path.isfile(path):
        return None
    return {"file": path, "hash": _hash_big(path), **video_metadata(path)}


def trim_of(video):
    """The cut a VIDEO carries (a trim node before the Scene) -> {in_s, out_s} in the file's seconds, {} when it is whole. Only
    an Edit source reads it (D-749): a reference clip is read as before."""
    window = getattr(video, "get_active_trim_window", None)
    if not callable(window):
        return {}
    start, dur = window() or (0, None)
    start = start or 0
    if not start and not dur:
        return {}
    return {"in_s": round(float(start), 6), **({"out_s": round(float(start + dur), 6)} if dur else {})}


def video_metadata(path, in_s=None, out_s=None):
    """Count exactly the packets the decoder sees, without decoding images. Container duration can include an audio tail."""
    try:
        stat = os.stat(path)
        return dict(_probe(path, stat.st_mtime_ns, stat.st_size, in_s, out_s))
    except OSError:
        return {}


def is_gif(path):
    return str(path or "").lower().endswith(".gif")


def is_animated_gif(path):
    """True when `path` is a multi-frame GIF (> 1 frame)."""
    if not is_gif(path):
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            return bool(getattr(im, "n_frames", 1) > 1)
    except Exception:
        return False


def _probe_gif(path, in_s, out_s):
    """Animated GIF -> {has_sound: False, frames, fps, w, h, dur_s}; static 1-frame GIF -> {}."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            n_frames = int(getattr(im, "n_frames", 1) or 1)
            if n_frames <= 1:
                return {}
            w, h = im.size
            start = max(0.0, float(in_s or 0.0))
            end = float(out_s) if out_s is not None else None
            t = 0.0
            sel_frames = 0
            sel_dur = 0.0
            for i in range(n_frames):
                im.seek(i)
                ms = im.info.get("duration", 0)
                d = (float(ms) / 1000.0) if (ms and float(ms) > 0) else 0.1
                t0, t1 = t, t + d
                t = t1
                if end is not None and t0 >= end - 1e-9:
                    break
                ov_start = max(t0, start)
                ov_end = min(t1, end) if end is not None else t1
                if ov_end > ov_start + 1e-9:
                    sel_frames += 1
                    sel_dur += ov_end - ov_start
            if sel_frames <= 0 or sel_dur <= 0.0:
                return {"has_sound": False, "frames": 0, "fps": 0.0, "w": int(w), "h": int(h), "dur_s": 0.0}
            return {
                "has_sound": False,
                "frames": sel_frames,
                "fps": round(sel_frames / sel_dur, 4),
                "w": int(w),
                "h": int(h),
                "dur_s": round(sel_dur, 6),
            }
    except Exception:
        return {}


@lru_cache(maxsize=128)
def _probe(path, mtime_ns, size, in_s, out_s):
    # The Scene, Director and face use the same measurement. A replacement or a new trim gets its own entry.
    if is_gif(path):
        return _probe_gif(path, in_s, out_s)
    try:
        with av.open(path) as c:
            meta = {"has_sound": bool(c.streams.audio)}
            st = c.streams.video[0] if c.streams.video else None
            if st is None or not st.average_rate:
                return meta
            start = float(in_s or 0)
            a = int(start / st.time_base)
            b = int(float(out_s) / st.time_base) if out_s is not None else None
            if a:
                c.seek(a, stream=st)
            n = sum(1 for p in c.demux(st) if p.pts is not None and p.pts >= a and (b is None or p.pts < b) and not p.is_discard)
            return {**meta, "frames": n, "fps": float(st.average_rate), "w": st.width, "h": st.height,
                    "dur_s": n / float(st.average_rate)}
    except (av.error.FFmpegError, OSError):
        return {}


def video_length(path, in_s=None, out_s=None):
    """D-749: the seconds of the video frames inside the trim."""
    return video_metadata(path, in_s, out_s).get("dur_s")


# ---------------------------------------------------------------- the drawer's files (D-421) ----------------------------------
VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")


def input_path(rel, base):
    """A drawer file ("succy/x.png", relative to ComfyUI's input folder) -> its real path, or None when it is missing or tries to
    climb out of the folder (a workflow is never trusted to name a path)."""
    rel = str(rel or "").replace("\\", "/").strip()
    if not rel or rel.startswith("/") or ".." in rel.split("/") or ":" in rel:
        return None
    root = os.path.realpath(base)
    path = os.path.realpath(os.path.join(root, rel))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        return None
    return path


def _hash_big(path):
    """size + the first 4 MB: a clip is never read whole (same rule as clip_of)."""
    h = hashlib.sha1(str(os.path.getsize(path)).encode())
    with open(path, "rb") as f:
        h.update(f.read(4 << 20))
    return h.hexdigest()[:16]


def _sound_of(path):
    """Compatibility for callers needing only the audio flag."""
    meta = video_metadata(path)
    return {"has_sound": meta["has_sound"]} if "has_sound" in meta else {}


def clip_seconds(path):
    return video_length(path)


def from_input(rel, kind, base, folder):
    """A file she dropped in the drawer -> {file, hash[, dur_s]} like the sockets give, or None (missing / unsafe name).
    Pictures and voices are copied once, by content, next to the socket ones (same picture = same cache); a clip stays where
    it is (big), hashed by size + head."""
    path = input_path(rel, base)
    if not path:
        return None
    ext = os.path.splitext(path)[1].lower()
    if kind == "clip" or ext in VIDEO_EXT or (ext == ".gif" and is_animated_gif(path)):
        return {"file": path, "hash": _hash_big(path), **video_metadata(path)}
    with open(path, "rb") as f:
        data = f.read()
    out = keep(data, os.path.splitext(path)[1].lower() or ".bin", folder)
    if kind == "image":
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as photo:
                # Match load_picture's EXIF transpose without decoding another full frame.
                w, h = photo.size
                if photo.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
                out.update(w=w, h=h)
        except (OSError, ValueError, SyntaxError):
            pass  # The usual loader handles unreadable files.
    elif kind == "voice" and path.lower().endswith(".wav"):
        try:
            import wave
            with wave.open(io.BytesIO(data)) as w:
                out["dur_s"] = round(w.getnframes() / float(w.getframerate() or 1), 4)
        except Exception:
            pass
    elif kind == "voice":                   # row_s (the row's own, saved by the browser, wins): Fit and R37 only
        try:
            with av.open(io.BytesIO(data)) as c:
                if c.duration:
                    out["row_s"] = round(c.duration / av.time_base, 4)
        except av.error.FFmpegError:
            pass                            # unreadable = length unknown, said by Fit
    return out


def wav_piece(path, start, dur, folder):
    """D-467 (her 14/11: the ✨ timed the whole file from 0, the scene starts later): a WAV -> the WAV of [start, start + dur]
    (frames copied as they are, stdlib only), kept by content -> its path. Not a WAV / unreadable / nothing left -> None: the
    caller sends the whole file and says from where to count."""
    import wave
    if not str(path or "").lower().endswith(".wav"):
        return None
    try:
        with wave.open(path, "rb") as w:
            rate, total = w.getframerate() or 1, w.getnframes()
            a = min(total, max(0, int(round(float(start or 0.0) * rate))))
            n = min(total - a, max(0, int(round(float(dur) * rate))))
            if n <= 0:
                return None
            w.setpos(a)
            frames, params = w.readframes(n), w.getparams()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as o:
            o.setparams(params)
            o.writeframes(frames)
        return keep(buf.getvalue(), ".wav", folder)["file"]
    except (OSError, EOFError, wave.Error):
        return None


ONSET_WIN_S = 0.02        # D-572: 20 ms windows
ONSET_RATIO = 0.35        # the event starts at the first window this loud, measured against the loudest one


def onset_of(samples, rate):
    """D-572 (her fart at 1.25 s of the file, heard over huudis' line): mono samples (any sequence of floats) -> the second
    the loud event starts: the first 20 ms window whose RMS reaches 35% of the loudest window's. None for silence / nothing."""
    import numpy as np
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    win = max(1, int(round(float(rate) * ONSET_WIN_S)))
    n = x.shape[0] // win
    if n < 1:
        return None
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1))
    peak = float(rms.max())
    if peak < 1e-4:
        return None
    first = int(np.argmax(rms >= peak * ONSET_RATIO))
    return round(first * win / float(rate), 3)


def _wav_mono(path):
    import wave
    import numpy as np
    with wave.open(path, "rb") as w:
        rate, ch, width, n = w.getframerate() or 1, w.getnchannels() or 1, w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        return None, rate
    return x.reshape(-1, ch).mean(axis=1), rate


def loud_end(samples, rate):
    """The second a sound is over: the end of its last 10 ms window over a tenth of its peak (h3_render.loud_span's measure)."""
    import numpy as np
    x = np.abs(np.asarray(samples, dtype=np.float64).reshape(-1))
    win = max(1, int(rate) // 100)
    env = np.pad(x, (0, -x.shape[0] % win)).reshape(-1, win).max(axis=1)
    if not env.size or env.max() <= 0:
        return None
    return round(min(x.shape[0], (int(np.nonzero(env > 0.1 * env.max())[0][-1]) + 1) * win) / float(rate), 3)


def sound_onset(path, measure=onset_of):
    """D-572: a sound file -> onset_of() its samples, or None (unreadable: the old placement stays). WAV with the stdlib;
    MP3 / M4A / the rest through ComfyUI's own loader, only inside ComfyUI. Never stops a Run."""
    try:
        if str(path or "").lower().endswith(".wav"):
            x, rate = _wav_mono(path)
        else:
            from comfy_extras.nodes_audio import load as load_audio
            w, rate = load_audio(path)
            x = _np(w).reshape(w.shape[0], -1).mean(axis=0) if len(w.shape) > 1 else _np(w)
        return measure(x, rate) if x is not None else None
    except Exception:
        return None
