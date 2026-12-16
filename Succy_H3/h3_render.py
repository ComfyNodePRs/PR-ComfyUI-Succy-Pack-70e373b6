# ====================================================================== #
#  h3_render.py — the H3 Director's hands: one segment, really (S5)      #
#  The backend the Scene Run adapter drives. For one planned segment: the model with    #
#  its LoRAs / Turbo / shift, the conditioning (Reference / First-Last / #
#  Text only via h3_core), the Attach (Last frame, + sound, Carry clip,  #
#  Latent relay), the Guides, the Soundtrack slice, ComfyUI's own        #
#  sampler, the decode, the cut at the head, and the take on disk:       #
#    video.mp4 (what she keeps, with its sound) · last.png (lossless,    #
#    for Last frame) · tail.latent (the last 22 frames, still latent,    #
#    for Latent relay). assemble() glues the chosen takes into IMAGE +   #
#  AUDIO. Reuses: common_ksampler, VAEDecode, vae_decode_audio, Load     #
#  Audio's reader, LoraLoaderModelOnly, comfy_api video, succy_image.    #
#  Only ComfyUI runs this file (torch): the adapter is the tested part.       #
#  Lights, camera, darling: she only does it once per key.              #
# ====================================================================== #
import hashlib
import json
import math
import os
from collections import OrderedDict
from fractions import Fraction

import torch

from _succy_common import say, trace   # D-699: chatter and SUCCY_* lines only when asked for

try:
    import h3_core as core
    import h3_plan as P
except ImportError:                         # pragma: no cover
    from . import h3_core as core           # type: ignore
    from . import h3_plan as P              # type: ignore

FILES = ("video.mp4", "last.png", "tail.latent")
MEDIA_CAP = 24                              # loaded Cast media kept during ONE Run (cleared at the end)


def _media_roots():
    """Where a Cast file may live by its FULL path: the Director's media folder (user/succy/director/media, where the Character
    and the Scene keep pictures and voices) and ComfyUI's input folder (a drawer clip stays there). Nowhere else (D-462)."""
    roots = []
    try:
        import director_llm
        roots.append(director_llm.user_dir("director", "media"))
    except Exception:
        pass
    try:
        import folder_paths
        roots.append(folder_paths.get_input_directory())
    except Exception:
        pass
    return [os.path.realpath(r) for r in roots]


def _input_path(name):
    """A Cast file -> its real path. The old H3 Director keeps names inside the input folder; the Director's wire keeps full
    paths (D-415): those are taken only inside _media_roots(), a workflow never names a path anywhere else."""
    if os.path.isabs(str(name)):
        path = os.path.realpath(str(name))
        if os.path.isfile(path) and any(path.startswith(r + os.sep) for r in _media_roots()):
            return path
        raise FileNotFoundError(f"[Succy] file '{name}' not found (or outside the Director's media / input folder). "
                                "Load it again on its Character / Scene.")
    from _succy_image import input_path
    return input_path(name, "file")


def _gif_rgb(im):
    from PIL import Image
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _gif_duration(path):
    from PIL import Image
    with Image.open(path) as im:
        n = int(getattr(im, "n_frames", 1) or 1)
        if n <= 1:
            return None
        total = 0.0
        for i in range(n):
            im.seek(i)
            ms = im.info.get("duration", 0)
            total += (float(ms) / 1000.0) if (ms and float(ms) > 0) else 0.1
        return round(total, 6)


def probe(name):
    """A Cast clip / sound in the input folder -> {dur_s, has_sound} (PyAV, header only: no decoding)."""
    path = _input_path(name)
    if str(path).lower().endswith(".gif"):
        return {"dur_s": _gif_duration(path), "has_sound": False}
    import av
    with av.open(path) as c:
        dur = float(c.duration) / 1e6 if c.duration else None
        if dur is None:
            s = (c.streams.video or c.streams.audio or [None])[0]
            dur = float(s.duration * s.time_base) if s is not None and s.duration else None
        return {"dur_s": dur, "has_sound": bool(c.streams.audio)}


def hasher(name):
    import h3_takes
    return h3_takes.file_hash(_input_path(name))


def fingerprint(model, clip, vae, audio_vae):
    """FALLBACK only (no prompt to read, see h3_run.wired_from_prompt): the models' classes, configs and patch counts.
    No weights (D-394: values read from memory changed between Runs under dynamic VRAM loading). Best effort."""
    parts = []
    for name, obj in (("model", model), ("clip", clip), ("vae", vae), ("audio_vae", audio_vae)):
        try:
            inner = getattr(obj, "model", None) or getattr(obj, "cond_stage_model", None) or getattr(obj, "first_stage_model", None)
            cfg = getattr(getattr(inner, "model_config", None), "unet_config", None)
            patches = getattr(obj, "patches", None) or {}
            parts.append([name, type(inner).__name__, json.dumps(cfg, sort_keys=True, default=str), len(patches)])
        except Exception as e:                                   # never stops a Run: it only weakens the cache
            parts.append([name, type(obj).__name__, f"?{type(e).__name__}"])
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:12]


def _video_api():
    from comfy_api.latest import InputImpl, Types
    return InputImpl, Types


def _read_gif_video(path, start=0.0, duration=0.0):
    """An animated GIF -> (frames [N,H,W,3] float32 0..1 at 24 fps, None)."""
    import numpy as np
    from PIL import Image
    fps = float(core.const("FPS"))
    start_s = max(0.0, float(start or 0.0))
    dur_req = float(duration or 0.0)
    end_s = (start_s + dur_req) if dur_req > 0.0 else None
    frames_u8, ends = [], []
    with Image.open(path) as im:
        n_frames = int(getattr(im, "n_frames", 1) or 1)
        t = 0.0
        for i in range(n_frames):
            im.seek(i)
            im.load()
            ms = im.info.get("duration", 0)
            d = (float(ms) / 1000.0) if (ms and float(ms) > 0) else 0.1
            t0, t1 = t, t + d
            t = t1
            if end_s is not None and t0 >= end_s - 1e-9:
                break
            if t1 <= start_s + 1e-9:
                continue
            frames_u8.append(np.asarray(_gif_rgb(im), dtype=np.uint8))
            ends.append(min(t1, end_s) if end_s is not None else t1)
    if not frames_u8:
        raise ValueError(f"[Succy H3] GIF '{path}' has no frames in [{start_s}, {end_s}]")
    sel_dur = max(0.0, ends[-1] - start_s)
    n_out = max(1, int(round(sel_dur * fps)))
    sampled = []
    j, last_j = 0, len(frames_u8) - 1
    for k in range(n_out):
        tk = start_s + k / fps
        while j < last_j and ends[j] <= tk + 1e-9:
            j += 1
        sampled.append(frames_u8[j])
    arr = np.stack(sampled, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr), None


def _read_video(path, start=0.0, duration=0.0):
    """A video file -> (frames [N,H,W,3] at 24 fps, AUDIO or None)."""
    if str(path or "").lower().endswith(".gif"):
        return _read_gif_video(path, start=start, duration=duration)
    InputImpl, _T = _video_api()
    comp = InputImpl.VideoFromFile(path, start_time=float(start or 0.0), duration=float(duration or 0.0)).get_components()
    frames = comp.images[..., :3]
    fr = float(comp.frame_rate) if comp.frame_rate else 24.0
    fps = core.const("FPS")
    if frames.shape[0] > 1 and abs(fr - fps) > 0.01:            # H3 counts frames at 24 fps
        n = max(1, int(round(frames.shape[0] * fps / fr)))
        idx = (torch.arange(n, dtype=torch.float64) * fr / fps).round().long().clamp(max=frames.shape[0] - 1)
        frames = frames[idx]
    audio = comp.audio
    return frames, (dict(audio) if audio is not None else None)


def _clip_sound(path, start, seconds):
    """D-751: a clip's own sound from the frame the scene starts on (the first one at `start`, as _read_video picks it), exactly
    `seconds` long: cut, or silence after its end. Its pictures are not kept. None = no audio stream it can decode."""
    import av
    with av.open(path) as c:
        video = c.streams.video[0]
        audio = next((s for s in reversed(c.streams.audio) if s.codec_context is not None), None)
        if audio is None:
            return None
        first = int(float(start or 0.0) / video.time_base)
        if first:
            c.seek(first, stream=video)
        resampler = av.AudioResampler(format="fltp")
        origin, t0, n, parts = None, None, 0, []
        for packet in c.demux(video, audio):
            if packet.stream.type == "video":
                if origin is None:
                    origin = next((f.time for f in packet.decode() if f.pts >= first), None)
                continue
            for f in (x for raw in packet.decode() for x in resampler.resample(raw)):
                t0 = f.time if t0 is None else t0
                parts.append(torch.from_numpy(f.to_ndarray()))
                n, sr = n + f.samples, f.sample_rate
            if origin is not None and t0 is not None and t0 + n / sr >= origin + seconds:
                break
    if not parts or origin is None:
        return None
    w, at = torch.cat(parts, dim=-1)[None], int(round((origin - t0) * sr))
    w = w[..., at:] if at >= 0 else torch.nn.functional.pad(w, (-at, 0))
    want = int(round(float(seconds) * sr))
    return {"waveform": torch.nn.functional.pad(w[..., :want], (0, max(0, want - w.shape[-1]))).contiguous(), "sample_rate": sr}


VOICE_RMS = 0.1          # D-528: a voice reference at a speaking level (her file measured RMS 0.012, the others ~0.1)


def _voice_level(audio):
    """D-528: a voice sample brought to VOICE_RMS (peak kept under 0.99) before H3 hears it: a whisper-quiet file barely
    shapes the timbre. Only the reference copy: her file on disk is never touched."""
    if audio is None:
        return None
    try:
        w = audio["waveform"]
        rms = float(w.float().pow(2).mean().sqrt())
        peak = float(w.abs().max())
        if rms < 1e-6 or peak < 1e-6:
            return audio
        g = min(VOICE_RMS / rms, 0.99 / peak)
        say(f"[Succy H3] voice reference level: RMS {rms:.4f} -> {rms * g:.4f} (x{g:.2f})")
        return {"waveform": (w * g).to(w.dtype), "sample_rate": audio["sample_rate"]}
    except Exception:                   # a level tweak never stops a render: the file goes as it is
        return audio


VOICE_PAUSE_S = 0.2          # measured on Huudis_Sample: its consonants stay under 0.13 s, the real pause lasts 0.53 s
VOICE_PAUSE_TAIL_S = 0.05    # she had cut it by hand at the pause + 0.05 s = 4.42 s


def _cut_at_pause(audio, seconds):
    """A voice sample ending mid-word (cut by the scene's length, or a shorter file that ends mid-word) -> ended at its last
    pause, never under AUDIO_REF_MIN_S. A file that already ends on a pause goes as it is. No woman likes being interrupted, darling."""
    if audio is None:
        return None
    w, sr = audio["waveform"], int(audio["sample_rate"])
    if not hasattr(w, "abs"):
        return audio
    shorter = w.shape[-1] < int(round(float(seconds) * sr)) - 1
    env, win = _envelope(w, sr)
    mute = (~(env > FX_LOUD * float(env.max()))).tolist()
    if mute[-1]:
        return audio
    need, run, cut = int(round(VOICE_PAUSE_S * sr / win)), 0, None
    for i in range(len(mute) - 1, -1, -1):
        run = run + 1 if mute[i] else 0
        if run >= need and (i == 0 or not mute[i - 1]):
            cut = i * win + int(round(VOICE_PAUSE_TAIL_S * sr))
            break
    if cut is None or cut < int(round(P.AUDIO_REF_MIN_S * sr)):
        if not shorter:
            print(f"[Succy H3] voice sample: no pause before the scene's end, cut mid-word at {w.shape[-1] / sr:.2f} s. "
                  "Trim the file at a pause to avoid it.")
        return audio
    fade = int(FX_FADE_S * sr)
    gain = torch.ones(cut, dtype=w.dtype, device=w.device)
    gain[cut - fade:] = torch.linspace(1.0, 0.0, fade, dtype=w.dtype, device=w.device)
    say(f"[Succy H3] voice sample cut at its last pause: {w.shape[-1] / sr:.2f} -> {cut / sr:.2f} s")
    return {"waveform": w[..., :cut] * gain, "sample_rate": sr}


def _cut_audio(audio, start, length=None):
    if audio is None:
        return None
    sr = int(audio["sample_rate"])
    w = audio["waveform"]
    a = max(0, int(round(float(start) * sr)))
    b = w.shape[-1] if length is None else min(w.shape[-1], a + int(round(float(length) * sr)))
    if b - a < 2:
        return None
    return {"waveform": w[..., a:b].contiguous(), "sample_rate": sr}


VOICE_CUT_TO_SCENE = True   # D-534/D-659: cutting voice reference to render_s (+ last pause) avoids gibberish/timbre drift when a sample exceeds the scene (tune: voice_cut_to_scene)
RELAY_AUDIO_WITH_OWN_VOICE = True  # D-574: fixed, NOT a knob for her (she asked them gone). D-540: True = as before (it worked in her full re-run); False = a scene with its own voice sample continues only the VIDEO tail of the relay
RELAY_TAIL_LOUD_RMS = 0.025        # PCM RMS above room tone (~0.007-0.015): speech/loud sound in the relay tail
RELAY_TAIL_LOUD_FRAMES = 4         # >= 4 loud frames (~0.17 s) + scene has its own voice -> video-only relay (keeps voice clean)
MUSIC_GAIN = 0.5          # D-522: the scene's track under H3's sound (voices, effects): half its level, never ducked


def render_stamp():
    """D-541: what conditions a take but is NOT in its key (switches read at render time, the profile's version): kept beside a
    new take, printed when the next scene continues it. Changing the key would throw her cached scenes away: this only tells."""
    try:
        import h3_profile as _prof
    except ImportError:
        try:
            from . import h3_profile as _prof   # type: ignore
        except Exception:
            _prof = None
    return {"voice_cut": bool(VOICE_CUT_TO_SCENE), "voice_rms": float(VOICE_RMS), "voice_pause": float(VOICE_PAUSE_S),
            "relay_audio": bool(RELAY_AUDIO_WITH_OWN_VOICE),
            "voice_old": bool(getattr(_prof, "VOICE_OLD_STYLE", False)) if _prof else None,
            "profile": getattr(_prof, "VERSION", None) if _prof else None}


def stamp_diff(stamp):
    """The take's stamp against today's -> ["voice_cut True->False", ...]; ["no stamp (made before D-541)"] for an old take."""
    if not isinstance(stamp, dict):
        return ["no stamp (made before D-541)"]
    now = render_stamp()
    return [f"{k} {stamp.get(k)}->{v}" for k, v in now.items() if stamp.get(k) != v]


def _rows_rms(x):
    """A latent -> RMS per step of its last axis (time), 3 decimals: a fingerprint, not a loudness."""
    try:
        f = x.float()
        sq = f * f
        dims = tuple(range(len(f.shape) - 1))
        try:
            ms = sq.mean(dim=dims)
        except TypeError:               # numpy (the bench) says axis
            ms = sq.mean(axis=dims)
        return [round(float(v) ** 0.5, 3) for v in ms.tolist()]
    except Exception:
        return []


def sound_tail_line(snd):
    """D-553: one line per Last frame + sound scene: seconds of the scene before carried vs seconds cut (the switch seen live)."""
    try:
        cut = P.TRIM / core.const("FPS")
        got = (snd["waveform"].shape[-1] / snd["sample_rate"]) if snd is not None else 0.0
        say(f"[Succy H3] Last frame + sound: carries {got:.2f} s of the scene before, the cut is {cut:.2f} s "
              f"(SOUND_TAIL_MATCH_CUT {bool(P.SOUND_TAIL_MATCH_CUT)})" + (f": {got - cut:.2f} s of it is heard again" if got > cut + 0.02 else ""))
    except Exception as e:              # a log line never stops a render
        print(f"[Succy H3] sound tail line not written ({type(e).__name__}: {e})")


def media_warnings(text, refs, images, videos, audios):
    """Compare the actual compact socket order with the planned tags before the encoder sees the prompt."""
    planned = {kind: [r for r in refs if r["kind"] == kind] for kind in ("image", "video", "audio")}
    actual = {"Picture": [], "Video": [], "Audio": []}
    for item, image in zip(planned["image"], images):
        if image is not None:
            actual["Picture"].append(item["tag"])
    for item, video in zip(planned["video"], videos):
        if video is not None and video[0] is not None:
            actual["Video"].append(item["tag"])
            if video[1] is not None:
                actual["Audio"].append(item.get("sound_tag") or "unplanned video sound")
    actual["Audio"].extend(item["tag"] for item, sound in zip(planned["audio"], audios) if sound is not None)
    warnings, available = [], set()
    for kind, received in actual.items():
        for i, tag in enumerate(received, 1):
            slot = f"<{kind} {i}>"
            available.add(slot)
            if tag != slot:
                warnings.append(f"{slot} now receives the file planned for {tag}. Check the media order.")
    outside, _ = P.protect_words(text)
    missing = {m[0] for m in P.TAG.finditer(outside)} - available
    if missing:
        warnings.append("The prompt names missing media: " + ", ".join(sorted(missing)) + ". Check the scene's files or edit the prompt.")
    return warnings


def pass_budget(videos, audios):
    samples = [v[1] for v in videos if v is not None and v[0] is not None] + list(audios)
    lengths = [a["waveform"].shape[-1] / a["sample_rate"] for a in samples
               if isinstance(a, dict) and a.get("sample_rate") and "waveform" in a]
    return P.audio_budget(lengths)


def sampler_media(scene, text, images, videos, audios):
    if scene.get("media_changed"):
        print(f"SUCCY_MEDIA scene {scene['n']}: The files or their order changed after writing. Check the scene or write it again.")
    budget = pass_budget(videos, audios)
    if budget:
        print(f"SUCCY_MEDIA scene {scene['n']}: {budget[1]}")
    for warning in media_warnings(text, scene["refs"], images, videos, audios):
        print(f"SUCCY_MEDIA scene {scene['n']}: {warning}")


def prompt_sha(text):
    """D-541: 8 hex of a scene's final prompt: two Runs side by side = the Director wrote the same words or not."""
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:8]


def relay_line(n, tail, own_voice, keep_audio, m, info=None):
    """D-541 (relay on huudis, measured not supposed): one SUCCY_RELAY line per relayed scene: who continues what, with which
    seed, and a fingerprint of the pinned tail (video mean |x|, audio latent RMS per row): two Runs side by side = same tail or
    not. A take made under other settings than today's (or before the stamp existed) gets a [Succy H3] line of its own."""
    info = dict(info or {})
    try:
        tv, ta = tail["video"], tail["audio"]
        rows = _rows_rms(ta[..., :m]) if m else []
        line = {"n": n, "own_voice": bool(own_voice), "keep_audio": bool(keep_audio), "pinned_audio_rows": m,
                "tail_video": [list(tv.shape), str(tv.dtype).replace("torch.", ""), round(float(abs(tv.float()).mean()), 4)],
                "tail_audio": [list(ta.shape), round(float((ta.float() * ta.float()).mean()) ** 0.5, 4)],
                "pinned_audio_rms": rows[:48], "seed": info.get("seed"), "prompt_sha": info.get("prompt_sha"), "prev_made": info.get("prev_made"),
                "prev_stamp": info.get("prev_stamp", "?"), "stamp_diff": stamp_diff(info["prev_stamp"]) if "prev_stamp" in info else None}
        trace("SUCCY_RELAY " + json.dumps(line, default=str))
        if line["stamp_diff"]:
            print(f"[Succy H3] scene {n} continues a take made under other settings ({', '.join(line['stamp_diff'])}): "
                  "its tail is not what today's code would hand on. Empty the memory to compare like with like.")
        return line
    except Exception as e:              # a log line never stops a render
        print(f"[Succy H3] scene {n}: SUCCY_RELAY not written ({type(e).__name__}: {e})")
        return None


def mix_under(sound, music, seconds, gain=MUSIC_GAIN):
    """D-522: the scene's own music laid under the take's sound (both cut to the kept frames) -> one AUDIO of `seconds`.
    Rate / channels / length follow the take (or the music when the take is silent); a peak over 1 is scaled down, not cut."""
    if music is None:
        return sound
    sr = int(sound["sample_rate"]) if sound is not None else int(music["sample_rate"])
    n = max(1, int(round(float(seconds) * sr)))

    def fit(a):
        w, r = a["waveform"][:1].float(), int(a["sample_rate"])
        if r != sr:
            import comfy.audio
            w = comfy.audio.resample(w, r, sr)
        w = w[:, :2] if w.shape[1] >= 2 else w.repeat(1, 2, 1)
        return w[..., :n] if w.shape[-1] >= n else torch.nn.functional.pad(w, (0, n - w.shape[-1]))
    out = fit(music) * float(gain) + (fit(sound) if sound is not None else 0.0)
    peak = float(out.abs().max()) if out.numel() else 0.0
    return {"waveform": out / peak if peak > 1.0 else out, "sample_rate": sr}


FX_FADE_S = 0.02          # in and out of the window, never a click
FX_LOUD = 0.1             # her file's core loud span = 10 ms windows over a tenth of its peak
FX_TAIL_LOUD = 0.015      # extend the window's end through the low-level audible decay tail before cutting


def _envelope(f, sr):
    """A [B,C,N] sound -> (max abs of each 10 ms window, the window in samples)."""
    win = max(1, sr // 100)
    m = f.abs().amax(dim=(0, 1))
    k = (m.shape[0] + win - 1) // win
    return torch.nn.functional.pad(m, (0, k * win - m.shape[0])).reshape(k, win).amax(dim=1), win


def loud_span(f, sr):
    """Where a sound really plays: (first, end) samples of its 10 ms windows over FX_LOUD of its peak, extended through its
    audible decay tail down to FX_TAIL_LOUD, None = silent."""
    if not f.numel():
        return None
    env, win = _envelope(f, sr)
    pk = float(env.max())
    loud = (env > FX_LOUD * pk).nonzero().flatten()
    if not loud.numel() or pk <= 0:
        return None
    hi = int(loud[-1])
    while hi + 1 < env.shape[0] and float(env[hi + 1]) > FX_TAIL_LOUD * pk:
        hi += 1
    return int(loud[0]) * win, min((hi + 1) * win, f.shape[-1])


def put_back(sound, placed, spans, head_s, seconds):
    """The take's sound (kept clock) with each window [a_s, b_s] REPLACED by her files as they were locked (`placed`; spans and
    `placed` on the render clock, whose first head_s were cut), cross-faded FX_FADE_S just outside. Elsewhere the take, sample
    for sample."""
    sr = int(sound["sample_rate"])
    n = max(1, int(round(float(seconds) * sr)))
    w = sound["waveform"][:1].float()
    base = w[..., :n] if w.shape[-1] >= n else torch.nn.functional.pad(w, (0, n - w.shape[-1]))
    f, r = placed["waveform"][:1].float(), int(placed["sample_rate"])
    if r != sr:
        import comfy.audio
        f = comfy.audio.resample(f, r, sr)
    ch = base.shape[1]
    f = f[:, :ch] if f.shape[1] >= ch else f[:, :1].repeat(1, ch, 1)
    f = f[..., int(round(float(head_s) * sr)):][..., :n]
    f = torch.nn.functional.pad(f, (0, n - f.shape[-1]))
    fade = int(FX_FADE_S * sr)
    t = torch.arange(n, dtype=base.dtype)
    g = torch.zeros(n, dtype=base.dtype)
    for a_s, b_s in spans:
        lo, hi = int(round((a_s - head_s) * sr)), int(round((b_s - head_s) * sr))
        g = torch.maximum(g, torch.minimum((t - (lo - fade - 1)) / (fade + 1), (hi + fade - t) / (fade + 1)).clamp(0.0, 1.0))
    return {"waveform": base * (1.0 - g) + f * g, "sample_rate": sr}


# Her effect's file has no ambience, so the held rows have none either: a quiet steady stretch of H3's sound goes under them (the
# same take's, else the take's of the scene before it is joined to; a take mute beside the effect borrows the stretch AND its
# level from a neighbour, joined or not: the scene before, else the one after)
BED_MIN_S = 0.2           # the shortest stretch worth repeating
BED_FLOOR = 0.001         # RMS under this (-60 dB) = H3 made nothing there: never a bed of silence
BED_LOUD = 0.02           # RMS over this (-34 dB) is not a background: a line, an effect, a loud event
BED_STEADY = 2.0          # loudest / quietest 20 ms inside a stretch
BED_NEAR_S, BED_NEAR = 0.1, 3.0     # nothing this much louder this close: a line's or an effect's edge and tail
BED_VOICED = 0.5          # a pitch this clear (70-400 Hz autocorrelation) = a voice (or a tone), not a background
BED_FADE_S = 0.03         # between the repeats
BED_AROUND_S = 1.0        # the scene's own level = its quiet moments this close to a window, before and after
RELAY_AMBIENT_CEIL_RMS = 0.005  # ambient fallback ceiling when prev scene has continuous speech without quiet gaps


def _pitched(x, sr):
    """The median, over 40 ms frames, of how strongly the wave repeats at a voice's pitch (0 = noise, 1 = a pure tone)."""
    n, hop = int(0.04 * sr), int(0.02 * sr)
    f = x.unfold(0, n, hop)
    f = f - f.mean(dim=1, keepdim=True)
    ac = torch.fft.irfft(torch.fft.rfft(f, 2 * n).abs() ** 2)[:, :n]
    lags = ac[:, int(sr / 400):int(sr / 70)] / (1.0 - torch.arange(int(sr / 400), int(sr / 70)) / n)
    return float((lags.amax(dim=1) / ac[:, 0].clamp_min(1e-12)).median())


def _bed_source(mono, sr, holes):
    """The quietest steady unvoiced stretch outside the holes -> (first, end) samples, or (None, why)."""
    step = int(0.02 * sr)
    k = mono.shape[0] // step
    rms = mono[:k * step].reshape(k, step).pow(2).mean(dim=1).sqrt()
    free = torch.ones(k, dtype=torch.bool)
    for a, b in holes:
        free[max(0, int(a * sr) // step):max(0, -(-int(b * sr) // step))] = False
    quiet = not free.any() or float(rms[free].median()) < BED_FLOOR
    size, near = int(round(BED_MIN_S / 0.02)), int(round(BED_NEAR_S / 0.02))
    good = []
    for i in range(k - size + 1):
        part = rms[i:i + size]
        if (not free[i:i + size].all() or float(part.min()) < BED_FLOOR or float(part.median()) > BED_LOUD
                or float(part.max()) > BED_STEADY * float(part.min())):
            continue
        level = float(part.median())
        around = torch.cat([rms[max(0, i - near):i][free[max(0, i - near):i]], rms[i + size:i + size + near][free[i + size:i + size + near]]])
        if around.numel() and float(around.max()) > BED_NEAR * level:
            continue
        if _pitched(mono[i * step:(i + size) * step], sr) > BED_VOICED:
            continue
        good.append((level, i))
    if not good:
        return None, ("H3 made no ambience in this take (near silence outside the effects)" if quiet else
                      f"no steady stretch of {BED_MIN_S} s outside the effects without voice, events or a level over {BED_LOUD}")
    level, i = min(good)
    starts = {j for lv, j in good if lv <= BED_STEADY * level}
    lo, hi = i, i
    while lo - 1 in starts:
        lo -= 1
    while hi + 1 in starts:
        hi += 1
    return (lo * step, (hi + size) * step), None


def _level_around(mono, sr, holes):
    """The scene's background level beside each hole -> [RMS], 0.0 = silent there (or nothing quiet to measure)."""
    step = int(0.02 * sr)
    k = mono.shape[0] // step
    rms = mono[:k * step].reshape(k, step).pow(2).mean(dim=1).sqrt()
    mid = (torch.arange(k) + 0.5) * step / sr
    free = rms <= BED_LOUD
    for a, b in holes:
        free &= (mid < a) | (mid >= b)
    out = []
    for a, b in holes:
        near = rms[free & (mid >= a - BED_AROUND_S) & (mid < b + BED_AROUND_S)]
        level = float(near.median()) if near.numel() else 0.0
        out.append(level if level >= BED_FLOOR else 0.0)
    return out


def _synth_bed(piece, n, randomize=False):
    """Extend a quiet ambient stretch `piece` [B,C,L] to length `n` with zero periodic loop/ping-pong artifacts.
    If `piece` already covers `n` (and `randomize` is False), returns it directly; otherwise synthesizes continuous stereo noise matching
    `piece`'s exact per-channel spectral envelope (EQ) and RMS via rFFT phase randomization."""
    L = int(piece.shape[-1])
    if L >= n and not randomize:
        return piece[..., :n].clone()
    import torch.nn.functional as F
    p = piece.float()
    win = torch.hann_window(L, device=p.device, dtype=p.dtype)
    mag = torch.fft.rfft(p * win, dim=-1).abs()
    fft_n = max(n, L)
    bins = fft_n // 2 + 1
    mag_full = F.interpolate(mag, size=bins, mode="linear", align_corners=True)
    gen = torch.Generator(device=p.device).manual_seed(0)
    noise = torch.randn(p.shape[0], p.shape[1], fft_n, generator=gen, device=p.device, dtype=p.dtype)
    nf = torch.fft.rfft(noise, dim=-1)
    out = torch.fft.irfft(mag_full * (nf / nf.abs().clamp_min(1e-8)), n=fft_n, dim=-1)[..., :n]
    tgt_rms = p.pow(2).mean(dim=-1, keepdim=True).sqrt()
    cur_rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    return (out * (tgt_rms / cur_rms)).to(piece.dtype)


def ambient_bed(sound, holes, ramp_s, source=None):
    """The take's sound (after put_back, kept clock) with a background ADDED under each hole [a_s, b_s] (fading over ramp_s
    outside it, as the sampler's mask did), at the level the scene has beside that hole -> (sound, {"from_s", "rms", "level"}
    or {"none": why}). Elsewhere sample for sample; nothing to lay = the very same sound; "mute" = the scene is silent there,
    no stretch would help. The stretch is the take's own, or `source` = (another take's sound, its holes). A mute scene with a
    `source` (a neighbour's take) gets the neighbour's stretch AT ITS OWN level, unless it is digital zero beside the holes
    (no sound was ever there to dress)."""
    sr, w = int(sound["sample_rate"]), sound["waveform"]
    n = w.shape[-1]
    t = torch.arange(n, dtype=w.dtype) / sr
    levels = _level_around(w[0].float().mean(dim=0), sr, [(a - ramp_s, b + ramp_s) for a, b in holes])
    if not any(levels) and source is None:
        return sound, {"none": "the scene has no background beside the effects: left as it is", "mute": True}
    if not any(levels):                         # beside = within BED_AROUND_S of a hole + its ramps, outside them all
        near = torch.zeros(n, dtype=torch.bool)
        for a, b in holes:
            near |= (t >= a - ramp_s - BED_AROUND_S) & (t < b + ramp_s + BED_AROUND_S)
        for a, b in holes:
            near &= (t < a - ramp_s) | (t >= b + ramp_s)
        if not bool(w[..., near].any()):        # exact zeros: nobody made that silence, nobody fills it
            return sound, {"none": "the scene is digital silence beside the effects: left as it is", "mute": True}
    other, taken = source or (sound, holes)
    o = other["waveform"]
    wide = [(max(0.0, a - ramp_s), min(o.shape[-1] / sr, b + ramp_s)) for a, b in taken]
    src, why = _bed_source(o[0].float().mean(dim=0), sr, wide)
    if src is None:
        return sound, {"none": why}
    piece = o[..., src[0]:src[1]].to(w)
    bed = _synth_bed(piece, n)
    rms = float(piece[0].float().mean(dim=0).pow(2).mean().sqrt())     # measured as the levels beside the holes are
    if not any(levels):                         # mute take: dress the whole scene with the neighbour's quiet stretch, not just the FX hole
        levels = [rms] * len(holes)
        g = torch.ones(n, dtype=w.dtype)
    else:
        g = torch.zeros(n, dtype=w.dtype)
        for (a, b), level in zip(holes, levels):
            g = torch.maximum(g, torch.minimum((t - (a - ramp_s)) / ramp_s, (b + ramp_s - t) / ramp_s).clamp(0.0, 1.0) * (level / rms))
    return ({"waveform": w + bed[..., :n] * g, "sample_rate": sr},
            {"from_s": [round(src[0] / sr, 3), round(src[1] / sr, 3)], "rms": round(rms, 4), "level": [round(x, 4) for x in levels]})


def continuous_bed_bus(sounds, joins, gain=0.25):
    """Lay one continuous spectral-matched H3 room-tone bed across each run of joined scenes (same location; broken by
    `New shot`). Eliminates anechoic dead air under dry voice clones (e.g. Scene 1) and keeps ambient floor cohesive across
    long multi-scene films without any external BG file."""
    if not sounds or len(sounds) < 2 or not hasattr(torch, "fft"):
        return sounds
    out = list(sounds)
    groups, cur = [], [0]
    for i in range(1, len(sounds)):
        att = joins[i] if i < len(joins) else "New shot"
        if att == "New shot":
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    for grp in groups:
        if len(grp) < 2:
            continue
        best = None  # (len_s, piece, sr)
        for idx in grp:
            au = out[idx]
            if au is None:
                continue
            sr = int(au["sample_rate"])
            w = au["waveform"][:1].float()
            src, _why = _bed_source(w[0].mean(dim=0), sr, [])
            if src is None:
                continue
            dur = (src[1] - src[0]) / float(sr)
            if best is None or dur > best[0]:
                best = (dur, w[..., src[0]:src[1]], sr)
        if best is None:
            continue
        _dur, piece, sr_ref = best
        lengths = []
        for idx in grp:
            au = out[idx]
            if au is None:
                lengths.append(0)
            else:
                lengths.append(int(_align_wave(au, sr_ref).shape[-1]))
        total_n = sum(lengths)
        if total_n <= 0:
            continue
        bed = _synth_bed(piece, total_n) * float(gain)
        fade_n = min(int(0.15 * sr_ref), total_n // 4)
        if fade_n > 1:
            ramp = torch.linspace(0.0, 1.0, fade_n, device=bed.device, dtype=bed.dtype)
            bed[..., :fade_n] *= ramp
            bed[..., -fade_n:] *= ramp.flip(0)
        pos = 0
        for idx, seg_n in zip(grp, lengths):
            if not seg_n or out[idx] is None:
                continue
            w = _align_wave(out[idx], sr_ref)
            mixed = w + bed[..., pos:pos + seg_n].to(w)
            peak = float(mixed.abs().max())
            if peak > 0.99:
                mixed = mixed * (0.99 / peak)
            out[idx] = {"waveform": mixed, "sample_rate": sr_ref}
            pos += seg_n
    return out


def _pad_head(audio, seconds):
    """D-466: silence in front of a sound (the held head of an anchored segment that does not go on with the same track)."""
    if audio is None or float(seconds) <= 0:
        return audio
    sr, w = int(audio["sample_rate"]), audio["waveform"]
    n = int(round(float(seconds) * sr))
    return {"waveform": torch.cat([w.new_zeros(*w.shape[:-1], n), w], dim=-1), "sample_rate": sr} if n > 0 else audio


def _pad_tail(audio, seconds):
    """D-572: silence after a sound up to `seconds` long (an effect shorter than the scene keeps the scene's length)."""
    if audio is None:
        return audio
    sr, w = int(audio["sample_rate"]), audio["waveform"]
    n = int(round(float(seconds) * sr)) - w.shape[-1]
    return {"waveform": torch.cat([w, w.new_zeros(*w.shape[:-1], n)], dim=-1), "sample_rate": sr} if n > 0 else audio


def edit_clip(frames, audio, t):
    """D-749: the Edit source as H3 gets it: exactly the frames the scene keeps, then its last picture held up to the render (the
    core would cut a shorter clip down to 17k + 5 and H3 would invent the rest), its sound followed by silence. In RAM only: the
    clip in the Run's cache and the file stay as they are. decode() cuts the held frames off the take's end."""
    keep, render = int(t["keep"]), int(t["render"])
    if int(frames.shape[0]) != keep:
        print(f"[Succy H3] Edit source: {int(frames.shape[0])} frames read, {keep} planned: "
              + ("cut to the plan." if frames.shape[0] > keep else "its last picture is held for the rest."))
    frames = frames[:keep]
    if frames.shape[0] < render:
        frames = torch.cat([frames, frames[-1:].expand(render - frames.shape[0], *frames.shape[1:])])
    return frames, _pad_tail(_cut_audio(audio, 0.0, t["keep_s"]), t["render_s"])


class Backend:
    """One Run of the Director: the four models on its wires + a small per-Run media cache."""

    skip_image_latents = False                             # D-697: reference pictures go to the text encoder, not to the VAE

    def __init__(self, model, clip, vae, audio_vae, project, wired=""):
        self.model, self.clip, self.vae, self.audio_vae = model, clip, vae, audio_vae
        self.project = project
        self.by_id = {c["id"]: c for c in project["cast"]}
        self._media = OrderedDict()
        self._models = OrderedDict()
        self._wired = wired or None                    # from the prompt (h3_run.wired_from_prompt), else fingerprint()

    # ---- what h3_run asks
    def exists(self, name):
        try:
            _input_path(name)
            return True
        except Exception:
            return False

    def wired(self):
        if self._wired is None:
            self._wired = fingerprint(self.model, self.clip, self.vae, self.audio_vae)
        return self._wired

    def missing(self):
        return [n for n, v in (("model", self.model), ("clip", self.clip), ("vae", self.vae), ("audio vae", self.audio_vae))
                if v is None]

    def find_lora(self, name):
        """A LoRA name as she wrote it -> the name ComfyUI knows (exact, else the same file name in any subfolder of
        models/loras, case ignored), or None."""
        import folder_paths
        names = folder_paths.get_filename_list("loras")
        if name in names:
            return name
        want = os.path.basename(str(name).replace("\\", "/")).lower()
        return next((n for n in names if os.path.basename(n.replace("\\", "/")).lower() == want), None)

    def check(self):
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()

    def is_interrupt(self, e):
        import comfy.model_management as mm
        return isinstance(e, mm.InterruptProcessingException)

    def close(self):
        self._media.clear()
        self._models.clear()

    # ---- the Cast, loaded once per Run
    def _remember(self, key, fn):
        if key in self._media:
            self._media.move_to_end(key)
            return self._media[key]
        val = fn()
        self._media[key] = val
        while len(self._media) > MEDIA_CAP:
            self._media.popitem(last=False)
        return val

    def _item(self, ref, k=None):
        item = self.by_id.get(ref)
        if item is None:
            raise ValueError(f"Cast item {ref} is gone.")
        if item["kind"] == "person":
            imgs = item.get("images") or []
            i = (k or 1) - 1
            if not 0 <= i < len(imgs):
                raise ValueError(f"@{item['name']} has {len(imgs)} pictures, not {k}.")
            return self.by_id[imgs[i]]
        return item

    def image(self, ref, k=None):
        item = self._item(ref, k)
        if item["kind"] == "clip":                               # a frame picked from a clip
            frames, _a = self.clip_media(item["id"])
            return frames[min(int(item.get("pick_frame") or 0), frames.shape[0] - 1)][None]

        def load():
            from _succy_image import load_picture
            return load_picture(_input_path(item["file"]))[0]
        return self._remember(("img", item["id"]), load)

    def clip_media(self, ref):
        item = self._item(ref)
        a, b = float(item.get("in_s") or 0.0), item.get("out_s")
        return self._remember(("clip", item["id"]), lambda: _read_video(_input_path(item["file"]), a,
                                                                        (float(b) - a) if b is not None else 0.0))

    def clip_sound(self, ref, seconds):
        item = self._item(ref)
        return _clip_sound(_input_path(item["file"]), item.get("in_s"), seconds)

    def sound(self, ref, start=0.0, length=None, loop=False):
        """A Cast sound cut [start, start + length). loop (D-521, the scene's track): past the file's end it goes round again
        from the file's in point, so the cut is always as long as asked (a 5 s loop under a 5.9 s scene)."""
        if loop and length:
            got = self.sound(ref, start, length)
            have = got["waveform"].shape[-1] / float(got["sample_rate"]) if got is not None else 0.0
            parts = [got] if got is not None else []
            while have < float(length) - 1e-3:
                more = self.sound(ref, 0.0, float(length) - have)
                if more is None or more["waveform"].shape[-1] < 2:
                    break
                parts.append(more)
                have += more["waveform"].shape[-1] / float(more["sample_rate"])
            if len(parts) > 1:
                return {"waveform": torch.cat([x["waveform"] for x in parts], dim=-1), "sample_rate": parts[0]["sample_rate"]}
            return parts[0] if parts else None
        item = self._item(ref)
        if item["kind"] == "person":
            item = self.by_id[item["voice"]]

        def load():
            from comfy_extras.nodes_audio import load as load_audio
            w, sr = load_audio(_input_path(item["file"]))
            return {"waveform": w[None], "sample_rate": int(sr)}
        full = self._remember(("snd", item["id"]), load)
        a = float(item.get("in_s") or 0.0) + float(start or 0.0)
        end = item.get("out_s")
        if end is not None:
            room = float(end) - a
            length = room if length is None else min(float(length), room)
        return _cut_audio(full, a, length)

    # ---- the model of a segment: LoRAs, Turbo, shift (patched clones, kept for the Run)
    def _model_for(self, vals):
        loras = [(str(n), float(s)) for n, s in (vals.get("loras") or []) if n and float(s) != 0.0]
        if vals.get("turbo"):
            loras.append((str(vals["turbo"]), 1.0))
        key = (tuple(loras), float(vals["shift_video"]), float(vals["shift_audio"]))
        if key in self._models:
            return self._models[key]
        import nodes
        m = self.model
        for name, strength in loras:
            m = nodes.LoraLoaderModelOnly().load_lora_model_only(m, self.find_lora(name) or name, strength)[0]
        m = core.shift(m, key[1], key[2])
        self._models[key] = m
        while len(self._models) > 4:
            self._models.popitem(last=False)
        return m

    # ---- what the segment continues
    def _upstream_media(self, up):
        """-> (frames [N,H,W,3], AUDIO or None) of what this segment continues (the take before, or the start clip)."""
        if up.get("start"):
            frames, audio = self.clip_media(up["start"]["id"])
            f = up.get("frame")
            if f is not None:
                frames = frames[:int(f) + 1]
                audio = _cut_audio(audio, 0.0, frames.shape[0] / core.const("FPS"))
            return frames, audio
        return _read_video(os.path.join(up["dir"], "video.mp4"))

    def _last_frame(self, up):
        p = os.path.join(up.get("dir") or "", "last.png")
        if up.get("dir") and os.path.isfile(p):
            from _succy_image import load_picture
            return load_picture(p)[0]
        frames, _a = self._upstream_media(up)
        return frames[-1:].clone()

    def fx_window(self, st):
        """Her effect as it sits on the scene's render clock: `placed` (silence before it, peak at most 1: what is locked and
        put back), `piece` (its loud part as it is: the guide), a_s / b_s (where that part is). None = a silent file."""
        snd = self.sound(st["ref"], st["from"], st["len"])
        if snd is None:
            raise RuntimeError("[Succy H3] the effect is empty after cutting (its file ends before the cut starts).")
        w, sr = snd["waveform"][:1].float(), int(snd["sample_rate"])
        span = loud_span(w, sr)
        if span is None:
            print("[Succy H3] WARNING: the effect file is silent: nothing locked.")
            return None
        a, b = span
        pad = float(st.get("pad", 0.0))
        return {"placed": _pad_head({"waveform": w / max(1.0, float(w.abs().max())), "sample_rate": sr}, pad),
                "piece": {"waveform": w[..., a:b], "sample_rate": sr}, "a_s": pad + a / sr, "b_s": pad + b / sr}

    def fx_windows(self, entries):
        """All her effects of a scene -> `placed` (one bus on the render clock: what is locked and put back), `spans` (the
        windows, touching ones merged), `guides` [(a_s, loud part)]. None = nothing to hold."""
        found = [w for w in (self.fx_window(e) for e in entries) if w is not None]
        if not found:
            return None
        bus = found[0]["placed"]
        if len(found) > 1:
            sr = max(w["placed"]["sample_rate"] for w in found)
            waves = []
            for w in found:
                x, r = w["placed"]["waveform"], w["placed"]["sample_rate"]
                if r != sr:
                    import comfy.audio
                    x = comfy.audio.resample(x, r, sr)
                waves.append(x[:, :2] if x.shape[1] >= 2 else x.repeat(1, 2, 1))
            n = max(x.shape[-1] for x in waves)
            mix = sum(torch.nn.functional.pad(x, (0, n - x.shape[-1])) for x in waves)
            bus = {"waveform": mix / max(1.0, float(mix.abs().max())), "sample_rate": sr}
        return {"placed": bus, "spans": core.merge_spans([(w["a_s"], w["b_s"]) for w in found]),
                "guides": sorted(((w["a_s"], w["piece"]) for w in found), key=lambda g: g[0])}

    # ---- one segment
    def render(self, s, up, out_dir):
        vals, t, fps = s["values"], s["time"], core.const("FPS")
        w, h = int(vals["size"]["w"]), int(vals["size"]["h"])
        attach = s["attach"] or "New shot"
        anchor_img = anchor_snd = tail = carry = None
        if attach in ("Last frame", "Last frame + sound"):
            anchor_img = self._last_frame(up)
            if attach == "Last frame + sound":
                _f, audio = self._upstream_media(up)
                if audio is not None:
                    dur = audio["waveform"].shape[-1] / audio["sample_rate"]
                    anchor_snd = _cut_audio(audio, max(0.0, dur - P.sound_tail_s()))
                sound_tail_line(anchor_snd)
        elif attach == "Latent relay":
            p = os.path.join(up["dir"], "tail.latent") if up and up.get("dir") else ""
            if not os.path.isfile(p):
                raise ValueError(f"seg {s['n']}: seg {up.get('n')}'s take has no tail.latent. Re-run it, or pick Last frame.")
            tail = torch.load(p, map_location="cpu", weights_only=True)
        elif attach == "Carry clip":
            frames, audio = self._upstream_media(up)
            frames = frames[-P.CARRY_FRAMES:]
            dur = audio["waveform"].shape[-1] / audio["sample_rate"] if audio is not None else 0.0
            carry = (frames, _cut_audio(audio, max(0.0, dur - frames.shape[0] / fps)) if audio is not None else None)

        import nodes
        anchors = dict(anchor_img=anchor_img, anchor_snd=anchor_snd, tail=tail, carry=carry)
        relay = {"seed": int(vals["seed"]), "prev_made": "take on disk", "prompt_sha": prompt_sha(s["prompt"])} if tail is not None else None
        pos, latent = self.conditioning(s, s["prompt"], w, h, relay=relay, **anchors)
        neg = self.conditioning(s, vals.get("negative") or "", w, h, **anchors)[0] if s["cfg"] > 1.0 else pos  # CFG 1: never read
        model = self._model_for(vals)
        out = nodes.common_ksampler(model, int(vals["seed"]), int(s["steps"]), float(s["cfg"]), vals["sampler"],
                                    vals["scheduler"], pos, neg, latent)[0]
        del pos, neg, latent
        self.check()
        kept, kept_audio = self.decode(out, t)
        tail_out = core.tail(out, t["render"], P.TRIM, t.get("tail_drop", 0)) if P.hands_tail(t) else None
        del out
        return self._write(out_dir, kept, kept_audio, tail_out)

    def own_voice(self, s):
        """A scene that brings a voice sample of its own (an <Audio N> that is not the track): D-539 / D-541."""
        return any(it.get("kind") == "audio" and not it.get("track") and (it.get("voice") or any(
            P.project_mod.actor(pp) and pp.get("voice") == it["ref"] for pp in self.by_id.values())) for it in s["refs"])

    def conditioning(self, s, text, w, h, anchor_img=None, anchor_snd=None, tail=None, carry=None, relay=None,
                     prev_latent=None, clean_relay_tail=True, soft_release=True, voice_cut_to_scene=None):
        """One planned segment -> (positive, its empty AV latent): the mode's core node, the Attach (a picture / sound anchored
        at frame 0, or the latent tail written in place at the head, held by a noise_mask), the Guides, the Soundtrack slice. Shared by render() and the Scene
        Bridge's H3 adapter (D-462): one way to write a scene, whoever holds the sampler."""
        vals, t = s["values"], s["time"]
        first_override = None
        if s["mode"] == "First / Last" and vals.get("first_frame") is None and anchor_img is not None:
            first_override, anchor_img = anchor_img, None                       # R10: Attach fills First frame
        if s["node"] == "MiniMaxH3ReferenceToVideo":
            images, videos, audios = [], [], []
            for it in s["refs"]:
                if it["kind"] == "image":
                    images.append(self.image(it["ref"], it.get("k")))
                elif it["kind"] == "video" and it.get("carry"):
                    videos.append(carry)
                elif it["kind"] == "video":
                    fr, au = self.clip_media(it["ref"])
                    if it.get("clip_role") == "edit" and t.get("edit"):
                        fr, au = edit_clip(fr, au, t)
                    videos.append((fr, au if it.get("sound_tag") else None))
                elif it["kind"] == "audio" and it.get("track"):
                    # D-466: the Scene's track as a named <Audio N>, cut by us (the core encodes the whole file): from where the
                    # render starts, for the rendered length, silence first where the held head is not this track
                    st = s["soundtrack"] or {}
                    want = st.get("len", t["render_s"])
                    once = st.get("fx") or st.get("sing")
                    snd = self.sound(it["ref"], st.get("from", 0.0), want, loop=not once)
                    if once:                            # D-572: an effect plays ONCE (a loop = a 2nd fart); silence after it,
                                                        # and after a Sync track: the same as its lock
                        snd = _pad_tail(snd, want)
                    audios.append(_pad_head(snd, st.get("pad", 0.0)))
                elif it["kind"] == "audio":
                    is_voice = bool(it.get("voice")) or any(
                        P.project_mod.actor(person) and person.get("voice") == it["ref"]
                        for person in self.by_id.values())
                    cut_voice = VOICE_CUT_TO_SCENE if voice_cut_to_scene is None else bool(voice_cut_to_scene)
                    # A timbre exemplar is not a synchronized target track. Keep its user-selected source window unless cut_voice is enabled.
                    snd = self.sound(it["ref"], 0.0, t["render_s"] if (cut_voice or not is_voice) else None)
                    if is_voice and snd is not None:
                        snd = _cut_at_pause(snd, t["render_s"] if cut_voice else (snd["waveform"].shape[-1] / float(snd["sample_rate"]) + 1.0))
                    audios.append(_voice_level(snd) if is_voice else snd)
                if it["kind"] == "audio" and audios and audios[-1] is None:
                    # D-520: an empty cut was compacted away and every later <Audio N> slid onto the wrong file: stop, say it
                    raise RuntimeError(f"[Succy H3] scene {s['n']}: {it['tag']} is EMPTY after cutting (its file ends before "
                                       "the cut starts): every <Audio N> after it would get the wrong file. Check that "
                                       "Scene's audio (Start / End, the file's length).")
            try:                                                                  # D-533: what this sampler call really gets
                trace("SUCCY_H3_INPUTS " + json.dumps({"n": s["n"], "images": len(images), "videos": len(videos), "audios": len(audios),
                      "order": [f"{it['tag']}={it['kind']}" for it in s["refs"]]}))
            except Exception:
                pass
            sampler_media(s, text, images, videos, audios)
            pos, lat = core.reference(self.clip, self.vae, self.audio_vae, text, w, h, t["render"],
                                      vals["ref_size"], images, videos, audios, skip_image_latents=self.skip_image_latents)
        else:
            first = last = None
            for it in s["refs"]:                                                  # First / Last items (frames_tags)
                if it.get("frame") == "first_frame" and not it.get("anchor"):   # the anchor = first_override below
                    first = self.image(it["ref"], it.get("k"))
                elif it.get("frame") == "last_frame":
                    last = self.image(it["ref"], it.get("k"))
            if first_override is not None:
                first = first_override
            sampler_media(s, text, [first if it.get("frame") == "first_frame" else last for it in s["refs"] if it.get("frame")], [], [])
            pos, lat = core.text_or_frames(self.clip, self.vae, text, w, h, t["render"], first, last)
        st = s["soundtrack"] or {}
        if st.get("lock"):                              # 🎤: the sound is the song: no carried sound beside it
            anchor_snd = None
        if anchor_img is not None or anchor_snd is not None:
            pos = core.add_guide(pos, lat, 0, self.vae, self.audio_vae, anchor_img, anchor_snd)
        if tail is not None:
            own_voice = self.own_voice(s)
            at_head = own_voice and P.first_line_untimed(text)              # D-727: the line would start over the held sound
            keep_audio = anchor_snd is None and (RELAY_AUDIO_WITH_OWN_VOICE or not own_voice) and not at_head   # D-715: a sound guided is never held too
            tail_loud = (0, 0, 0.0)
            if clean_relay_tail and keep_audio and own_voice:
                tail_loud = self._tail_loud(tail)
                if tail_loud[0] >= RELAY_TAIL_LOUD_FRAMES:
                    amb_tail, amb_info = self._ambient_relay_tail(tail, prev_latent)
                    if amb_tail is not None:
                        tail = amb_tail
                        print(f"[Succy H3] scene {s['n']}: relay tail had {tail_loud[0]}/{tail_loud[1]} loud frames "
                              f"(RMS up to {tail_loud[2]:.3f}) — replaced audio tail with quiet room tone "
                              f"({amb_info[0]:.2f}-{amb_info[1]:.2f} s, RMS {amb_info[2]:.4f}) from previous scene")
                    else:
                        keep_audio = False
            if not keep_audio:
                if tail_loud[0] >= RELAY_TAIL_LOUD_FRAMES:
                    print(f"[Succy H3] scene {s['n']}: relay tail has {tail_loud[0]}/{tail_loud[1]} loud audio frames "
                          f"(RMS up to {tail_loud[2]:.3f}) and no quiet room tone found — carrying VIDEO tail only")
                elif anchor_snd is not None:
                    print(f"[Succy H3] scene {s['n']}: Last frame + sound holds the relay's VIDEO tail; the sound before is a guide, not held")
                elif at_head:
                    print(f"[Succy H3] scene {s['n']}: relay carries the VIDEO tail only; the first line starts at the scene's head (no time before it)")
                else:
                    print(f"[Succy H3] scene {s['n']}: relay carries the VIDEO tail only; this scene's voice is generated, not continued")
            if relay is not None:                                                # D-541: the text-ahead pass has none: no line there
                _v, _a = core.split(lat)
                relay_line(s["n"], tail, own_voice, keep_audio,
                           min(int(tail["audio"].shape[-1]), int(_a.shape[-1])) if keep_audio else 0, relay)
            lat = core.continue_from(lat, tail, keep_audio=keep_audio) if soft_release else \
                core.continue_from(lat, tail, keep_audio=keep_audio, soft_release=False)        # D-463: in place + noise_mask, the core's way
        if st.get("lock"):                              # after the relay: the song covers its audio tail too
            rows = int(core.split(lat)[1].shape[-1])
            pad = float(st.get("pad", 0.0))
            want = rows / core.const("AUDIO_LATENT_FPS") - pad + 0.1
            snd = self.sound(st["ref"], st.get("from", 0.0), want)
            if snd is None:
                raise RuntimeError(f"[Succy H3] scene {s['n']}: the Sync track is empty after cutting (it ends before the cut starts).")
            lat = core.lock_audio(lat, self.audio_vae, _pad_head(_pad_tail(snd, want), pad))      # past its end: silence
            if st.get("tag"):                           # ref2va: also a guide at the frame where it starts
                pos = core.add_guide(pos, lat, int(round(pad * core.const("FPS"))), audio_vae=self.audio_vae, audio=snd)
        fx = self.fx_windows(s.get("fx_windows") or [])
        if fx is not None:                              # her effects: held where they sound, each guided at its very frame
            rows = int(core.split(lat)[1].shape[-1])
            lat = core.lock_window(lat, self.audio_vae, _pad_tail(fx["placed"], rows / core.const("AUDIO_LATENT_FPS") + 0.1),
                                   fx["spans"])
            frames = [int(round(a_s * core.const("FPS"))) for a_s, _piece in fx["guides"]]
            for frame, (_a, piece) in zip(frames, fx["guides"]):
                pos = core.add_guide(pos, lat, frame, audio_vae=self.audio_vae, audio=piece)
            if text != (vals.get("negative") or ""):
                trace("SUCCY_FX_WINDOW " + json.dumps({"n": s["n"], "windows_s": [[round(a, 3), round(b, 3)] for a, b in fx["spans"]],
                      "guide_frames": frames, "held_rows": sum(x == 0.0 for x in core.window_rows(fx["spans"], rows))}))
        if st.get("sing") and text != (vals.get("negative") or ""):
            trace("SUCCY_H3_SONG " + json.dumps({"n": s["n"], "lock": bool(st.get("lock")), "from_s": st.get("from"),
                  "seconds": st.get("len"), "mode": "fl2va" if s["node"] == "MiniMaxH3ImageToVideo" else "ref2va"}))
        if st and not any(st.get(k) for k in ("tag", "read_only", "mix", "lock", "window")):                    # D-466 / D-522
            snd = self.sound(st["ref"], st["start"], st["len"])
            if snd is not None:
                pos = core.add_guide(pos, lat, st["frame_idx"], audio_vae=self.audio_vae, audio=snd)
        return pos, lat

    def _tail_loud(self, tail):
        """Decode just the relay audio tail (~0.9 s) to PCM and count frames over RELAY_TAIL_LOUD_RMS -> (loud, total, peak)."""
        if self.audio_vae is None or not isinstance(tail, dict) or tail.get("audio") is None:
            return (0, 0, 0.0)
        try:
            from comfy_extras.nodes_audio import vae_decode_audio
            au = vae_decode_audio(self.audio_vae, {"samples": tail["audio"]})
            w = au["waveform"][0].float().mean(dim=0)
            sr = int(au["sample_rate"])
            fps = float(core.const("FPS"))
            step = max(1, int(round(sr / fps)))
            k = int(w.shape[-1]) // step
            if not k:
                return (0, 0, 0.0)
            rms = w[:k * step].reshape(k, step).pow(2).mean(dim=1).sqrt()
            loud = int((rms >= RELAY_TAIL_LOUD_RMS).sum().item())
            return (loud, k, float(rms.max().item()))
        except Exception:
            return (0, 0, 0.0)

    def _ambient_relay_tail(self, tail, prev_latent):
        """Replace a speech-heavy relay audio tail with pure quiet room tone from prev_latent, re-encoded to audio latents.
        Keeps the real moving video tail intact while pinning clean ambience so H3 neither repeats the previous speaker
        nor starts speaking inside the cut head."""
        if self.audio_vae is None or prev_latent is None or not isinstance(tail, dict) or tail.get("audio") is None:
            return None, None
        try:
            from comfy_extras.nodes_audio import vae_decode_audio
            encode = getattr(core._load(), "_encode_ref_audio", None)
            if encode is None:
                return None, None
            _pv, pa = core.split(prev_latent)
            au = vae_decode_audio(self.audio_vae, {"samples": pa})
            w = au["waveform"][:1].float()
            sr = int(au["sample_rate"])
            src, _why = _bed_source(w[0].mean(dim=0), sr, [])
            rows = int(tail["audio"].shape[-1])
            want_n = max(1, int(round((rows / float(core.const("AUDIO_LATENT_FPS")) + 0.15) * sr)))
            if src is not None:
                lo, hi = src
                piece = w[..., lo:hi]
                bed = _synth_bed(piece, want_n)
                rms = float(piece[0].mean(dim=0).pow(2).mean().sqrt())
            else:
                # Previous scene has continuous dialogue with no quiet gap: phase-randomize its quietest window and cap RMS
                m = w[0].mean(dim=0)
                step = max(1, int(0.02 * sr))
                win_n = max(1, int(round(BED_MIN_S * sr)))
                if m.shape[0] <= win_n:
                    lo, hi = 0, int(m.shape[0])
                else:
                    best_rms, lo = None, 0
                    for i in range(0, m.shape[0] - win_n + 1, step):
                        cand = float(m[i:i + win_n].pow(2).mean().sqrt())
                        if best_rms is None or cand < best_rms:
                            best_rms, lo = cand, i
                    hi = lo + win_n
                piece = w[..., lo:hi]
                if float(piece[0].mean(dim=0).pow(2).mean().sqrt()) <= 1e-8:
                    return None, None
                bed = _synth_bed(piece, want_n, randomize=True)
                rms = float(bed[0].mean(dim=0).pow(2).mean().sqrt())
                if rms > RELAY_AMBIENT_CEIL_RMS:
                    bed = bed * (RELAY_AMBIENT_CEIL_RMS / rms)
                    rms = RELAY_AMBIENT_CEIL_RMS
            amb_audio = {"waveform": bed[..., :want_n], "sample_rate": sr}
            z = encode(self.audio_vae, amb_audio)[0]
            if int(z.shape[-1]) < rows:
                return None, None
            return {**tail, "audio": z[..., :rows].detach().cpu().clone()}, (lo / sr, hi / sr, rms)
        except Exception:
            return None, None

    def decode(self, out, t):
        """A sampled AV latent -> (the frames she keeps [keep,H,W,3] on the CPU, their sound). The head after an anchor is cut
        (t = the plan's timing: drop / keep), so a take ends on its last rendered frame: the next scene continues from it."""
        import nodes
        from comfy_extras.nodes_audio import vae_decode_audio
        fps = core.const("FPS")
        images = nodes.VAEDecode().decode(self.vae, out)[0]
        audio = vae_decode_audio(self.audio_vae, out)
        drop = min(int(t["drop"]), images.shape[0] - 1)
        kept = images[drop:drop + int(t["keep"])].cpu()
        return kept, _cut_audio(audio, drop / fps, kept.shape[0] / fps)

    def _write(self, out_dir, frames, audio, tail):
        os.makedirs(out_dir, exist_ok=True)
        InputImpl, Types = _video_api()
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, audio=audio,
                                                                   frame_rate=Fraction(int(core.const("FPS")))))
        tmp = os.path.join(out_dir, "video.tmp.mp4")
        video.save_to(tmp, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
        os.replace(tmp, os.path.join(out_dir, "video.mp4"))
        files = ["video.mp4"]
        from _succy_image import png_bytes
        with open(os.path.join(out_dir, "last.png"), "wb") as f:
            f.write(png_bytes(frames[-1:]))
        files.append("last.png")
        if tail is not None:
            torch.save(tail, os.path.join(out_dir, "tail.latent"))
            files.append("tail.latent")
        return files

    # ---- the film
    def assemble(self, dirs):
        """The chosen takes, in order -> (IMAGE [N,H,W,3], AUDIO). Another size is fitted to the first one's."""
        import comfy.utils
        frames, sounds, size = [], [], None
        for d in dirs:
            fr, au = _read_video(os.path.join(d, "video.mp4"))
            if size is None:
                size = (fr.shape[1], fr.shape[2])
            elif (fr.shape[1], fr.shape[2]) != size:
                fr = comfy.utils.common_upscale(fr.movedim(-1, 1), size[1], size[0], "lanczos", "center").movedim(1, -1)
            frames.append(fr)
            sounds.append(au)
        if not frames:
            raise ValueError("No take to show yet: run at least one segment.")
        return glue(frames, sounds)


def level_join(previous, kept):
    """Correct an isolated small first-frame level step, measured against both neighbors."""
    if len(kept) < 2:
        return kept
    left, first, right = [float(x[..., :3].float().mean()) for x in (previous[-1], kept[0], kept[1])]
    if min(left, first, right) < .01 or abs(left-right) > .015 * max(left, right):
        return kept
    gain = (left+right)/(2*first)
    if not .90 <= gain <= .99:
        return kept
    out = kept.clone()
    out[0, ..., :3] = (kept[0, ..., :3] * gain).clamp(0, 1)
    return out


def _align_wave(au, sr):
    """AUDIO dict -> stereo float32 waveform resampled to sr."""
    w, r = au["waveform"][:1].float(), int(au["sample_rate"])
    if r != sr:
        import comfy.audio
        w = comfy.audio.resample(w, r, sr)
    return w[:, :2] if w.shape[1] >= 2 else w.repeat(1, 2, 1)


def glue(frames, sounds, fade=False, pre_rolls=None):
    """Takes in order -> (IMAGE [N,H,W,3], AUDIO): their frames end to end and glue_audio's sound. Used by assemble() (D-462)."""
    return torch.cat(frames, 0), glue_audio([int(f.shape[0]) for f in frames], sounds, fade, pre_rolls)


def film_room(n, like, packed=False):
    """D-720: the Scene Collect's film, allocated once for n frames shaped like `like`; each scene is copied into its place.
    D-724: uint8 when nobody reads the Collect's IMAGE."""
    return torch.empty((n, *like.shape[1:]), dtype=torch.uint8 if packed else torch.float32)


EDGE_POP_RMS = 0.03      # D-727 (her scene 3, 06/12: 30 ms at 0.23 RMS on its head, 20 ms on its end, then 0.002): a burst
EDGE_POP_RATIO = 8.0     # in the first / last 80 ms this loud and this far over the floor beside it (80-300 ms in) is H3's pop


def tame_edges(audio):
    """D-727: H3's start / stop pop on a take's edge -> brought down to the floor beside it, a 10 ms ramp back. A sound that
    goes on past 80 ms (a line, a hit) is not a pop: left as it is."""
    if audio is None:
        return audio
    w, step = audio["waveform"], int(audio["sample_rate"]) // 100
    n_all = w.shape[-1]
    if n_all < 60 * step:
        return audio
    out = None
    for end in (False, True):
        at = [n_all - (j + 1) * step if end else j * step for j in range(30)]
        p = [float((w[..., a:a + step].float() ** 2).mean()) ** 0.5 for a in at]
        floor, peak = sorted(p[8:])[11], max(p[:8])
        if peak <= EDGE_POP_RMS or peak <= EDGE_POP_RATIO * floor:
            continue
        n = (max(j for j in range(8) if p[j] > EDGE_POP_RATIO / 2 * floor) + 1) * step
        k = torch.cat([torch.full((n,), floor / peak), torch.linspace(floor / peak, 1.0, step)]).to(w)
        out = w.clone() if out is None else out
        if end:
            out[..., n_all - k.shape[0]:] *= k.flip(0)
        else:
            out[..., :k.shape[0]] *= k
    return audio if out is None else {"waveform": out, "sample_rate": audio["sample_rate"]}


def glue_audio(counts, sounds, fade=False, pre_rolls=None):
    """The takes' sounds for takes of `counts` frames, end to end: resampled to one rate, stereo, each cut / padded to its own
    frames (a silent take = silence of its length). When fade=True and pre_rolls[i] supplies the audio immediately before
    scene i's cut point, uses an equal-power overlap crossfade (cos/sin) so continuous ambience never dips to zero; otherwise
    falls back to a 20 ms micro-fade."""
    fps = core.const("FPS")
    sr = next((int(a["sample_rate"]) for a in sounds if a is not None), 32000)
    waves = []
    frame_end = sample_end = 0
    for n, au in zip(counts, sounds):
        frame_end += int(n)
        next_sample = round(frame_end * sr / fps)
        want, sample_end = next_sample - sample_end, next_sample
        if au is None:                                      # a silent take: silence of the same length
            waves.append(torch.zeros(1, 2, want))
            continue
        w = _align_wave(au, sr)
        w = w[..., :want] if w.shape[-1] >= want else torch.nn.functional.pad(w, (0, want - w.shape[-1]))
        waves.append(w)
    if fade and len(waves) > 1:
        waves = [w.clone() for w in waves]
        def _lin(a, b, n, ref):
            if hasattr(ref, "device"):
                return torch.linspace(a, b, n, device=ref.device, dtype=ref.dtype)
            return torch.linspace(a, b, n)
        for i in range(1, len(waves)):
            pre = pre_rolls[i] if (pre_rolls and i < len(pre_rolls)) else None
            if pre is not None:
                pw = _align_wave(pre, sr).to(waves[i - 1])
                n = min(round(.030 * sr), waves[i - 1].shape[-1] // 2, pw.shape[-1])
                if n > 1:
                    ang = _lin(0.0, 1.5707963267948966, n, waves[i - 1])
                    c = torch.cos(ang) if hasattr(torch, "cos") else torch.tensor([math.cos(float(x)) for x in ang])
                    s = torch.sin(ang) if hasattr(torch, "sin") else torch.tensor([math.sin(float(x)) for x in ang])
                    waves[i - 1][..., -n:] = waves[i - 1][..., -n:] * c + pw[..., -n:] * s
                    continue
            n_a = min(round(.020 * sr), waves[i - 1].shape[-1] // 2)
            n_b = min(round(.020 * sr), waves[i].shape[-1] // 2)
            if n_a:
                waves[i - 1][..., -n_a:] *= _lin(1.0, 0.0, n_a, waves[i - 1])
            if n_b:
                waves[i][..., :n_b] *= _lin(0.0, 1.0, n_b, waves[i])
    return {"waveform": torch.cat(waves, -1), "sample_rate": sr}
