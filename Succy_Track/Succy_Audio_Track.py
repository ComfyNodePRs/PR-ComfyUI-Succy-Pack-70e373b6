"""Succy_Audio_Track — Single-cable multi-scene master audio timeline node for Succy Director."""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import track_core as TC  # noqa: E402

TC.register_routes()


def _notify_ready(node_id: str, payload: dict) -> None:
    if not node_id:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("succy-track-ready", {"node_id": str(node_id), **payload})
    except Exception:
        pass


class Succy_Audio_Track:
    """Load or accept an AUDIO timeline, slice it manually/assisted, and feed Succy_Director via one wire."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": ("STRING", {
                    "default": "",
                    "tooltip": "Local audio filename inside ComfyUI input/ (used when the audio socket is unplugged).",
                }),
                "role": (list(TC.ROLES), {
                    "default": TC.DEFAULT_ROLE,
                    "tooltip": "Guide = each piece goes to H3 as the scene's locked sound (it generates on your audio). "
                               "Under = H3 generates freely; the Collect lays the piece under the take at Under vol.",
                }),
                "under_vol": ("INT", {
                    "default": TC.DEFAULT_UNDER_VOL, "min": 0, "max": 100, "step": 1,
                    "tooltip": "Under only: the track's level under the generated sound, in %.",
                }),
                "skip_scenes": ("STRING", {
                    "default": "",
                    "tooltip": "Scene numbers the track jumps (e.g. '4,5'): those Scenes keep their own sound and the "
                               "music carries on in the next Scene.",
                }),
                "fade_out": ("INT", {
                    "default": 0, "min": 0, "max": 50, "step": 1,
                    "tooltip": "Fade out before a skipped Scene, in % of the piece (0 = the music stops dry).",
                }),
                "fade_in": ("INT", {
                    "default": 0, "min": 0, "max": 50, "step": 1,
                    "tooltip": "Fade in after a skipped Scene, in % of the piece (0 = the music comes back dry).",
                }),
                "track_data": ("STRING", {
                    "default": "{}",
                    "tooltip": "Packed JSON from the editor: start/end window, the end of each cut, per-cut role & lyric.",
                }),
            },
            "optional": {
                "audio": ("AUDIO", {
                    "tooltip": "Optional wired AUDIO (e.g. from Succy_Sound or Load Audio). Takes precedence over local file.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("SUCCY_TRACK",)
    RETURN_NAMES = ("track",)
    OUTPUT_TOOLTIPS = ("Master audio + the finished cuts (scene, times, role, lyric, fades) for Succy_Director.",)
    FUNCTION = "build"
    CATEGORY = "Succy Pack"
    SUCCY_CACHE = "none"

    @classmethod
    def IS_CHANGED(cls, file="", **_kw):
        """The same file name with new sound inside (re-uploaded / overwritten) = run again, like ComfyUI's Load Audio."""
        try:
            st = os.stat(TC._resolve_input_audio(file))
            return f"{file}|{st.st_mtime_ns}|{st.st_size}"
        except Exception:
            return str(file or "")

    def build(
        self,
        file="",
        role=TC.DEFAULT_ROLE,
        under_vol=TC.DEFAULT_UNDER_VOL,
        skip_scenes="",
        fade_out=0,
        fade_in=0,
        track_data="{}",
        audio=None,
        unique_id=None,
    ):
        nid = str(unique_id or "")
        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            wave_t = audio["waveform"].detach().float().cpu()
            sr = int(audio.get("sample_rate") or 44100)
            info = TC.cache_wired_audio(nid, wave_t, sr)
            _notify_ready(nid, {
                "duration_s": info["duration_s"],
                "sample_rate": sr,
                "peaks": info["peaks"],
                "wired": True,
            })
            shash = TC.source_hash(wave_t, sr, extra="wired")
            source_file = TC.write_temp_wav(wave_t, sr, shash)
        elif str(file or "").strip():
            wave_t, sr = TC.decode_audio_file(file)
            shash = TC.source_hash(wave_t, sr, extra=str(file))
            source_file = TC._resolve_input_audio(file)
        else:
            raise ValueError("Succy_Audio_Track: pick a local audio file or connect an AUDIO wire.")

        total_s = round(wave_t.shape[-1] / float(sr), 4)
        parsed = TC.seed_first_cut(track_data, total_s)
        role = role if role in TC.ROLES else TC.DEFAULT_ROLE
        slices = TC.build_slices(total_s, parsed, role=role, under_vol=under_vol, skip_scenes=skip_scenes,
                                 fade_out=fade_out, fade_in=fade_in)
        payload = {
            "node_id": nid,
            "file": source_file,
            "waveform": wave_t,
            "sample_rate": int(sr),
            "duration_s": total_s,
            "in_s": parsed["in_s"],
            "out_s": parsed["out_s"],
            "enhance_on": parsed["enhance_on"],
            "focus": parsed["focus"],
            "system": parsed["system"],
            "role": role,
            "mode": TC.ROLE_MODE[role],
            "under_vol": int(under_vol),
            "skip_scenes": TC.parse_skip(skip_scenes),
            "original_audio": True,          # D-683: the Collect always lays the pristine track (Guide replaces, Under mixes)
            "source_hash": shash,
            "slices": slices,
        }
        return (payload,)
