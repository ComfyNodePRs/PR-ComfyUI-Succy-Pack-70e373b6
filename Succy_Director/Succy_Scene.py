# ====================================================================== #
#  Succy Scene — the node (SPEC_DIRECTOR sez. 4.1, D-424). Glue only:    #
#  WHAT happens in one scene, never who the people are.                  #
#    in    scenes (the scenes before: they chain; D-496 A: no engine    #
#          here, the Director does every ✨), and the sockets of the    #
#          four spaces:                                                  #
#          first_frame, last_frame, ref_image_1..6 / ref_video_1..3      #
#          (they grow), audio                                            #
#    face  story (@Name = who is in it; the request for the LLM, or the  #
#          finished prompt when the source is Text), duration, attach;   #
#          four drawers: 🎬 first frame (veiled when the scene starts   #
#          from the one before), 🏁 last frame, 🖼 references,           #
#          🔊 audio (Fit, start at)                                      #
#    out   scenes = the chain so far (director_scene), the ✨ asked of   #
#          the Director written on it (taken off before the writer)      #
#  Media are saved once, by content, in user/succy/director/media/.      #
#  She sets the stage; the Director calls action.                        #
# ====================================================================== #
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import director_cast as C  # noqa: E402
import director_inputs as inputs
import director_scene as S  # noqa: E402
import director_llm as L  # noqa: E402
from director_media import clip_of, from_input, save_images, save_voices, trim_of  # noqa: E402,F401

from _succy_common import say  # noqa: E402

_TAG = "[Succy Scene]"
TIPS = {"first": "The first frame of the scene (a picture). Wired to a scene before with Attach: that scene's last frame wins.",
        "last": "The last frame of the scene (a picture), facultative.",
        "refs": "A reference of the scene (a place, an object, a look). Plug the last one and another opens.",
        "audio": "The audio of the scene: it IS the sound of the video (Fit decides cut / length)."}


def media_dir():
    d = L.user_dir("director", "media")
    os.makedirs(d, exist_ok=True)
    return d


def input_dir():
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:
        return ""


def cache():
    return L.Cache(os.path.join(L.user_dir("llm"), "cache.json"))


def keys():
    return L.Keys(os.path.join(L.user_dir("llm"), "keys.json"))


class Succy_Scene:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "story": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "What happens: @Name brings a Character in (all her pictures). LLM: how they move, what "
                                                "they say and in which language. Text: the finished prompt (@Name becomes the tag)."}),
                "prompt_source": (list(S.SOURCES), {"default": S.SOURCES[0],
                                                    "tooltip": "LLM = the Director's engine writes the prompt. Text = yours, as it is."}),
                "duration": ("FLOAT", {"default": 5.0, "min": 0.2, "max": 60.0, "step": 0.05, "tooltip": "Seconds you want to SEE."}),
                "attach": (list(S.MENU_ATTACHES), {"default": S.MENU_ATTACHES[0], "tooltip": "How this scene joins the one before (scene 1: nothing)."}),
                "options": ("STRING", {"default": "{}", "tooltip": "Packed by the node: the four drawers, Fit, start, ✨ (🔒 / your words), "
                                                                 "mode."}),
                # D-470: NOT `seed` (the frontend hangs its randomize on that name: every Run a new one, nothing from memory)
                "scene_seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff,
                                       "tooltip": "This scene's seed for your sampler (through the Scene Bridge's `seed` output). -1 = auto: "
                                                  "the Bridge's base_seed + the scene number. Change it = only this scene is made again "
                                                  "(and the scenes joined after it); the prompt is not written again."}),
            },
            "optional": {
                "scenes": ("SUCCY_SCENE", {"tooltip": "The scenes before this one: they chain into the film."}),
                **{n: (t, {"tooltip": TIPS[sp], "lazy": sp != "refs" or t != "IMAGE"}) for n, (t, sp, _k) in S.PORTS.items()},
            },
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
        }

    RETURN_TYPES = ("SUCCY_SCENE",)
    RETURN_NAMES = ("scenes",)                      # D-496 A: same name in and out (prev / scene gone, no migration)
    OUTPUT_TOOLTIPS = ("The scenes before + this one: chain the next Scene, or wire it to the Director.",)
    FUNCTION = "run"
    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"

    def check_lazy_status(self, unique_id=None, dynprompt=None, **kw):
        if inputs.still(dynprompt, unique_id):
            return []
        return [k for k, (t, sp, _) in S.PORTS.items() if (sp != "refs" or t != "IMAGE") and k in kw and kw[k] is None]

    def run(self, story="", prompt_source="LLM", duration=5.0, attach=S.ATTACHES[0], options="{}", scene_seed=-1, scenes=None,
            unique_id=None, dynprompt=None, **media):
        still = inputs.still(dynprompt, unique_id)
        prev = scenes
        folder, base = media_dir(), input_dir()
        o = S.options_of(options)
        notes, ports = [], {}
        for n, (t, _sp, _k) in S.PORTS.items():
            v = media.get(n)
            if v is None or (still and (_sp != "refs" or t != "IMAGE")):
                continue
            if t == "IMAGE":
                ports[n] = save_images(v, folder)
            elif t == "AUDIO":
                ports[n] = save_voices(v, folder)
            else:
                c = clip_of(v)
                if c is None:
                    notes.append(f"{n}: not a file on disk, left out (load it with a video loader).")
                ports[n] = [{**c, **trim_of(v)}] if c else []
        spaces = {}
        for key, _role, _kinds, _max in S.SPACES:
            if still and key != "refs":
                continue
            mine = {n: v for n, v in ports.items() if S.PORTS[n][1] == key}
            rows = o[key + "_items"]
            if still:
                rows = [r for r in rows if isinstance(r, dict) and r.get("kind") == "image"]
            imgs, voices, clips, more = C.drawer(rows, mine,
                                                 lambda rel, kind: from_input(rel, kind, base, folder) if base else None,
                                                 kinds={n: S.PORTS[n][2] for n in mine})
            notes += [f"{key}: {x}" for x in more]
            spaces[key] = [dict(m, kind="image") for m in imgs] + [dict(m, kind="clip") for m in clips] + \
                          [dict(m, kind="voice") for m in voices]
        before = S.chain_of(prev)
        prev_n = len(before)
        try:
            sc, more = S.scene(story, prompt_source, duration, attach, options, spaces, unique_id, prev_n=prev_n, seed=scene_seed)
        except ValueError as e:
            raise ValueError(f"{_TAG} {e}")
        if before and (before[-1].get("ping_pong") or (before[-1].get("preflight") or {}).get("edit_time")):
            sc, _ = S.resolve_scene(sc, n=prev_n + 1, context=S.previous_join(before[-1]))
            more.extend(x["text"] for x in sc["preflight"]["notes"] if x["rule"] in ("R41", "R47"))
        notes += more
        enh = {}
        try:
            sysm = L.system_file(o["system"])     # D-437: her .md (gone = the Run stops, with its name)
        except ValueError as e:
            raise ValueError(f"{_TAG} {e}")
        # D-429: a Text scene asks nothing (the Director does not write it); per block: ✨ on = the DIRECTOR's engine (D-496 A:
        # written on the wire, asked with every other ✨ of the film), ✨ off = her words, here
        ask = {}
        for b, kinds in S.BLOCK_KINDS.items():           # D-746: the pictures' block reads the References' clips too
            if sc["source"] == "Text":
                break
            if o[b + "_on"]:
                if any(it["kind"] in kinds for it in S.all_media(sc)):
                    ask[b] = True
                enh[b] = S.peek_media(sc["media"], cache(), kinds=kinds, system=sysm, scene_s=sc["duration"], still=still,
                                      windows=S.face_windows(sc) if b == "pics" and not still else None)
            elif o[b + "_text"]:
                enh[b], more = S.own_text(S.all_media(sc), kinds, o[b + "_text"])
                notes += [f"{b}: {x}" for x in more]
        if ask:                                    # what the Director's ✨ needs; it takes these off before the writer (D-437)
            sc["enhance"], sc["folder"] = ask, folder
            if sysm:
                sc["system"] = sysm
        out = S.add_scene(prev, sc)
        n = len(out["scenes"])
        if sc["source"] == "LLM" and not sc["story"]:
            notes.append("No story: the LLM will invent a fitting moment.")
        rep = {"n": n, "source": sc["source"], "media": len(sc["media"]), "summary": S.summary(sc), "notes": notes,
               "clips": {m["tag"]: {"file": os.path.basename(m["file"]),
                                    **{k: m[k] for k in ("w", "h", "dur_s", "has_sound") if k in m}}
                         for m in sc["media"] if m["kind"] == "clip"},
               "duration": sc["duration"], **({"edit": sc["edit"]} if sc.get("edit") else {}),
               "preflight": sc["preflight"], "chained": sc["preflight"]["effective"]["chained"], "enhance": enh,
               "keep": {b: S.kept_text(enh.get(b)) for b in ("pics", "audio")},
               "ports": {p: len(v) for p, v in ports.items()},
               "stamp": f"{time.time():.6f}"}     # D-498: a report ComfyUI sends again (cached) is told from a new one
        if still:
            rep["edit_pictures"] = {m["tag"]: {"w": m.get("w"), "h": m.get("h")}
                                    for m in sc["media"] if m.get("image_role") == "edit" and m["k"] == 1}
        say(f"{_TAG} scene {n}: {sc['source']} · {rep['summary']}")
        return {"ui": {"scene_report": [json.dumps(rep)]}, "result": (out,)}

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
