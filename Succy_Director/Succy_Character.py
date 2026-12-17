# ====================================================================== #
#  Succy Character — the node (D5 of SPEC_DIRECTOR sez. 3, D-415). Glue  #
#  only: WHO the character is, never what she does.                      #
#    in    cast (the Characters before: they chain), image_1..8 (IMAGE,  #
#          the sockets grow; a batch = many pictures), voice_1..4        #
#          (AUDIO, they grow too), clip (a VIDEO of her, optional)       #
#    face  name (= @Name in the Director), description, per block        #
#          (Images / Voices / Description) ✨ LLM enhance + focus, the   #
#          result under the block (🔒 = hers, never rewritten)           #
#    out   cast = the Cast before + this person (director_cast)          #
#  The drawers (D-421): one numbered list per department (🖼 pictures + #
#  clips, 🔊 voices); a row is a file she dropped (input/succy) or a    #
#  wired socket, with a fixed @tag (@Anna_img_3) and her note.           #
#  Pictures and voices are saved once, by content, in ComfyUI's          #
#  user/succy/director/media/ (same picture = same file = same cache).   #
#  D-496 A: no engine here any more. ✨ on = the DIRECTOR asks its       #
#  engine that sees, with every other ✨ of the film (one model loaded  #
#  once); the face shows the last ✨ of these pictures from the cache    #
#  (director_cast.peek) or "✨ at the next Director Run", and the        #
#  Director's event when it has written.                                  #
#  She brings her face and her voice. The Director brings the words.     #
# ====================================================================== #
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import director_inputs as inputs
import director_cast as C  # noqa: E402
import director_media as M
from director_image import still_cast  # noqa: E402
from director_media import clip_of, from_input, save_images, save_voices  # noqa: E402,F401  (the tests reach them here too)
import director_llm as L  # noqa: E402

from _succy_common import say  # noqa: E402

_TAG = "[Succy Character]"
IMAGES = [f"image_{i + 1}" for i in range(C.MAX_IMAGES)]
VOICES = [f"voice_{i + 1}" for i in range(C.MAX_VOICES)]


def media_dir():
    d = L.user_dir("director", "media")
    os.makedirs(d, exist_ok=True)
    return d


def input_dir():
    """ComfyUI's input folder: the drawer's files are uploaded there (subfolder succy), like the Load nodes' pictures."""
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:
        return ""


def cache():
    """The same file as the Director's prompts (SPEC 3.1: user/succy/llm/cache.json)."""
    return L.Cache(os.path.join(L.user_dir("llm"), "cache.json"))


def keys():
    """The API keys file of the Succy LLM (never in the workflow)."""
    return L.Keys(os.path.join(L.user_dir("llm"), "keys.json"))


class Succy_Subject:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "", "tooltip": "One word: it becomes @Name in the Director's scenes. Empty = Subject_N, "
                                                       "N = its place on the cast chain."}),
                "description": ("STRING", {"default": "", "multiline": True,
                                           "tooltip": "What this Subject is, in your words (a character, a creature, an outfit, a prop, a place). No actions: those go in the Scenes."}),
                "options": ("STRING", {"default": "{}", "tooltip": "Packed by the node: per block ✨ LLM enhance, focus, 🔒 and your text."}),
            },
            "optional": {
                "cast": ("SUCCY_CAST", {"tooltip": "The Subjects before this one: they chain into one Cast."}),
                **{n: ("IMAGE", {"lazy": True, "tooltip": "Pictures of this Subject (a batch = many pictures). Plug the last one and another opens."}) for n in IMAGES},
                **{n: ("AUDIO", {"lazy": True, "tooltip": "The voice (Character / Creature) or its sounds (Cloth / Item / Background / Style); a batch = many. Plug the last one and another opens."}) for n in VOICES},
                "clip": ("VIDEO", {"lazy": True, "tooltip": "Optional: a video of this Subject (a file loaded by a video loader)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
        }

    RETURN_TYPES = ("SUCCY_CAST",)
    RETURN_NAMES = ("cast",)                         # D-496 A: cast only (engine and text gone, no migration: her call)
    OUTPUT_TOOLTIPS = ("The Cast before + this Subject: chain the next Subject, or wire it to the Director.",)
    FUNCTION = "run"
    OUTPUT_NODE = True        # runs alone too: the face shows what the cache already knows about them
    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"

    def check_lazy_status(self, options="{}", unique_id=None, dynprompt=None, **kw):
        still = inputs.still(dynprompt, unique_id)
        is_video = C.options_of(options)["subject_type"] == "Video"
        if is_video:
            if still:
                return []
            return [k for k in ("clip",) if k in kw and kw[k] is None]
        want = IMAGES if still else (*IMAGES, *VOICES, "clip")
        return [k for k in want if k in kw and kw[k] is None]

    def run(self, name="", description="", options="{}", cast=None, clip=None, unique_id=None, dynprompt=None, **media):
        still = inputs.still(dynprompt, unique_id)
        opts = C.options_of(options)
        is_video = opts["subject_type"] == "Video"
        folder, base = media_dir(), input_dir()
        notes = []
        ports = {n: save_images(media.get(n), folder) for n in IMAGES if not is_video and media.get(n) is not None}
        if not still and not is_video:
            ports.update({n: save_voices(media.get(n), folder) for n in VOICES if media.get(n) is not None})
        if not still and clip is not None:
            clp = clip_of(clip)
            if clp and is_video:
                trim = M.trim_of(clip)
                if trim:
                    # Do not keep whole-file timing if the selected interval is unreadable.
                    clp = {"file": clp["file"], "hash": clp["hash"], **trim, **M.video_metadata(clp["file"], **trim)}
            ports["clip"] = [clp] if clp else []
            if clp is None:
                notes.append("The clip is not a file on disk: it is left out (load it with a video loader).")
        rows = opts["items"]
        if is_video:
            rows = [] if still else [r for r in rows if isinstance(r, dict) and r.get("kind") == "clip"]
        elif still:
            rows = [r for r in rows if isinstance(r, dict) and r.get("kind") == "image"]
        imgs, voices, clips, more = C.drawer(rows, ports, lambda rel, kind: from_input(rel, kind, base, folder) if base else None)
        clip_meta_rep = None
        if is_video:
            imgs, voices, clips = [], [], clips[:1]
            if clips:
                media_row = clips[0]
                for src, dst in (("w", "width"), ("h", "height")):
                    if src in media_row:
                        media_row[dst] = media_row[src]
                src_row = next((r for r in rows if isinstance(r, dict) and r.get("kind") == "clip" and r.get("n") == clips[0].get("n")), None)
                clip_meta_rep = {k: clips[0][k] for k in ("n", "has_sound", "dur_s", "frames", "width", "height", "fps", "in_s", "out_s") if clips[0].get(k) is not None}
                if src_row:
                    clip_meta_rep["src"] = src_row.get("port") or src_row.get("file") or ""
        notes += more
        is_auto = not bool(str(name or "").strip())
        name = C.auto_name(name, cast)                                  # D-430: empty = Subject_N (cast chain order)
        try:
            items = C.person(name, description, imgs, voices, clips, options, unique_id, auto_name=is_auto)
            C.add_to_cast(cast, items)                                   # the name check first: no call for a doomed Run
            enh = C.peek(still_cast(items) if still else items, cache())                                 # D-496 A: the Director asks, the face peeks
            out = C.add_to_cast(cast, items)
        except (ValueError, L.LLMError) as e:
            raise ValueError(f"{_TAG} {e}")
        rep = {"name": name.strip(), "images": len(imgs), "voices": len(voices), "clip": bool(clips), "clips": len(clips),
               "cast": [c["name"] for c in C.people(out)], "enhance": enh, "notes": notes, "handles": C.handles(items),
               "ports": {p: len(v) for p, v in ports.items()},
               **({"clip_meta": clip_meta_rep} if clip_meta_rep else {}),
               "stamp": f"{time.time():.6f}"}     # D-498: a report ComfyUI sends again (cached) is told from a new one
        say(f"{_TAG} @{rep['name']}: {len(imgs)} picture(s), {len(voices)} voice(s), {len(clips)} clip(s) · Cast of {len(rep['cast'])}")
        return {"ui": {"char_report": [json.dumps(rep)]}, "result": (out,)}

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
