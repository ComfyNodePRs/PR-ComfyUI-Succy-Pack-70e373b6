# ====================================================================== #
#  Succy Director — the node (D6 of SPEC_DIRECTOR sez. 5, D-416). Glue   #
#  only: the brain is director_run.direct().                             #
#    in    cast (the last Character), scenes (the last Scene; none =     #
#          its own story is scene 1), profile (the H3 Profile, D7; none  #
#          = H3 defaults), engine (the writer, text only), engine_sees / #
#          engine_hears (D-496 A: every ✨ of the film, asked here)      #
#    face  system, calls, write (+ scene N), retries, story; a row per   #
#          Character block and per scene, live during the Run            #
#    out   run (the project with the prompts written + the profile: the  #
#          Scene Bridge takes ONE wire, D-596; the prompts: on the face) #
#  Files: user/succy/llm/ (cache, keys, systems/*.md).                   #
#  She says what she wants. I make everyone else say it properly.        #
# ====================================================================== #
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
H3 = os.path.join(os.path.dirname(HERE), "Succy_H3")
for _p in (HERE, H3):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import director_llm as L  # noqa: E402
import director_run as R  # noqa: E402

from _succy_common import say  # noqa: E402

_TAG = "[Succy Director]"


def _user_dir():
    return L.user_dir("llm")


def system_presets():
    """Her own systems: user/succy/llm/systems/*.md (D-437: one reader for the whole pack, director_llm)."""
    return L.system_presets()


def system_text(name):
    try:
        return L.system_file(name)
    except ValueError as e:
        raise ValueError(f"{_TAG} {e}")


def cache():
    return L.Cache(os.path.join(_user_dir(), "cache.json"))



def keys():
    return L.Keys(os.path.join(_user_dir(), "keys.json"))


def notify(event, node_id, payload):
    """A line to a face during the Run (send_sync, like the pack's other live nodes). Outside ComfyUI: nothing."""
    if not node_id:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(event, {"node_id": str(node_id), **payload})
    except Exception:
        pass


def _stop():
    """Cancel in ComfyUI -> the call being streamed stops at once (comfy's own check). Outside ComfyUI: None."""
    try:
        import comfy.model_management as mm
        return mm.throw_exception_if_processing_interrupted
    except Exception:
        return None


# D-470: the model family the Director writes for (its profile: the prompt's format, the Bridge's adapter). One today.
FAMILIES = {"MiniMax H3": "h3_profile", "MiniMax H3 Image": "h3_image_profile"}


def packed_options(options):
    try:
        o = json.loads(options) if isinstance(options, str) else dict(options or {})
    except Exception:
        o = {}
    return o if isinstance(o, dict) else {}


def known(what, value, names):
    """D-752: a value that may come from a wire -> itself when it is one of `names`, else the Run stops and says them all."""
    if not isinstance(value, str) or value not in names:
        raise ValueError(f"{_TAG} {what} {value!r} is not known here (there is: {', '.join(names)}).")
    return value


def family_of(options):
    """Resolve the family chosen on the Director face."""
    fam = str(packed_options(options).get("family") or next(iter(FAMILIES)))
    if fam not in FAMILIES:
        raise ValueError(f"{_TAG} model family '{fam}' is not known here (there is: {', '.join(FAMILIES)}).")
    return FAMILIES[fam]


def kept_of(options):
    """D-429: the packed options -> {n: her prompt} when 🔒 Keep & edit is on (else {})."""
    o = packed_options(options)
    family = o.get("family") or next(iter(FAMILIES))

    def selected(key):
        value = o.get(key)
        if isinstance(value, dict):
            return value.get(family)
        if key == "out_lock" and isinstance(o.get("out_text"), dict):
            return value
        return value if family == next(iter(FAMILIES)) else None

    return R.kept_of(selected("out_text")) if selected("out_lock") is True else {}


def system_names():
    return [*L.SYSTEMS, *L.SYSTEM_RETIRED, *system_presets()]


NOT_WIRED = object()          # the ring's wire may bring None: that is a wrong value, not an unplugged ring
DOOR = "COMBO,STRING"


class Succy_Director:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # D-518: the retired JSON mode stays a valid value (a saved workflow still queues) and writes "explained"
                "system": (system_names(), {"default": L.SYSTEM_EXPLAINED,
                           "tooltip": "explained = our guide that explains, no examples (default). auto = the profile's official guide "
                                      "(base or full-reference, with examples). Your own: user/succy/llm/systems/*.md."}),
                "calls": (list(L.CALLS), {"default": L.CALLS[0],
                          "tooltip": "one per scene = short requests (small models). whole film = one call, the scenes in blocks (big models)."}),
                "write": (list(L.WRITE), {"default": L.WRITE[0], "tooltip": "Which scenes get written. A Text scene is hers: never."}),
                "scene_n": ("INT", {"default": 1, "min": 1, "max": 99, "tooltip": "With write = scene N: which one."}),
                "retries": ("INT", {"default": 1, "min": 0, "max": 3,
                                    "tooltip": "A red scene is asked again with its errors this many times, then it stays red."}),
                "story": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "Only without Scenes wired: this IS scene 1 (everybody of the Cast in it)."}),
            },
            "optional": {
                "cast": ("SUCCY_CAST", {"tooltip": "The last Character of the chain."}),
                "scenes": ("SUCCY_SCENE", {"tooltip": "The last Scene of the chain (none = the story above is scene 1)."}),
                "engine": ("SUCCY_LLM", {"tooltip": "A Succy LLM (its 'engine' output): it writes the scenes' prompts from words only "
                                                    "(the Characters' tags, notes and ✨). Any text model will do."}),
                # D-496 A: every ✨ of the film is asked here, grouped by engine (the one that hears, then the one that sees)
                "engine_sees": ("SUCCY_LLM", {"tooltip": "engine (sees) — a Succy LLM that sees: ✨ of the Characters' looks and the "
                                                         "Scenes' pictures. Unplugged = the writer, if it sees; else no ✨ of pictures."}),
                "engine_hears": ("SUCCY_LLM", {"lazy": True, "tooltip": "engine (hears) — a Succy LLM that hears: ✨ of the Scenes' audio. Unplugged = "
                                                          "the writer, if it hears; else no ✨ of audio."}),
                "track": ("SUCCY_TRACK", {"lazy": True, "tooltip": "Master Audio Track (Succy - 🎵Audio Track): overrides slice durations, lyrics/notes, and Exclusive/Shared audio across Scenes."}),
                "options": ("STRING", {"default": '{"succy_protocol": true}', "tooltip": "Packed by the node: the model family, 🔒 Keep & edit of the prompts (yours, edited)."}),
                # D-752: the ring before the Model family menu (the menu itself is packed in `options`); unplugged = the menu
                "family": (DOOR, {"forceInput": True, "tooltip": "The model family from a wire (a text or a combo): " + " / ".join(FAMILIES) + "."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    # D-596 (rerun wiring, round 2): ONE wire out, `run`, the same type from here to the last Collect; `prompts` (STRING) gone:
    # the prompts are read on the face (and copied from there)
    RETURN_TYPES = ("SUCCY_RUN",)
    RETURN_NAMES = ("run",)
    OUTPUT_TOOLTIPS = ("The scenes with their prompts written and the profile inside: wire it to a Scene Inspector or the Scene Bridge.",)
    FUNCTION = "run"
    OUTPUT_NODE = True        # runs alone too: the prompts are what she wants to see before any video
    SUCCY_CACHE = "none"      # the prompts' cache lives on disk (user/succy/llm/cache.json): same request = no call
    CATEGORY = "Succy Pack"

    @classmethod
    def VALIDATE_INPUTS(cls, system=None, input_types=None):
        """D-752: naming `input_types` turns ComfyUI's own type check off (a text on the `system` list is refused by it), so every
        wire is checked here, `system` as a text / combo. Naming `system` does the same for its list: the one saved is checked here,
        a wired one (None now) in run()."""
        from comfy_execution.validation import validate_node_input
        wants = {k: v[0] for part in ("required", "optional") for k, v in cls.INPUT_TYPES()[part].items()}
        wants["system"] = DOOR
        for name, got in (input_types or {}).items():
            if not validate_node_input("COMBO" if name in ("system", "family") and isinstance(got, list) else got, wants.get(name, "*")):
                return f"{name}: the wire brings {got}, it takes {wants[name]}"
        if system is not None and system not in system_names():
            return f"System {system!r} is not known here (there is: {', '.join(system_names())})"
        return True

    def check_lazy_status(self, options="{}", family=NOT_WIRED, **kw):
        from h3_plan import caps_of
        if family is NOT_WIRED:
            family = packed_options(options).get("family")
        if not caps_of(family)["audio"]:
            return []
        return [k for k in ("engine_hears", "track") if k in kw and kw[k] is None]

    def run(self, system=L.SYSTEM_AUTO, calls=L.CALLS[0], write=L.WRITE[0], scene_n=1, retries=1, story="", cast=None,
            scenes=None, engine=None, engine_sees=None, engine_hears=None, track=None, options="{}", family=NOT_WIRED, unique_id=None):
        import director_scene as S
        lines = []
        options = packed_options(options)
        from h3_plan import caps_of
        known("System", system, system_names())
        by_wire = family is not NOT_WIRED
        if by_wire:                                     # D-752: from here on the same as the menu set by hand
            options["family"] = known("model family", family, FAMILIES)
        family = options.get("family") or next(iter(FAMILIES))
        if not caps_of(family)["time"]:
            system = L.SYSTEM_EXPLAINED

        def log(msg):                                   # D-418: every step in ComfyUI's console too (a long wait says why)
            lines.append(msg)
            say(f"{_TAG} {msg}")
        # D-526 (hers): a new Run starts on a clean face, never over the last Run's rows. Fresh sheets first, darling.
        notify(R.EVENT_ROW, str(unique_id or ""), {"start": True} if family == next(iter(FAMILIES)) and not by_wire else {"start": True, "family": family})
        try:
            got = R.direct(cast, S.chain_of(scenes) if scenes is not None else [], engine,
                           profile=family_of(options), story=story, system=system, system_text=system_text(system), calls=calls,
                           write_mode=write, scene_n=scene_n, retries=retries, cache=cache(), keys=keys(),
                           notify=notify, node_id=str(unique_id or ""), log=log, stop=_stop(), kept=kept_of(options),
                           eyes=engine_sees, ears=engine_hears, track=track, relay_finish=bool(options.get("relay_finish")),
                           scene_movie=bool(options.get("scene_movie")), tunes=options.get("tunes"),
                           succy_protocol=options.get("succy_protocol"),
                           writer_switches={
                               k: value for k, value in options.items()
                               if k in L.structured.DEFAULTS} if system == L.structured.SYSTEM else None)
        except (R.DirectorError, L.LLMError) as e:
            raise ValueError(f"{_TAG} {e}")
        if engine:      # D-587: the Scene Inspector corrects a scene with THIS writer (same rules), no socket of its own
            got["wire"]["writer"] = {"engine": engine, "system": system, "retries": retries}
        rep = got["report"]
        rep["rows"] = R.summary_rows(rep)
        rep["log"] = lines[-40:]
        rep["prompts"] = got["prompts"]
        n_red = sum(1 for r in rep["scenes"] if r["status"] == "red")
        say(f"{_TAG} {len(rep['scenes'])} scene(s) · {rep['calls']} call(s)" + (f" · {n_red} red" if n_red else ""))
        return {"ui": {"director_report": [json.dumps(rep)]}, "result": (got["wire"],)}

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
