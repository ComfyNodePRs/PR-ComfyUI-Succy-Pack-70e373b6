# ====================================================================== #
#  Succy Scene Inspector — the node (SPEC_SCENE_INSPECTOR sez. 10-11,    #
#  D-587). Glue only: the brain is director_inspect.inspect().           #
#    in    run (the Director's, or a Scene Collect's: the next pass)     #
#    face  ◀ N ▶ one scene at a time: its media as squares (off = gone  #
#          from that scene), LLM / Manual (a correction request for the  #
#          Director's writer, or the prompt by hand), Restore original,  #
#          the seed = its Scene's own (both ways, the face does it)      #
#    out   run (the same wire, with her last word: to the Bridge)        #
#  Nothing written to disk but the Director's own LLM cache.             #
#  The Director proposes. She disposes.                                  #
# ====================================================================== #
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
H3 = os.path.join(os.path.dirname(HERE), "Succy_H3")
for _p in (HERE, H3):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import director_inspect as I  # noqa: E402
import director_llm as L  # noqa: E402
import director_run as R  # noqa: E402

from _succy_common import say  # noqa: E402

_TAG = "[Succy Scene Inspector]"


def _llm_dir():
    return L.user_dir("llm")


def cache():
    """The Director's own prompts cache (user/succy/llm/cache.json): a correction asked once is never asked again."""
    return L.Cache(os.path.join(_llm_dir(), "cache.json"))


def keys():
    return L.Keys(os.path.join(_llm_dir(), "keys.json"))


def system_text(name):
    try:
        return L.system_file(name)
    except ValueError as e:
        raise ValueError(f"{_TAG} {e}")


def _stop():
    """Cancel in ComfyUI -> the writer's call stops at once (the Director's own check, not a copy)."""
    import Succy_Director as DN
    return DN._stop()


class Succy_Scene_Inspector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # D-596 (rerun wiring, round 2): ONE wire, `run`: the Director's (pass 1) or a Scene Collect's (the next pass)
                "run": ("SUCCY_RUN", {"tooltip": "From the Director: its scenes. From a Scene Collect's `run`: the next pass (a seed, or a prompt by hand, per scene). Out: the same, with your last word on each."}),
            },
            "optional": {
                "edits": ("STRING", {"default": "{}", "tooltip": "Packed by the node: your corrections, scene by scene."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("SUCCY_RUN",)
    RETURN_NAMES = ("run",)
    OUTPUT_TOOLTIPS = ("The same wire with your corrections: wire it to the Scene Bridge.",)
    FUNCTION = "run"
    OUTPUT_NODE = True        # runs alone too: she reads the scenes before any video
    SUCCY_CACHE = "none"      # it may call the writer: never pre-computed; the answers live in the Director's cache (same = no call)
    CATEGORY = "Succy Pack"

    def run(self, run=None, edits="{}", unique_id=None, **_old):
        scenes = run                   # D-596: the wire is `run`; what it carries is still the film's scenes
        if not isinstance(scenes, dict):
            raise ValueError(f"{_TAG} nothing on `run`: wire the Director's `run` output here (or a Scene Collect's).")
        if scenes.get("_succy") == "succy_scene_run":      # one scene's lap, from a Scene Bridge: not a film
            raise ValueError(f"{_TAG} `run` comes from a Scene Bridge: wire the Director's `run`, or a Scene Collect's.")
        profile = I._profile(scenes)
        family = profile.NAME
        edits = I.edits_for(edits, family)
        if I.is_plan(scenes):          # D-595: after a Collect = the next pass, her seed / words / LLM request per scene
            try:                       # her 20/11: an LLM request here too (the Director's writer rides on the plan)
                wire, rep = I.inspect_pass(scenes, I.pass_edits_of(edits), server_of=lambda e: L.server_of(e, keys()), cache=cache(),
                                           system_text=system_text, log=lambda m: say(f"{_TAG} {m}"), stop=_stop())
            except (ValueError, L.LLMError) as e:
                raise ValueError(f"{_TAG} {e}")
            say(f"{_TAG} pass {rep['pass']} · {len(rep['scenes'])} scene(s) · {len(rep['edited'])} with your word"
                + (f" · {rep['calls']} call(s)" if rep["calls"] else ""))
            return {"ui": {"inspector_report": [json.dumps({**rep, "family": family}, ensure_ascii=False)]}, "result": (wire,)}
        try:
            wire, rep = I.inspect(scenes, I.edits_of(edits), prof_mod=profile, resolve=profile.resolve,
                                  writer=scenes.get("writer"), server_of=lambda e: L.server_of(e, keys()), cache=cache(),
                                  system_text=system_text, log=lambda m: say(f"{_TAG} {m}"), stop=_stop())
        except (ValueError, L.LLMError) as e:
            raise ValueError(f"{_TAG} {e}")
        n_ed = len(rep["edited"])
        for r in rep["scenes"]:
            for w in r["warnings"]:
                if "another Scene" in w:
                    say(f"{_TAG} scene {r['n']}: {w}")
        say(f"{_TAG} {len(rep['scenes'])} scene(s) · {n_ed} with your word" + (f" · {rep['calls']} call(s)" if rep["calls"] else ""))
        return {"ui": {"inspector_report": [json.dumps({**rep, "family": family}, ensure_ascii=False)]}, "result": (wire,)}

def thumb(name):
    """Her 19/11: the Inspector's tiles show the pictures like the Scene's CAST: a small copy of one file of the Director's media
    folder (by its hash name), or None."""
    return I.thumb_bytes(name, L.user_dir("director", "media"))


try:
    from aiohttp import web
    from server import PromptServer
except Exception:                           # pragma: no cover (tests, the bench)
    PromptServer = None

if PromptServer is not None and getattr(PromptServer, "instance", None) is not None \
        and not getattr(PromptServer.instance, "_succy_inspector_routes", False):
    PromptServer.instance._succy_inspector_routes = True

    @PromptServer.instance.routes.get("/succy/director/thumb")
    async def _director_thumb(request):
        # read only: a small PNG of one picture in the Director's media folder, by its hash name (nothing else can be named)
        from _succy_common import refused, same_origin
        if not same_origin(request):
            return refused()
        import asyncio
        data = await asyncio.to_thread(thumb, request.query.get("f", ""))
        if data is None:
            return web.Response(status=404)
        return web.Response(body=data, content_type="image/png", headers={"Cache-Control": "max-age=3600"})


# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
