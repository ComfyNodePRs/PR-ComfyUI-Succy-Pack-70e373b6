"""MiniMax H3 Image. Only selected photographs and one independent still per scene."""
from pathlib import Path
import copy
import re

try:
    import h3_plan as P
except ImportError:
    from . import h3_plan as P

import director_project as DP

NAME = "MiniMax H3 Image"
VERSION = 3                     # D-771: fewer words. D-770: one paragraph of Subjects. In the writer's key: no answer of the old form comes back
LIMITS = P.FAMILY_LIMITS[NAME]
CAPS = P.caps_of(NAME)
GUIDE = Path(__file__).with_name("systems") / "h3_image_explained.md"


def limits():
    # The number in limits.json is advice, never a truncation boundary.
    return {"slots": {"image": None, "video": 0, "audio": 0, "time": CAPS["time"]}, "frames": 1,
            "modes": ["Reference", "Text only"], "recommended_images": LIMITS["images"]}


def project_inputs(cast, chain):
    """Project before enhancement, including for a writer that can also hear.
    The input wires may be shared with a video Director. Never edit either.
    """
    import director_scene as S
    from director_image import still_cast, visual_request

    visible = []
    for item in cast:
        if item["kind"] == "person":
            item = {**item, "voice": None, "voices": [], "voice_note": "", "clip": None, "clips": []}
        if item["kind"] not in ("sound", "clip"):
            visible.append(item)
    scenes = []
    for original in chain:
        sc = {k: copy.deepcopy(original[k]) for k in
              ("node_id", "seed", "cast", "cast_nobody", "who_all", "source", "folder", "system") if k in original}
        story = visual_request(original.get("story", ""))
        mode = original.get("image_mode") or original.get("mode")
        sc.update(story=story, who=S.mentions(story), attach=CAPS["attach"][0],
                  mode=mode if mode in limits()["modes"] else "auto",
                  media=[dict(m) for m in original.get("media", ())
                         if m["kind"] == "image" and m["role"] == "reference"])
        if sc["media"] and (original.get("enhance") or {}).get("pics"):
            sc["enhance"] = {"pics": True}
        scenes.append(sc)
    return still_cast(visible), scenes


def resolve(project):
    """An absent slot belongs to no picture. A shorter scene cannot inherit the previous tail."""
    fields = {k: P.BASE_FIELDS[k] for k in ("prompt", "prompt_source", "mode", "negative", "label", "seed")}
    count = max((int(k[3:]) for seg in project["segments"] for k in seg["fields"]
                 if re.fullmatch(r"pic\d+", k)), default=0)
    fields.update({f"pic{i}": (None, None) for i in range(1, count + 1)})
    return DP.resolve(project, fields)


def scenes(project, ctx=None):
    """Reuse the H3 picture numbering and recipe hashes without running the AV timeline."""
    by_id, by_name = DP.cast_index(project)
    result = []
    for row, seg in zip(resolve(project), project["segments"]):
        values = row["values"]
        mode = "Text only" if values["mode"] == "Text only" else "Reference"
        values.update(mode=mode, attach=CAPS["attach"][0])
        slots = {**limits()["slots"], "image": sum(k.startswith("pic") for k in values)}
        pictures, counts = P.refs(values, by_id, mode, values["attach"], {"slots": slots})
        media = [DP.media(by_id.get(r["ref"]), r.get("k"), by_id) for r in pictures]
        recipe = {"family": NAME, "refs": media}
        # Only surviving slots count. Inspector exclusions can remove or renumber the source.
        source = next((r for r in pictures if by_id.get(r["ref"], {}).get("image_role") == "edit"), None)
        if source:
            row["edit_source"] = source
            recipe["edit_source"] = source["tag"]
        text = values["prompt"]
        if isinstance(text, dict):
            text = text.get("text", "")
        notes = []
        if values["prompt_source"] == "LLM":
            text = (seg.get("llm") or {}).get("text", "")
            if not text.strip():                # audit 03: never a picture from no words (the Bridge stops on it)
                notes.append(DP.note("R19", "block", "prompt", "Not written yet for its request as it is now: run the Director "
                                     "with Write all, or scene N on this scene."))
        else:
            # Drawer tags describe this scene only. Project ids cannot identify @img_1 across scenes.
            from director_llm import _at_tags, AT_WORD
            tags = _at_tags(pictures, by_id)
            text = AT_WORD.sub(lambda m: tags.get(m[0].lower(), m[0]), text)
            text, notes = P.compile_prompt(text, pictures, by_name, by_id, mode)
        if len(pictures) > LIMITS["images"]:
            notes.append(DP.note("slots", "warn", "refs", f"{len(pictures)} pictures selected. "
                                 f"Above {LIMITS['images']} memory use grows. All pictures are kept."))
        result.append({**row, "refs": pictures, "counts": counts, "mode": mode, "attach": values["attach"],
                       "prompt": text, "recipe": recipe, "notes": notes})
    # Pass 1 supplies the budget only after the Inspector has compacted the slots.
    budget = (ctx or {}).get("canvas")
    if budget:
        sources = [(s["n"], by_id[s["edit_source"]["ref"]]) for s in result if s.get("edit_source")]
        film = P.edit_canvas(sources, budget)
        if film:
            result[0]["notes"].extend(film["notes"])
            for s in result:
                s["canvas"] = film
                if film["match"]:
                    s["states"] = {"size": {"on": False, "show": True, "rule": "R42",
                                            "why": "Match Edit", "value": film["size"]}}
                if film["size"]:
                    s["recipe"]["size"] = [film["size"]["w"], film["size"]["h"]]
    for s in result:
        s["key"] = DP.take_key(s["recipe"])
    return result


def refs(scene):
    return [{**pic, "role": "reference"} for pic in scene["refs"]]


def untagged(scene):
    return []


def timing(scene):
    return {}


def prompt_format(scene):
    fields = ["subject_definitions", "summary", "retention_analysis"] if scene["refs"] else []
    return {"fields": fields + ["detailed_description"], "format": "image"}


def alignment_line(scene, last_shot=1):
    return ""


def writer_guide(scene=None):
    return GUIDE.read_text(encoding="utf-8").strip()
