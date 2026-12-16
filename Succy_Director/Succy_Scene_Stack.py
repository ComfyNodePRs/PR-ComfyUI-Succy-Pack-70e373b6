# ====================================================================== #
#  Succy Scene Stack — parallel Scene combiner & reorderer.              #
#  Glue only: merges wired SUCCY_SCENE slots in the user's stack order.  #
#  Every scene hits its mark; the director only sees the final cut.      #
# ====================================================================== #
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import director_scene as S  # noqa: E402
from _succy_common import say  # noqa: E402

_TAG = "[Succy Scene Stack]"
SLOTS = [f"scene_{i}" for i in range(1, S.MAX_STACK_SLOTS + 1)]


class Succy_Scene_Stack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stack": ("STRING", {"default": "[]", "tooltip": "Packed stack order and ON/OFF switches [{slot, on}]."}),
            },
            "optional": {
                **{s: ("SUCCY_SCENE", {"tooltip": "Scene (or Scene chain) in this slot."}) for s in SLOTS},
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("SUCCY_SCENE",)
    RETURN_NAMES = ("scenes",)
    OUTPUT_TOOLTIPS = ("Merged Scenes in stack order: wire to Succy Director (or another Scene / Stack).",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"

    def run(self, stack="[]", unique_id=None, **slots):
        present = [s for s in SLOTS if slots.get(s) is not None]
        entries = S.resolve_stack_entries(SLOTS, stack, present) if hasattr(S, "resolve_stack_entries") else _resolve(stack, present)
        active_wires = []
        skipped = []
        for entry in entries:
            slot = entry["slot"]
            if entry["on"]:
                active_wires.append(slots[slot])
            else:
                count = len(S.chain_of(slots[slot]))
                skipped.append(f"{slot} ({count} scene(s))")
        if present and not active_wires:
            raise ValueError(f"{_TAG} All {len(present)} wired Scene slot(s) are OFF — turn at least one ON before Run.")
        try:
            out, norm_notes = S.merge_scenes(active_wires)
        except ValueError as e:
            raise ValueError(f"{_TAG} {e}")
        notes = list(norm_notes)
        if skipped:
            notes.append(f"Skipped (OFF in stack): {', '.join(skipped)}.")
        scenes = out["scenes"]
        total_s = round(sum(float(sc["preflight"]["effective"]["duration"]) for sc in scenes), 3)
        rep = {
            "active": len(active_wires),
            "off": len(skipped),
            "scenes": len(scenes),
            "duration": total_s,
            "notes": notes,
            "stamp": f"{time.time():.6f}",
        }
        say(f"{_TAG} {len(scenes)} scene(s) · {total_s:.2f} s" + (f" · {len(skipped)} off" if skipped else ""))
        return {"ui": {"stack_report": [json.dumps(rep)]}, "result": (out,)}


def _resolve(raw_stack, present):
    import director_cast as C
    return C.resolve_stack_entries(SLOTS, raw_stack, present)

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
