# ====================================================================== #
#  Succy Cast Stack — parallel Cast combiner & reorderer.           #
#  Glue only: merges wired SUCCY_CAST slots in the user's stack order.   #
#  She prefers them lined up cleanly before they walk onto the set.      #
# ====================================================================== #
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import director_cast as C  # noqa: E402
from _succy_common import say  # noqa: E402

_TAG = "[Succy Cast Stack]"
SLOTS = [f"cast_{i}" for i in range(1, C.MAX_STACK_SLOTS + 1)]


class Succy_Cast_Stack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stack": ("STRING", {"default": "[]", "tooltip": "Packed stack order and ON/OFF switches [{slot, on}]."}),
            },
            "optional": {
                **{s: ("SUCCY_CAST", {"tooltip": "Subject (or Cast chain) in this slot."}) for s in SLOTS},
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("SUCCY_CAST",)
    RETURN_NAMES = ("cast",)
    OUTPUT_TOOLTIPS = ("Merged Cast in stack order: wire to Succy Director (or another Subject / Stack).",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    SUCCY_CACHE = "none"
    CATEGORY = "Succy Pack"

    def run(self, stack="[]", unique_id=None, **slots):
        present = [s for s in SLOTS if slots.get(s) is not None]
        entries = C.resolve_stack_entries(SLOTS, stack, present)
        active_wires = []
        skipped = []
        for entry in entries:
            slot = entry["slot"]
            if entry["on"]:
                active_wires.append(slots[slot])
            else:
                names = [p["name"] for p in C.people(slots[slot])]
                skipped.append(f"{slot} ({', '.join('@' + n for n in names) or 'empty'})")
        try:
            out = C.merge_casts(active_wires)
        except ValueError as e:
            raise ValueError(f"{_TAG} {e}")
        notes = [f"Skipped (OFF in stack): {', '.join(skipped)}."] if skipped else []
        cast_names = [p["name"] for p in C.people(out)]
        rep = {
            "active": len(active_wires),
            "off": len(skipped),
            "cast": cast_names,
            "notes": notes,
            "stamp": f"{time.time():.6f}",
        }
        say(f"{_TAG} {len(cast_names)} character(s) active" + (f" · {len(skipped)} off" if skipped else ""))
        return {"ui": {"stack_report": [json.dumps(rep)]}, "result": (out,)}

# Node names (and the class mapping) live ONLY in the pack's __init__.py (NODES).
