"""Runtime-only capability stamp for upstream nodes shared by multiple Directors."""
import json

STILL = "_succy_still_inputs"
SOURCES = {"Succy_Scene", "Succy_Subject"}
STACKS = {"Succy_Cast_Stack", "Succy_Scene_Stack"}


def stamp(prompt):
    """Mark the execution graph, never the serialized workflow or its packed options.

    The stamp participates in Comfy's cache signature. A Subject evaluated without
    voices must run again when a downstream Director switches back to video.
    """
    directors = [n for n in prompt.values() if isinstance(n, dict) and n.get("class_type") == "Succy_Director"]
    if not directors:
        return
    from h3_plan import caps_of
    visual, timed = set(), set()
    for director in directors:
        inputs = director.get("inputs") or {}
        options = inputs.get("options", {})
        wired = isinstance(inputs.get("family"), (tuple, list))     # D-752: known only at the Run, so nothing is switched off
        try:
            options = json.loads(options) if isinstance(options, str) else options
        except ValueError:
            options = {}
        family = options.get("family") if isinstance(options, dict) else None
        caps = caps_of(family)
        seen = timed if wired or caps.get("time", True) else visual
        todo = [inputs.get("cast"), inputs.get("scenes")]
        while todo:
            link = todo.pop()
            if not isinstance(link, (tuple, list)) or len(link) != 2:
                continue
            nid = str(link[0])
            if nid in seen:
                continue
            node = prompt.get(nid) or {}
            kind = node.get("class_type")
            ins = node.get("inputs") or {}
            seen.add(nid)
            if kind in SOURCES:
                todo.extend((ins.get("cast"), ins.get("scenes")))
            elif kind in STACKS or kind == "Reroute":
                todo.extend(ins.values())
    for nid in visual | timed:
        node = prompt.get(nid) or {}
        if node.get("class_type") not in SOURCES:
            continue
        ins = node.get("inputs") or {}
        if nid in visual and nid not in timed:
            node["inputs"] = {**ins, STILL: True}
        elif STILL in ins:
            node["inputs"] = {k: v for k, v in ins.items() if k != STILL}


def inactive_input(kind, key):
    """The same inputs the queue leaves lazy are outside the Director forecast."""
    if key == STILL:
        return True
    if kind == "Succy_Director":
        return key in ("track", "engine_hears", "system", "calls")
    if kind == "Succy_Subject":
        return key == "clip" or key.startswith("voice_")
    if kind == "Succy_Scene":
        import director_scene as S
        return key in ("duration", "attach") or (key in S.PORTS and S.PORTS[key][:2] != ("IMAGE", "refs"))
    return False


def visual_options(kind, options):
    """Project only a copy used for the forecast hash. Never edit a stored widget."""
    if kind == "Succy_Director":
        return {k: v for k, v in options.items() if k in ("family", "out_lock", "out_text")}
    if kind == "Succy_Scene":
        visible = {k: v for k, v in options.items() if k in ("cast", "pics_on", "pics_text", "system")}
        if (options.get("image_mode") or options.get("mode")) == "Text only":
            visible["mode"] = "Text only"
        key = "refs_items"
    elif kind == "Succy_Subject":
        visible, key = dict(options), "items"
        if options.get("subject_type") == "Video":
            visible[key] = []
            return visible
    else:
        return options
    visible[key] = [r for r in options.get(key) or [] if isinstance(r, dict) and r.get("kind") == "image"]
    return visible


def still(graph, nid):
    if graph is None or nid is None:
        return False
    node = graph.get_node(nid) or {}
    return (node.get("inputs") or {}).get(STILL) is True
