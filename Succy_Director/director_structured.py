"""The local writer stages beats. Source words, reference slots and the H3 clock belong to the compiler."""
import json
import re

SYSTEM = "H3 structured"
DEFAULTS = {"line_times": True, "repeat_voice": False, "detail_length": "off", "filler_sounds": False}
GUIDE = ("Plan the scene in English. Write camera, staging and acting in action, using only supplied @names. "
         "Use each cue exactly once in story order. The compiler inserts its exact words after the action. "
         "Set performer only for the person heard in that beat. For an unquoted vocal event put the vocal action in action. "
         "Keep quoted words, timestamps and backend markup out of your prose. Start another shot only for a requested cut. "
         "Describe the room sound and score separately. Preserve the cast positions across a continuing scene. "
         "Use the detail target for the combined action prose. Keep incidental vocalizations out unless called for. "
         "In subjects list each cast name once. In description write, in English, how that subject looks in this scene: the cast "
         "description and picture notes are your source, whatever their language, so translate and select. Leave the name, the "
         "voice and picture numbers out of it; an off-screen voice has no visual description. As marker give fully_preserved "
         "(kept as defined), partially_preserved (used, some features changed), attribute_transfer (features moved onto another "
         "subject) or weak_reference (only broad style or atmosphere), and in why one short reason. New actions or places "
         "invented by the story are not losses.")
MARKERS = ["fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference"]
QUOTES = re.compile(r'"([^"]*)"|“([^”]*)”|«([^»]*)»')
CLOCK = re.compile(r'(?<!\d)(\d{1,3}):([0-5]\d(?:[.,]\d+)?)')
NAME = re.compile(r'@[\w-]+')
VISIBLE = re.compile(r'\b(sign|banner|label|subtitle|cartello|insegna|scritta|text reads|visible text)\b[^.!?\n]*$', re.I)
SIGN_SAYS = re.compile(r"\b(?:sign|banner|label|subtitle|cartello|insegna|scritta)\b\W*(?:(?:which|that|it|che)\s+)?"
                       r"(?:says?|reads?|dice|recita|riporta)\b|\btext reads\b|\bvisible text\b", re.I)
# "points at the sign and whispers": the speech verb joined to the person's action; a sign is never the subject of an "and ..."
SPEAKS = re.compile(r"(?:,\s*|\s)(?:and|then|e|ed|poi)\s+(?:\w+ly\s+)?(?:says?|whispers?|shouts?|asks?|repl(?:y|ies)|murmurs?|"
                    r"mutters?|yells?|dice|sussurra|urla|grida|chiede|risponde|mormora)\b", re.I)


def cues(request, slots, sync):
    people = {s["at"].casefold(): s["at"] for s in slots if s["kind"] == "person"}
    result, end = [], 0
    hashed = re.search(r'#[\w-]+\s*\[', request)      # D-743: with # blocks, a quote outside them is a voice outside the CAST
    for m in QUOTES.finditer(request):
        before = request[end:m.start()]
        text = next(v for v in m.groups() if v is not None)
        who = re.search(r'#([\w-]+)\s*\[[^\]]*$', request[:m.start()])
        names = [people[k] for k in dict.fromkeys(n.casefold() for n in NAME.findall(before)) if k in people]
        owner = people.get("@" + who[1].casefold(), "") if who else names[0] if len(names) == 1 and not hashed else ""
        stamp = list(CLOCK.finditer(before))
        when = int(stamp[-1][1]) * 60 + float(stamp[-1][2].replace(",", ".")) if stamp else None
        visible = VISIBLE.search(before)
        tail = before[visible.start():] if visible else ""
        here = re.split(r"[.!?;\n]", before[:visible.start()])[-1] if visible else ""     # the sign's own sentence
        if visible and NAME.search(here) and not SIGN_SAYS.search(tail) and SPEAKS.search(tail):
            visible = None                    # "@Gibson points at the sign and whispers": his line, not the sign's
        kind = "visible" if visible else "lyrics" if sync else "speech"
        result.append({"id": f"cue_{len(result)+1}", "text": text, "owner": owner, "kind": kind, "time": when})
        end = m.end()
    return result


def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def scene_contract(b, scene, request, options):
    slots = b["slots"]
    track = scene.get("soundtrack") or {}
    inventory = cues(request, slots, track.get("sing"))
    names = {**b["at_tags"], **{s["at"]: f"<Subject {s['n']}>" for s in slots}}
    performers = [s["at"] for s in slots if s["kind"] == "person"]
    string = {"type": "string"}
    beat = record({"action": string, "cue": {"enum": [""] + [q["id"] for q in inventory]},
                   "performer": {"enum": [""] + performers}})
    shot = record({"beats": {"type": "array", "minItems": 1, "items": beat}})
    fields = {"summary": string, "sound": string, "music": string,
              "shots": {"type": "array", "minItems": 1, "items": shot}}
    # Only the full-reference format has definition and retention lines.
    if slots and "subject_definitions" in b["fmt"]["fields"]:
        subject = record({"name": {"enum": [s["at"] for s in slots]}, "description": string,
                          "marker": {"enum": MARKERS}, "why": string})
        fields["subjects"] = {"type": "array", "minItems": len(slots), "maxItems": len(slots), "items": subject}
    schema = record(fields)
    facts = {"mode": scene["mode"], "clock": b["time"], "names": list(names), "cast": slots,
             "media": b["manifest"], "track": track, "effects": b.get("fx_windows") or [],
             "cues": inventory, "request": request, "detail_length": options["detail_length"]}
    route = (b.get("track") or {}).get("route") or (
        "sync" if track.get("lock") else "reference" if track.get("guide") else "window" if track.get("window")
        else "overlay" if track.get("mix") else "writer" if track.get("read_only") else "scene")
    facts["route"] = route
    schema["description"] = f"Scene mode {scene['mode']}, audio route {route}. Allowed references: " + ", ".join(names)
    return schema, facts, names


def writer_request(contract, b, options, continuity, errors, last=""):
    _, facts, _ = contract
    cast = [{"name": s["at"], "kind": s["kind"], "description": s.get("about", ""),
             "pictures": [p.get("note", "") for p in s["pics"]], "voice": (s.get("voice") or {}).get("note", "")}
            for s in b["slots"]]
    effects = [{k: v for k, v in fx.items() if k in ("alias", "hit_s", "after_s", "about")} for fx in facts["effects"]]
    target = {"short": "up to 120 words", "350-500": "350 to 500 words", "off": "no target"}[options["detail_length"]]
    return json.dumps({"request": facts["request"], "cast": cast, "names": facts["names"],
                       "mode": facts["mode"], "audio_route": facts["route"], "cues": facts["cues"],
                       "effects": effects, "clock": facts["clock"], "detail_target": target,
                       "measured_audio_times": b.get("times") or [], "continuity": continuity,
                       "corrections": errors or [], **({"last_answer": last} if last else {})}, ensure_ascii=False)


def validate(value, rule, field="plan"):
    if "enum" in rule:
        if value not in rule["enum"]:
            raise ValueError(f"Unknown {field}: {value}")
    elif rule["type"] == "string":
        if not isinstance(value, str):
            raise ValueError(f"Write text in {field}.")
    elif rule["type"] == "array":
        if not isinstance(value, list) or not value:
            raise ValueError(f"Supply at least one {field}.")
        for item in value:
            validate(item, rule["items"], field)
    else:
        if not isinstance(value, dict) or value.keys() != rule["properties"].keys():
            raise ValueError(f"Supply the required fields in {field}.")
        for k, spec in rule["properties"].items():
            validate(value[k], spec, k)


def compile_plan(api, profile, scene, b, contract, options, answer):
    schema, facts, names = contract
    plan = json.loads(answer)
    validate(plan, schema)
    aliases = {k.casefold(): v for k, v in names.items()}
    inventory = {q["id"]: q for q in facts["cues"]}
    ids, used = {}, []
    notes = [api.note(n["rule"], "warn", n["text"]) for n in scene.get("notes", []) if n.get("rule") == "R37"]
    slots = {s["at"]: s for s in b["slots"]}
    full = b["fmt"]["format"] == "full_ref"
    def prose(value):
        if QUOTES.search(value) or re.search(r'</?(?:d|Subject|Picture|Video|Audio)\b|\(S\d+\)|\[Shot \d+\]', value, re.I):
            raise ValueError("Use the supplied names and cue choices in the plan.")
        def replace(m):
            key = m[0].casefold()
            if key not in aliases:
                raise ValueError("Unknown scene name " + m[0])
            return aliases[key] if full or not aliases[key].startswith("<Subject") else m[0][1:]
        return NAME.sub(replace, value)

    def heard(who):
        return f" (S{ids.setdefault(who, len(ids) + 1)})" if who else ""

    detail, cursor = [], b["time"]["drop_s"]
    for i, shot in enumerate(plan["shots"], 1):
        detail.append(f"[Shot {i}] At {api._mmss(cursor)}")
        for beat in shot["beats"]:
            q = inventory.get(beat["cue"])
            outside = api.outside_sx(b, api._words(q["text"])) if q and not q["owner"] else None    # D-743: never a performer's
            who = (q and q["owner"]) or ("" if outside else beat["performer"])
            action = prose(beat["action"])
            if not q and who:
                subject = prose(who)
                event_id = heard(who)
                action = (action.replace(subject, subject + event_id, 1) if subject in action
                          else subject + event_id + " " + action)
            if action:
                detail.append(action)
            if not q:
                continue
            used.append(q["id"])
            measured = b.get("times") or []
            when = q["time"]
            if when is None:
                when = measured[len(used)-1] if len(used) <= len(measured) else cursor
            if when < b["time"]["drop_s"] or when > b["time"]["drop_s"] + b["time"]["keep_s"]:
                notes.append(api.note("cue time", "warn", f"{q['id']} falls outside the kept scene. Adjust the cue time or duration."))
            stamp = f"At {api._mmss(when)}, " if options["line_times"] else ""
            text = q["text"]
            if q["kind"] == "speech":
                speaker = prose(who) if who else "The speaker"
                language = "" if re.match(r"^\[[\w -]+\]", text) else "[English] "
                detail.append(f"{stamp}{speaker}{f' ({outside})' if outside else heard(who)} says <d>{language}{text}</d>.")
                voice = (slots.get(who) or {}).get("voice") or {}
                if options["repeat_voice"] and voice.get("note"):
                    detail.append("Voice characteristics: " + voice["note"])
                cursor = when + max(.25, len(text.split()) / 3.5)
            elif q["kind"] == "visible":
                detail.append(f'{stamp}The visible text reads "{text}".')
            else:
                detail.append(f'{stamp}{prose(who) if who else "The performer"} mouths "{text}" in sync with the track.')
        if i < len(plan["shots"]):
            cursor = max(cursor, b["time"]["drop_s"] + i*b["time"]["keep_s"]/len(plan["shots"]))
    if used != list(inventory):
        raise ValueError("Place each supplied cue once, in the supplied order.")
    if cursor > b["time"]["drop_s"] + b["time"]["keep_s"] + .001:
        notes.append(api.note("duration", "warn", "The last line may extend beyond the cut. Lengthen the scene or adjust your cue times."))
    for fx in facts["effects"]:
        if fx.get("hit_s") is not None:
            detail.append(f"At {api._mmss(fx['hit_s'])}, react to the supplied effect.")
    if options["filler_sounds"]:
        detail.append("Between lines, breath and incidental vocal sounds follow the performance.")
    listed = plan.get("subjects", [])
    if "subjects" in schema["properties"] and sorted(x["name"] for x in listed) != sorted(slots):
        raise ValueError("List each cast name once in subjects.")
    subjects = {x["name"]: x for x in listed}
    definitions, retention = [], []
    for s in slots.values():
        tag = names[s["at"]]
        said = subjects.get(s["at"])
        if said:
            desc = prose(said["description"]).strip().rstrip(". ")
            if desc.casefold() == s["name"].casefold():
                desc = ""
            if s["kind"] == "person":
                label = s["name"] + (", " + desc[:1].lower() + desc[1:] if desc else "")
            else:
                label = desc or (s["pics"] or [{}])[0].get("note") or s["name"]
            pics = ", ".join(x["tag"] + (f" ({x['note']})" if x.get("note") else "") for x in s["pics"])
            definitions.append(" ".join((f"{tag} is {label}" + (", shown in " + pics if pics else "") + ".").split()))
            why = prose(said["why"]).strip().rstrip(". ")
            retention.append(f"{tag}: {said['marker']}" + (f" - {why}." if why else "."))
        v = s.get("voice")
        if v:
            sx = f" (S{ids[s['at']]})" if s["at"] in ids else ""
            definitions.append(f"{v['tag']} is the voice-timbre reference for {tag}{sx}. " + (v.get("note") or ""))
        if s.get("sound"):                                # D-740: the sound of an outfit, a prop, a place
            definitions.append(f"{s['sound']['tag']} is the sound/ambience reference for {tag}.")
    for r in b["manifest"]:
        if r["kind"] == "image" and not any(r["tag"] == p["tag"] for s in slots.values() for p in s["pics"]):
            definitions.append(f"{r['tag']} supplies the {r['role'].replace('_', ' ')} image.")
        if r["kind"] == "video":
            definitions.append(f"{r['tag']} supplies the {r['role']} video.")
        if r["kind"] != "audio":
            continue
        marker = "reference"
        if r["role"] == "track":
            if facts["track"].get("lock"):
                marker = "fully_copy"
            elif not facts["track"].get("guide") and not r.get("inspired"):
                marker = "partially_copy"
        if r.get("fx") and not r.get("inspired"):
            marker = "partially_copy"
        if r["role"] != "voice" and not any((s.get("sound") or {}).get("tag") == r["tag"] for s in slots.values()):
            definitions.append(f"{r['tag']} supplies the {r['role'].replace('_', ' ')} sound.")
        retention.append(f"{r['tag']}: {marker}.")
    description = "\n".join(detail)
    length = len(description.split())
    target = options["detail_length"]
    if (target == "short" and length > 120) or (target == "350-500" and not 350 <= length <= 500):
        notes.append(api.note("length", "warn", f"Description is {length} words. Change the writer seed for another take."))
    got = {"subject_definitions": "\n".join(definitions), "retention_analysis": "\n".join(retention),
           "summary": f"[{b['task']}] " + prose(plan["summary"]),
           "detailed_description": description, "integrated_multimodal_description": description,
           "overall_soundscape": prose(plan["sound"]), "non_diegetic_music": prose(plan["music"])}
    if facts["track"].get("lock"):
        got["overall_soundscape"] = "Follow the supplied recording from the first frame to the last."
        got["non_diegetic_music"] = "N/A"
    got = api.audio_tasks(got)
    return api.final(profile, scene, got, b["fmt"]["fields"]), notes, [], "", api.named_final(b, got, [])

