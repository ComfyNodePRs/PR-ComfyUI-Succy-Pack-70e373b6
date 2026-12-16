"""Visual projection of the Director's named writer contract.

Subject numbers are internal identities for the shared pronoun checks. Only
photograph numbers belong to the still-image model's input language.
"""
import re

import director_llm as L
from director_project import actor

# Project the grammar of authored media cues, leaving ordinary prose alone.
_CUE = re.compile(r"#([\w.-]+)\s*" + L._BRACKET, re.S)
_AV = re.compile(r"(?<![\w@])@(?:audio_\d+|ref_clip_\d+|first_frame|last_frame|[\w-]+_(?:voice|clip)_\d+)(?![\w-])"
                 r"|<(?:Audio|Video)\s+\d+>|\(S\d+\)|\[Shot\s+\d+\]|\bAt\s+\d+:\d+(?:\.\d+)?\s*,?", re.I)
_SPEECH = re.compile(r"<d\b[^>]*>.*?</d\s*>", re.I | re.S)
_DEFINITION = re.compile(r"^\s*(@[A-Za-z_][\w.-]*|<Picture \d+>)\s*:\s*(.+)$", re.I)
_SUBJECT = re.compile(r"<Subject (\d+)>")
# These are field boundaries, never content of the previous field.
_FIELDS = ("subject_definitions", "detailed_description", "summary", "retention_analysis",
           "overall_soundscape", "non_diegetic_music", "integrated_multimodal_description",
           "presence", "hold", "stage")


def visual_request(text):
    def binding(match):
        pics = L._IMG_TAG.findall(match[2])
        return f"#{match[1]} [{' '.join(pics)}]" if pics else ""

    text = _CUE.sub(binding, str(text or ""))
    return re.sub(r"[ \t]{2,}", " ", _AV.sub("", _SPEECH.sub("", text))).strip()


def visual_question(role, sex=""):
    """Vision and writing share a single instantaneous, physical interpretation."""
    question = (f"Describe the visible {role} for a still image in one plain paragraph. "
                "Base the description on physical evidence in the selected photographs. "
                "Distinguish stable identifying detail from the effect of lighting and viewpoint. ")
    if role == "Background":
        question += "Locate fixed features relative to each other so that adjoining views can be aligned."
    elif role == "Cloth":
        question += "Describe how the fabric fits its wearer so it can be transferred to a different body."
    elif role == "Item":
        question += "Describe the object itself so its identity survives a change of surroundings."
    elif role == "Style":
        question += ("Treat the selected photographs together as one style and describe only how they are rendered: medium, "
                     "technique, line or brushwork, surface texture, palette, and the handling of light and contrast, which here "
                     "belongs to the style rather than to the conditions of the moment. Leave out the people, objects and places "
                     "they depict.")
    elif sex in ("M", "F"):
        question += "Use the subject's stated pronouns " + ("he and his." if sex == "M" else "she and her.")
    return question.strip()


def brief(profile, project, scene, *, read, max_images, offset, send):
    by_id = L._cast(project)
    seg = next(s for s in project["segments"] if s["uid"] == scene["uid"])
    refs = profile.refs(scene)
    fmt = profile.prompt_format(scene)
    request = visual_request(L._request_of(scene))
    active = [by_id[i] for i in seg.get("who", ()) if i in by_id]
    names = [c["name"] for c in active]
    tags = L._at_tags(refs, by_id)
    binds = L.image_binds(request, names, tags)
    owners, notes, selected = {}, {}, {}
    parts, media = [], []
    for r in refs:
        item, tag, k = by_id[r["ref"]], r["tag"], r.get("k") or 1
        photo = item
        if item["kind"] == "person":
            photo = by_id[item["images"][k - 1]]
            if item not in active:
                active.append(item)
            selected.setdefault(item["id"], []).append(photo)
            owners[tag] = item["name"]
        else:
            owners[tag] = binds.get(tag)
        notes[tag] = L._plain(photo)
        media.append(L._hash_of(item, k, by_id))
        if send and read and len(parts) + offset[0] < max_images:
            path = read(photo.get("file"))
            part = L.image_part(path) if path else None
            if part:
                parts.append(part)
    people = [c["name"] for c in by_id.values() if actor(c)]
    roles = {c["name"]: c.get("subject_type", "Character") for c in active}
    b = {"still": True, "n": scene["n"], "request": request, "fmt": fmt, "timing": "",
         "format": "Return these fields in order\n" + "\n".join(fmt["fields"]),
         "manifest": refs, "parts": parts, "media": media, "at_tags": tags,
         "tags": {r["tag"]: r["role"] for r in refs}, "owners": owners, "picture_notes": notes,
         "people": people, "bare": [c["name"] for c in active if actor(c)],
         "absent": [name for name in people if name not in roles],
         "props": {c["name"]: roles[c["name"]] for c in active if not actor(c)},
         "sexes": {c["name"].lower(): str(c.get("sex", "")).lower() for c in active if actor(c)}}
    # Keep both the writer's reading order and its internal labels aligned with the actual photo stream.
    b["slots"] = sorted(L.subject_slots(b), key=lambda s: min((p["n"] for p in s["pics"]), default=len(refs) + 1))
    for number, slot in enumerate(b["slots"], 1):
        slot["n"] = number
    lines = ["The selected references describe one composition. Only the active views support visible detail."] if refs else []
    if source := scene.get("edit_source"):
        handle = by_id[source["ref"]].get("tag", "")
        lines.append(f"{source['tag']} is the source image to edit ({handle}). Use the Cast subjects to make only the changes "
                     "requested by the story. Preserve everything else in the source, including its composition, "
                     "framing, lighting and background wherever the request leaves them unchanged.")
    for slot in b["slots"]:
        name = slot["name"]
        person = next((c for c in active if c["name"] == name), None)
        photos = selected.get((person or {}).get("id"), [])
        views = [p for p in photos if p.get("view")]
        about = ""
        if person:
            scoped = (person.get("scene_looks") or {}).get(L.canonical([p["id"] for p in photos]))
            if views:
                scoped = L.views_text(views)
            about = L._about({**person, "look_note": scoped or (person.get("look_note") if photos else "")},
                             voice=False).strip()
            if about:
                about = ("SELECTED PHOTO DESCRIPTION " if scoped else "GLOBAL IDENTITY ") + about
        lines.append(" ".join(filter(None, (slot["at"], roles.get(name, "Scene reference"), about))))
        for pic in slot["pics"]:
            lines.append(f"  {pic['at'] or pic['tag']} {pic['note']}".rstrip())
        if roles.get(name) == "Background" and len(photos) > 1:
            lines.append(L.VIEWS_RULE + ".")
    if any(slot["kind"] == "style" for slot in b["slots"]):
        lines.append(L.STYLE_RULE)
    for row in seg.get("read", ()):
        item = by_id.get(row["ref"], {})
        if item.get("kind") == "image" and L._plain(item):
            lines.append(f"Written context for {row['role']} without a picture number. {L._plain(item)}")
    b["header"] = "\n".join(lines)
    return b


def compile_names(b, got):
    """Compile roles from the manifest, never from an ordering guessed by the writer."""
    slots, notes = b["slots"], []
    subjects = {s["at"].lower(): f"<Subject {s['n']}>" for s in slots}
    aliases = {**b["at_tags"], **subjects}
    owners = {p["tag"]: s["at"].lower() for s in slots for p in s["pics"]}
    unknown = set()

    def replace(m):
        key = m[0].lower()
        if key not in aliases:
            unknown.add(m[0])
        return aliases.get(key, m[1])

    desc = L.AT_WORD.sub(replace, visual_request(got.get("detailed_description", "")))
    definitions = {}
    for line in got.get("subject_definitions", "").splitlines():
        m = _DEFINITION.match(line)
        if not m:
            continue
        handle = m[1].lower()
        ref = aliases.get(handle, m[1])
        key = owners.get(ref, handle)
        if key not in subjects:
            unknown.add(m[1])
            continue
        words = L.AT_WORD.sub(replace, m[2])
        if any(owners.get(pic) != key for pic in L.PIC.findall(words)):
            notes.append(L.note("L13", "block", f"{m[1]} must be defined by its own selected photographs."))
        definitions[key] = L.PIC.sub("", words).strip(" ,.").strip()
    for item in sorted(unknown):
        notes.append(L.note("L2", "block", f"{item} has no active visual reference in this scene."))
    rows = []
    for s in slots:
        key = s["at"].lower()
        label = subjects[key]
        detail = definitions.get(key, "")
        if label in desc and key not in definitions and b["manifest"]:
            notes.append(L.note("L21", "warn", f"{s['at']} uses its cast identity because its definition was missing."))
        photos = ", ".join(p["tag"] for p in s["pics"])
        identity = s["name"] if s["kind"] != "place" else (s["pics"][0]["note"] or "the reference")
        if detail and detail.casefold() != identity.casefold():
            identity += ", " + detail
        rows.append(f"{label} is {identity}" + (f", shown in {photos}" if photos else "") + ".")
    return {"subject_definitions": "\n".join(rows), "detailed_description": desc}, notes, got


def check(b, got, order):
    fields = b["fmt"]["fields"]
    notes = L.field_notes(got, fields, order)
    body = "\n".join(got.get(f, "") for f in fields)
    desc = got.get("detailed_description", "")
    if desc and not re.search(r"[^\W\d_]{2,}", re.sub(r"<[^>]*>", "", desc)):
        notes.append(L.note("L33", "block", "Describe the visible composition in words."))
    if L.META_WORDS.search(desc):
        notes.append(L.note("L34", "block", "Only the visible result belongs in the picture."))
    used = {m[0] for m in L.TAG.finditer(body)}
    for tag in sorted(used - b["tags"].keys()):
        notes.append(L.note("L2", "block", f"{tag} has no selected photograph."))
    for tag in sorted(b["tags"].keys() - used):
        notes.append(L.note("L3", "block", f"{tag} needs a visual role in the composition."))
    for name in b["absent"]:
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", body, re.I):
            notes.append(L.note("L18", "block", f"{name} is outside the selected cast."))
    return notes + L.script_notes(got, fields) + L.picture_owner_notes(b, got)


def answer(profile, scene, b, raw):
    parsed, order, _ = L.parse(raw, _FIELDS)
    fields = b["fmt"]["fields"]
    authored = {f: visual_request(parsed[f]) for f in fields if f in parsed}
    got, notes, _ = L.compile_names(b, authored)
    if "subject_definitions" in fields and not authored.get("subject_definitions"):
        notes.append(L.note("L1", "block", "The selected photographs need subject_definitions."))
    notes += L.check(b, got, order)
    got = L.pronouns_follow_definition(got, b)
    notes += L.they_notes(got, b) + L.pronoun_notes(got, b)
    labels = {str(s["n"]): s["name"] if s["kind"] != "place" else s["pics"][0]["tag"] for s in b["slots"]}

    def render(text):
        text = _SUBJECT.sub(lambda m: labels.get(m[1], ""), text)
        return L.PIC.sub(lambda m: m[0] if m[0] in b["tags"] else "", text)

    # Strip the internal subject prefix, keeping each identity and its picture bindings once.
    got["subject_definitions"] = re.sub(r"^<Subject \d+> is ", "", got["subject_definitions"], flags=re.M)
    final = L.final(profile, scene, {f: render(got[f]) for f in fields}, fields)
    return final, notes, [], "", final
