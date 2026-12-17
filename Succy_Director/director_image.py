"""Visual projection of the Director's named writer contract.

The writer fills named fields, the compiler turns them into the single paragraph the still-image model reads: every
<Subject N> defined from its photographs, the target, one relationship each, then the new details. She poses, I number.
"""
import difflib
import re

import director_llm as L
from director_project import actor

# Project the grammar of authored media cues, leaving ordinary prose alone.
_CUE = re.compile(r"#([\w.-]+)\s*" + L._BRACKET, re.S)
_AV = re.compile(r"(?<![\w@])@(?:audio_\d+|ref_clip_\d+|first_frame|last_frame|[\w-]+_(?:voice|clip)_\d+)(?![\w-])"
                 r"|<(?:Audio|Video)\s+\d+>|\(S\d+\)|\[Shot\s+\d+\]|\bAt\s+\d+:\d+(?:\.\d+)?\s*,?", re.I)
_SPEECH = re.compile(r"<d\b[^>]*>.*?</d\s*>", re.I | re.S)
_ROW = re.compile(r"^[\s*>\u2022-]*(@[A-Za-z_](?:[\w.-]*\w)?|<Picture \d+>)\**\s*:\**\s*(.*)$", re.I)
_SUBJECT = re.compile(r"<Subject (\d+)>")
# These are field boundaries, never content of the previous field.
_FIELDS = ("subject_definitions", "detailed_description", "summary", "retention_analysis",
           "overall_soundscape", "non_diegetic_music", "integrated_multimodal_description",
           "presence", "hold", "stage")

NOBODY = re.compile(r"^\W*(?:nobody|no[ -]?one|none|nothing|n/?a)\b", re.I)
# Where a garment sits on the body, in the writer's English and in her stories' Italian: two hats never share one head.
_PLACES = {
    "head": r"headwear|hats?|caps?(?! sleeve)|berets?|helmets?|beanies?|bonnets?|headscar(?:f|ves)|turbans?|fedoras?|cappell\w+|berrett\w+|basco|elmo",
    "torso": r"(?:t-)?shirts?|tees?|blouses?|sweaters?|pullovers?|hoodies?|corsets?|bodices?|tunics?|(?<!on )(?<!at the )(?<!on the )tops?|magli\w+|"
             r"camici(?:a|e)|camicett[ae]|canottier[ae]|felp[ae]|bras?|reggisen[oi]",
    "torso legs": r"dress(?:es)?|gowns?|(?:bath)?robes?|lingerie|bikinis?(?! (?:top|bottom)s?\b)|jumpsuits?|bodysuits?|leotards?|swimsuits?|kimonos?|suits?|vestit[oi]|abit[oi]|camice|tut[ae]|"
                  r"(?:(?<=\bil )|(?<=\bun )|(?<=\bsuo )|(?<=\bcol )|(?<=\bcon )|(?<=\bdel )|(?<=\bquel )|(?<=\bquesto ))body",      # in English it is only her
    "outer": r"jackets?|coats?|blazers?|cardigans?|capes?|cloaks?|giacc\w+|cappott\w+|mantell\w+",
    "legs": r"(?:mini)?skirts?|bikini bottoms?|panties|mutandin[ae]|tanga|trousers|pants|jeans|shorts|leggings|(?:mini)?gonn[ae]|pantalon\w+",
    "legwear": r"legwear|socks?|stockings?|tights|leg ?warmers?|calz[ea]\w*",
    "feet": r"footwear|shoes?|boots?|sneakers?|sandals?|heels|loafers?|slippers?|scarp[ea]|stival\w+|sandal[oi]|tacchi",
    "hands": r"gloves?|mittens?|guant[oi]",
    "neck": r"scar(?:f|ves)|chokers?|neckties?|bow ties?|sciarp[ae]|cravatt[ae]",
    "eyes": r"(?:sun)?glasses|goggles|occhiali"}
_PLACES = [(set(k.split()), re.compile(rf"(?<!no )(?<!without )\b(?:{v})\b", re.I)) for k, v in _PLACES.items()]
_CLOTHES = re.compile(r"\b(?:cloth(?:es|ing)|outfits?|garments?|attire|costumes?)\b", re.I)
_STORY_CLOTHES = re.compile(_CLOTHES.pattern + r"|\b(?:wear\w*|worn|dress\w*|uniforms?|indoss\w+|vest(?:e|on|it)\w*|abiti|divis[ae])\b", re.I)
_BARE = re.compile(r"\b(?:nude|nudity|naked|unclothed|undressed|nud[aeoi]|spogliat[aeoi]|svestit[aeoi])\b(?![ -](?:lip\w*|nail\w*|polish|base|colou?r\w*|tone\w*|shade\w*|at\b|to\b|fading))", re.I)  # the skin, never the nail polish
_OTHER = re.compile(r"\b(?:other|remaining|rest|any|not)\b", re.I)
_RENDERED = re.compile(r"\b(?:render\w*|styl\w+|medium|textures?|palette|colou?rs?|contrast)\b", re.I)
# D-771: what the eyes read wrong and the photograph holds right, unless she speaks of it herself (English or Italian).
_HEAD = re.compile(r"(?<!\bon )(?<!\bon his )(?<!\bon her )(?<!\bon the )(?<!\bon their )(?<!\bin )(?<!\bsulla )\b(?:heads?|chins?|testa|mento)\b", re.I)
_GAZE = re.compile(r"\b(?:gaz(?:e[sd]?|ing)|star(?:es|ed|ing)|stare (?:at|into|up|down|straight|past)|glanc(?:es?|ed|ing)|eye contact|eyes? (?:on|to|towards?|into|up|down|fixed)|"
                   r"eyes? (?:are |is )?(?:cast|dropped|fixed|turned|directed|trained|lowered|raised|lifted)|downcast|cast down(?:wards?)?|look(?:s|ed|ing)? (?:straight |directly |back )?(?:at|to|towards?|into|up|down|left|right|away|out|ahead|over|through)|"
                   r"guard(?:a|ano|are|ando|i|ava|avano)|sguard[oi]|fiss(?:a|ano|are|ando)|occhi (?:su|verso|al|alla|bassi|alzati))\b", re.I)
# A head that only wears a cap says nothing: here it has to move
_MOVES = r"(?:tilt|tip|lean|bow|turn|lower|rais|lift|inclin|angl|cock|droop|dip|bent|bend)\w*"
_TILT = re.compile(rf"\b(?:head|chin)\b(?:\s+[\w-]+){{0,3}}\s+{_MOVES}|\b{_MOVES}(?:\s+[\w-]+){{0,3}}\s+(?:head|chin)\b|\btilt of (?:the|his|her|their) head\b", re.I)
_HERS = re.compile(r"(?:with |and )?(?:she|he|they|her|his|their|the (?:head|chin|gaze|eyes?))\b", re.I)     # goes on about whoever was named last
_SOMEBODY = re.compile(r"\b(?:m[ae]n|wom[ae]n|boys?|girls?)\b", re.I)
_OWNS = re.compile(r"(.*?\b(?:man|woman|boy|girl|person|figure))['\u2019]s\s+(.+)", re.I)     # "the man's bent elbow": him, then his pose
NOUNS = {"cloth": "outfit", "item": "object", "background": "place", "style": "style", "place": "image"}

# The shared rule speaks for the film; a still also has to say who owns the light of an edited photograph.
STYLE_RULE = ("A Style subject decides how the whole picture is rendered, its medium, line, texture, palette and contrast, in one "
              "consistent way for every person, object and place. What its photographs depict stays out of the picture.")
EDIT_STYLE_RULE = ("The source keeps its content, composition and the direction its light comes from. The style decides its "
                   "rendering, palette and contrast.")


def places_of(text):
    return set().union(*(where for where, rx in _PLACES if rx.search(text)))


def without(text, found):
    """Take what `found` matches out of a comma list, with the words that only led to it. Off with the old hat, darling."""
    bits, kept = re.split(r"\s*[,;]\s*(?:and\s+)?|\s+and\s+", text), []
    if not any(map(found, bits)):
        return text
    for bit in bits:
        while bit and found(bit):
            cut = list(re.finditer(r"\s*\b(?:with|wearing|under|beneath|in|plus)\b", bit, re.I))
            bit = bit[:cut[-1].start()].strip() if cut else ""
        if bit:
            kept.append(bit)
    return listed(kept)


def listed(items):
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def visual_request(text):
    def binding(match):
        pics = L._IMG_TAG.findall(match[2])
        return f"#{match[1]} [{' '.join(pics)}]" if pics else ""

    text = _CUE.sub(binding, str(text or ""))
    return re.sub(r"[ \t]{2,}", " ", _AV.sub("", _SPEECH.sub("", text))).strip()


def still_cast(items):
    """What the ✨ of a still has to know of every Subject: whether one of its photographs reaches the sampler (D-476).
    If none does, words are all the model will ever get of it. No photo, no mercy: tell me everything."""
    by_id = {c["id"]: c for c in items}
    return [{**c, "still": True, "full": bool(c.get("images")) and all(by_id.get(i, {}).get("send") is False for i in c["images"])}
            if c["kind"] == "person" else c for c in items]


# D-771: the photograph travels with these words. They only tell the Subject apart, a wrong one would fight the picture.
_SHORT = {
    "Character": ("In one sentence name the hair, the face and the marks on the body that tell this person apart from anybody else. In a "
                  "second sentence name every piece of clothing they wear from the head down, leaving none out, each once, with its colour "
                  "and material. State only what is plainly visible. About what the frame cuts off, say nothing."),
    "Creature": ("Name only what tells this creature apart from anybody else, in one short sentence. State only what the photograph "
                 "shows whole: about what the frame cuts off, say nothing."),
    "Cloth": ("Name every piece of the outfit in this photograph, leaving none out, each once, with its colour and material. "
              "Follow each piece from one end to the other and name whatever is attached to its ends. "
              "State only what is plainly visible. Answer with one plain list in a single sentence."),
    "Item": ("Name this object with its shape, colour and material, in one short sentence. Leave out its surroundings. "
             "State only what is plainly visible."),
    "Background": ("Name this place and its fixed features, each once, with where they stand, in one short sentence. "
                   "Leave out the people. State only what is plainly visible."),
    "Style": ("Say how the picture is rendered, never what it shows: medium, line, surface, palette, light and contrast. "
              "State only what holds for the whole picture. Answer with one short plain paragraph.")}
_STYLES = ("Say how the pictures are rendered, never what they show. These photographs are one style only in what all of them "
           "have in common: medium, line, surface, palette, light and contrast. Check every statement against each photograph by "
           "itself and leave out any that fails in even one, also when it is said of a part of the picture. "
           "Answer with one short plain paragraph.")


def visual_question(role, sex="", full=False, count=1):
    """What the eyes are asked of a Subject's photographs. full = none of them reaches the sampler: every word counts."""
    if full:
        question = (f"Describe the visible {role} for a still image in one plain paragraph. "
                    "Base the description on physical evidence in the selected photographs. "
                    "Distinguish stable identifying detail from the effect of lighting and viewpoint. ")
        question += {
            "Background": "Locate fixed features relative to each other so that adjoining views can be aligned.",
            "Cloth": "Describe how the fabric fits its wearer so it can be transferred to a different body.",
            "Item": "Describe the object itself so its identity survives a change of surroundings.",
            "Style": ("Treat the selected photographs together as one style and describe only how they are rendered: medium, "
                      "technique, line or brushwork, surface texture, palette, and the handling of light and contrast, which here "
                      "belongs to the style rather than to the conditions of the moment. Leave out the people, objects and places "
                      "they depict." + (" State only what all the photographs have in common." if count > 1 else ""))}.get(role, "")
    else:
        question = _STYLES if role == "Style" and count > 1 else _SHORT.get(role, _SHORT["Character"])
    if role in ("Character", "Creature") and sex in ("M", "F"):
        question += " Use the subject's stated pronouns " + ("he and his." if sex == "M" else "she and her.")
    return question.strip()


def brief(profile, project, scene, *, read, max_images, offset, send):
    by_id = L._cast(project)
    seg = next(s for s in project["segments"] if s["uid"] == scene["uid"])
    refs = profile.refs(scene)
    fmt = profile.prompt_format(scene)
    request = visual_request(L._request_of(scene))
    story = request.split(L.CORRECTION_LAST)[0]         # an Inspector correction carries the old prompt along: that is no wish of hers
    active = [by_id[i] for i in seg.get("who", ()) if i in by_id]
    names = [c["name"] for c in active]
    tags = L._at_tags(refs, by_id)
    binds = L.image_binds(request, names, tags)
    edit = (scene.get("edit_source") or {}).get("tag", "")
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
            # The photograph being edited stays the canvas, even when it also shows somebody of hers
            owners[tag] = None if r["tag"] == edit else binds.get(tag)
        notes[tag] = L._plain(photo)
        media.append(L._hash_of(item, k, by_id))
        if send and read and len(parts) + offset[0] < max_images:
            path = read(photo.get("file"))
            part = L.image_part(path) if path else None
            if part:
                parts.append(part)
    people = [c["name"] for c in by_id.values() if actor(c)]
    roles = {c["name"]: c.get("subject_type", "Character") for c in active}
    b = {"still": True, "n": scene["n"], "request": request, "story": story, "fmt": fmt, "timing": "",
         "manifest": refs, "parts": parts, "media": media, "at_tags": tags,
         "tags": {r["tag"]: r["role"] for r in refs}, "owners": owners, "picture_notes": notes,
         "people": people, "bare": [c["name"] for c in active if actor(c)],
         "absent": [name for name in people if name not in roles],
         "props": {c["name"]: roles[c["name"]] for c in active if not actor(c)},
         "sexes": {c["name"].lower(): str(c.get("sex", "")).lower() for c in active if actor(c)}}
    # Keep both the writer's reading order and its internal labels aligned with the actual photo stream.
    b["slots"] = sorted(L.subject_slots(b), key=lambda s: min((p["n"] for p in s["pics"]), default=len(refs) + 1))
    by_name = {c["name"]: c for c in active}
    for number, slot in enumerate(b["slots"], 1):
        item = by_name.get(slot["name"], {})
        slot.update(n=number, source=any(p["tag"] == edit for p in slot["pics"]),
                    look=str((not slot["pics"] and item.get("look_full")) or item.get("look_note") or ""),
                    sex=b["sexes"].get(slot["name"].lower(), ""), creature=roles.get(slot["name"]) == "Creature",
                    also=[edit] if slot["kind"] == "person" and binds.get(edit) == slot["name"] else [])
    b["edit"] = edit
    wish = str(by_id[scene["edit_source"]["ref"]].get("focus") or "").strip() if edit else ""
    if not (_HEAD.search(wish) or _GAZE.search(wish)):  # any other focus was a question for the eyes: they answered it
        wish = ""
    hers = L.AT_WORD.sub("", f"{story}\n{wish}")
    b["hers"] = {"tilt of the head": bool(_HEAD.search(hers)), "gaze": bool(_GAZE.search(hers))}
    b["poses"] = {s["at"].lower() + ".pose": {"n": len(b["slots"]) + i, "slot": s} for i, s in
                  enumerate((s for s in b["slots"] if s["kind"] == "person"), 1)} if edit else {}
    b["idle"] = [s["at"] for s in b["slots"] if s["kind"] == "place" and not s["source"] and s["pics"][0]["tag"] not in story
                 and not re.search(re.escape(s["at"]) + r"(?![\w-])", story, re.I)]
    if refs and not b["poses"] and not any(s["kind"] == "cloth" or s["pics"] and s["kind"] in ("person", "place") for s in b["slots"]):
        fmt["fields"].remove("retention_analysis")          # only things the code answers for: no line is owed
    b["format"] = answer_format(b)
    lines = ["The selected references describe one composition. Only the active views support visible detail."] if refs else []
    if source := scene.get("edit_source"):
        handle = by_id[source["ref"]].get("tag", "")
        size = by_id[source["ref"]]
        size = f" It measures {size['w']} by {size['h']} pixels." if size.get("w") and size.get("h") else ""
        lines.append(f"{source['tag']} is the source image to edit ({handle}).{size} Use the Cast subjects to make only the changes "
                     "requested by the story. Everything else in the source remains, including its lettering, composition, "
                     "framing, lighting and background wherever the request leaves them unchanged.")
        if wish:
            lines.append(f"  The REQUEST also says of {source['tag']}: {wish}")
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
            words = person.get("look_note") if photos or person.get("images_off") and not person.get("images") else ""
            if person["id"] in seg.get("words", ()):        # no photo of theirs goes out: all the words do (a tile off in the CAST says nothing)
                words = person.get("look_full") or person.get("look_note")
            about = L._about({**person, "look_note": scoped or words},
                             voice=False).strip()
            if about:
                about = ("SELECTED PHOTO DESCRIPTION " if scoped else "GLOBAL IDENTITY ") + about
        lines.append(" ".join(filter(None, (slot["at"], roles.get(name, "Scene reference"), about))))
        for pic in slot["pics"]:
            lines.append(f"  {pic['at'] or pic['tag']} {pic['note']}".rstrip())
        if roles.get(name) == "Background" and len(photos) > 1:
            lines.append(L.VIEWS_RULE + ".")
    if any(slot["kind"] == "style" for slot in b["slots"]):
        lines.append(STYLE_RULE + (" " + EDIT_STYLE_RULE if edit else ""))
    for row in seg.get("read", ()):
        item = by_id.get(row["ref"], {})
        if item.get("kind") == "image" and L._plain(item):
            lines.append(f"Written context for {row['role']} without a picture number. {L._plain(item)}")
    b["header"] = "\n".join(lines)
    return b


# D-773: both hands on the rail AND one on her cap? Three hands. What the REQUEST moves is told once, where it ends up.
_POSED, _TAKEN = "their pose, expression, brows, eyelids and mouth", "the clothing the story hands over from them"


def echoed(text, asked):
    """The form handed back unfilled: nothing in it but the words that asked. "Her pose, mouth and eyes", yes, dear, which ones?"""
    def words(x):
        return set(re.findall(r"[a-z]+", x.lower())) - {"a", "an", "the", "his", "her", "their", "and", "or", "of", "in"}
    return words(text) <= words(asked)


def answer_format(b):
    """The fields, with the handles each one owes. Her Cast fills the form, nobody leaves it blank."""
    slots, fields = b["slots"], b["fmt"]["fields"]
    head = "Return these fields in order, each name followed by a colon\n"
    if "subject_definitions" not in fields:
        return head + "\n".join(fields)
    told = [s["at"] for s in slots if s["pics"] and s["kind"] in ("person", "place")]
    defined = "subject_definitions, one line for each of " + " ".join(s["at"] for s in slots)
    if any(s["kind"] == "person" and s["pics"] for s in slots):
        defined += (". A person is told apart by hair, face and marks of the skin. Of the clothing a photographed person keeps, name only the pieces inside the final framing, each by its bare noun, "
                    "with no colour, material or detail")
    rows = [defined, "summary"]
    rows += ["retention_analysis, with these lines"] if "retention_analysis" in fields else []
    rows += [f"  {at}: what remains | what changes" for at in told]
    rows += [f"  {s['at']}: the handle or a short description of whoever wears it, or nobody" for s in slots if s["kind"] == "cloth"]
    asked = "".join(f", the {part} the REQUEST asks for" for part, said in b["hers"].items() if said)
    rows += [f"  {p['slot']['at']}.pose: the one person of the source image replaced by {p['slot']['at']}, nobody else | {_POSED}{asked} | "
             f"{_TAKEN}, or nothing. A part of that body the REQUEST puts elsewhere is left out of the pose: detailed_description says where it goes. "
             f"When {p['slot']['at']} replaces nobody write only {p['slot']['at']}.pose: nobody" for p in b["poses"].values()]
    last = "detailed_description, only what " + ("the request changes in the source image" if b["edit"] else "no photograph shows")
    if kept := [part for part, said in b["hers"].items() if not said and b["poses"]]:
        last += (f". Whoever takes a place keeps the {' and the '.join(kept)} that the source image holds, so no field says what "
                 f"{'they are' if len(kept) > 1 else 'it is'}")
    return head + "\n".join(rows + [last])


def rows_of(text):
    """`@handle: words` lines -> [(handle, words)]. A line without a handle goes on with the one above."""
    out = []
    for line in str(text or "").splitlines():
        if m := _ROW.match(line):
            out.append([m[1], m[2]])
        elif out and line.strip():
            out[-1][1] += " " + line.strip()
    return [(handle, " ".join(words.split()).strip(" *.")) for handle, words in out]


def enumerated(text):
    """A bare comma list reads as a sentence: the last item gets its `and`."""
    bits = text.split(", ")
    return text if len(bits) < 2 or re.match(r"with\b", bits[-1]) or re.search(r"\band\b", bits[-1].split(" with ")[0]) else listed(bits)


def the(words):
    return words if re.match(r"(?:the|an?|his|her|their|both|every|all)\b|\w+['\u2019]s\b", words, re.I) else "the " + words


def phrase(text):
    """One side of a relationship as a plain list, ready to follow `keeping` or `changing`."""
    text = re.sub(r"^\W*(?:is\s+)?(?:fully|partially)[ _]preserved\W*|^\W*(?:what\s+)?(?:remains?|changes?|keeps?)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\s+(?:(?:all\s+)?(?:remains?|stays?)(?:\s+(?:the same|unchanged))?|changes?|(?:is|are)\s+(?:preserved|kept|unchanged))$", "",
                  text.strip(" ,;."), flags=re.I)
    return "" if NOBODY.match(text) else text.strip(" ,;.")


def compile_names(b, got):
    """Compile roles from the manifest, never from an ordering guessed by the writer.
    -> (fields with <Subject N> inside, notes, the parts the final paragraph is made of)"""
    slots, notes = b["slots"], []
    subjects = {s["at"].lower(): f"<Subject {s['n']}>" for s in slots}
    subjects.update({k: f"<Subject {p['n']}>" for k, p in b["poses"].items()})
    aliases = {**b["at_tags"], **subjects}
    owners = {p["tag"]: s["at"].lower() for s in slots for p in s["pics"]}
    unknown = set()

    off = {x.lower() for x in b["absent"]}

    def numbers(key):
        return re.findall(r"\d+", key)

    def meant(key):
        """A handle with one slipped letter is still hers: "@Ssuccubus" answers to @Succubus. Numbers never slip."""
        if key in aliases or key in off:
            return key
        near = difflib.get_close_matches(key, aliases, n=2, cutoff=0.9)
        return near[0] if len(near) == 1 and numbers(near[0]) == numbers(key) else key

    def replace(m):
        key = meant(m[0].lower())
        if key not in aliases:
            unknown.add(m[0])
        return aliases.get(key, m[1])

    def own(field):
        out, rows = {}, rows_of(got.get(field))
        owed = [k for k in b["poses"] if k not in (meant(h.lower()) for h, _ in rows)]
        for handle, words in rows:
            low = meant(handle.lower())
            if low not in aliases and low.endswith(".pose") and len(owed) == 1 and low.removesuffix(".pose") not in {*aliases, *off} and numbers(low) == numbers(owed[0]):
                low = owed.pop()        # one place to take, one line that takes it: however she is spelled, it is her
            key = owners.get(aliases.get(low, handle), low)
            if key in subjects:
                out[key] = L.AT_WORD.sub(replace, words)
            else:
                unknown.add(handle)
        return out

    prose = {f: L.AT_WORD.sub(replace, visual_request(got.get(f, ""))) for f in ("summary", "detailed_description")}
    for s in slots:             # "the freckled succubus": her name is a handle, never a word the picture could take at its letter
        if s["kind"] == "person" and s["pics"]:
            name = re.escape(s["name"])
            said = re.search(rf"(?<![@#\w]){name}\b", b["story"], re.I)
            rx = rf"(?<![\w@])(?:(?i:the|an?)\s+(?:[\w-]+\s+){{0,2}}(?i:{name})|{name})(?![\w-])"
            label = subjects[s["at"].lower()]
            prose = prose if said else {f: re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d|(' + rx + ")", lambda m: label if m[1] else m[0], x)
                                        for f, x in prose.items()}
    details, told = own("subject_definitions"), own("retention_analysis")
    for key, words in details.items():
        if any(owners.get(pic) != key for pic in L.PIC.findall(words)):
            notes.append(L.note("L13", "block", f"{key} must be defined by its own selected photographs."))
    by_key = {s["at"].lower(): s for s in slots}
    for part in (details, told):
        for key in part:
            mine, bar, rest = L.PIC.sub("", part[key]).strip(" ,.").partition("|")          # past the bar she may speak of somebody else
            part[key] = L.sex_words(mine, by_key.get(key, {}).get("sex", "")) + bar + rest
    for item in sorted(unknown):
        notes.append(L.note("L2", "block", f"{item} has no active visual reference in this scene."))
    parts = {"details": details, "told": told, "subjects": subjects}
    if b["manifest"]:
        notes += dress(b, parts)
        for s in slots:
            key = s["at"].lower()
            if key not in details:
                notes.append(L.note("L21", "warn", f"{s['at']} has no definition from the writer: its photographs speak alone."))
            if (s["pics"] and not s["source"] and key not in (x.lower() for x in b["idle"]) and s["n"] not in parts["wearer"]
                    and prose["detailed_description"] and not any(subjects[key] in x for x in prose.values())):
                notes.append(L.note("L3", "block", f"{s['at']} never appears in summary or detailed_description: call it by its handle."))
            if s["pics"] and s["kind"] in ("person", "place") and not told.get(key):
                notes.append(L.note("L21", "warn", f"{s['at']} has no relationship from the writer: a general one is used."))
    rows = []
    for s in slots:
        photos = ", ".join(p["tag"] for p in s["pics"])
        rows.append(f"{subjects[s['at'].lower()]} is {s['name']}" + (f", {details[s['at'].lower()]}" if details.get(s["at"].lower()) else "")
                    + (f", shown in {photos}" if photos else "") + ".")
    return {"subject_definitions": "\n".join(rows), **prose}, notes, parts


def dress(b, parts):
    """Who wears which Cloth, who takes whose place, and what each of them can no longer be said to keep."""
    details, told, subjects, notes = parts["details"], parts["told"], parts["subjects"], []
    people = [s for s in b["slots"] if s["kind"] == "person"]
    story = L.AT_WORD.sub("", b["story"])
    spoken, worn = places_of(story), {s["n"]: [] for s in people}
    parts["wearer"], parts["pose"] = {}, {}
    for s in b["slots"]:
        if s["kind"] != "cloth":
            continue
        line = told.get(s["at"].lower(), "")
        named = [p for p in people if f"<Subject {p['n']}>" in line]
        if not named and not NOBODY.match(line) and len(people) == 1 and not (b["edit"] and line):
            named = people
        if named:
            parts["wearer"][s["n"]] = listed([f"<Subject {p['n']}>" for p in named])
        elif line and not NOBODY.match(line):
            parts["wearer"][s["n"]] = line
        elif not line and (people or b["edit"]):
            notes.append(L.note("L39", "warn", f"Nobody is said to wear {s['at']}: name who does in the story."))
        text = " ".join([details.get(s["at"].lower(), ""), s["look"], *(p["note"] for p in s["pics"])])
        for p in named:
            worn[p["n"]].append((f"<Subject {s['n']}>", s["at"], places_of(text)))
    for key, pose in b["poses"].items():
        line, s = told.get(key, ""), pose["slot"]
        if NOBODY.match(line):
            continue
        bits = [x.strip(" .") for x in line.split("|")] + ["", "", ""]
        who = re.sub(r",?\s*(?:and\s+)?nobody else$", "", bits[0])        # the form's own words
        who = re.sub(r"^(?:the\s+)?<Subject \d+>['\u2019]s\s+|\s*\b(?:(?:who is |being )?replaced by|of|in|from)\s+<Subject \d+>", "", who)
        posed, taken = phrase(bits[1]), phrase(bits[2])
        posed = "" if echoed(posed, _POSED + " eyes gaze tilt head face expression position") else posed
        taken = "" if echoed(taken, _TAKEN) else taken
        if who and posed:
            b.setdefault("posed", {})[key] = (who, posed, taken)
        elif key in b.get("posed", {}):     # asked again for something else, the form came back blank: what was well said stands
            who, posed, taken = b["posed"][key]
        if not who or not posed:
            notes.append(L.note("L40", "block", f"{s['at']}.pose must say whom {s['at']} replaces in the source image, with their pose "
                                                "and expression, or nobody." + (" After the first bar tell how that person's body, brows, eyelids and mouth are in the "
                                                                          "source image, not the words of this form." if who and not posed else "")))
        if not who:
            continue
        if owns := _OWNS.fullmatch(who):
            who, posed = owns[1], ", ".join(filter(None, (the(owns[2]), posed)))
        for part, rx in (("tilt of the head", _HEAD), ("gaze", _GAZE)):
            if posed and b["hers"][part] and not rx.search(posed):
                notes.append(L.note("L40", "block", f"The REQUEST speaks of the {part}: {s['at']}.pose must say it in the same words."))
        for part, rx in (("tilt of the head", _HEAD), ("gaze", _GAZE)):
            if not b["hers"][part]:         # "the dropped gaze with eyes nearly shut": the gaze goes, the eyes stay shut
                posed = without(re.sub(r"[^,;]+", lambda m: re.sub(r"\s+with\s+", ", ", m[0]) if rx.search(m[0]) else m[0], posed), rx.search)
        posed = re.sub(r"\b(?:his|her|their)(?=\s+(?!(?:and|with|while|as|from|in|on|at|to|or)\b)\w)", "the", posed, flags=re.I)  # nobody's yet
        if taken and not (spoken or _STORY_CLOTHES.search(story)):
            notes.append(L.note("L40", "info", f"The story hands over no clothing: {s['at']} keeps their own."))
            taken = ""
        if not taken:
            posed = without(posed, lambda x: places_of(x) or _CLOTHES.search(x))
        parts["pose"][s["n"]] = {"n": pose["n"], "who": who, "pose": posed, "taken": taken}
        if taken:
            worn[s["n"]].append((f"<Subject {pose['n']}>", "the clothing taken over", places_of(taken)))
    parts["worn"], again = worn, []
    for s in people:
        key = s["at"].lower()
        new = set().union(*(where for _, _, where in worn[s["n"]]))
        sides = told.get(key, "").split("|")
        for text, put in ((details.get(key, ""), lambda t: details.update({key: t})),
                          (sides[0], lambda t: told.update({key: "|".join([t + " ", *sides[1:]])}))):
            old = places_of(text) & new
            if not old:
                continue
            by = listed([at for _, at, where in worn[s["n"]] if where & old])
            said = (f"{by} replaces what {s['at']} wears in the same place ({listed(sorted(old))}): leave the old garment out of the "
                    f"definition of {s['at']} and out of what remains")
            if old & spoken:            # the story talks about that place: asked once, then the writer's reading of it stands
                said += ", unless the REQUEST asks to keep it."
                again.append(L.note("L41", "warn", said + L.ASKED) if b.get("asked_old") else L.note("L41", "block", said))
            else:
                notes.append(L.note("L41", "block", said + "."))
            put(without(text, lambda x: places_of(x) & new and not places_of(x) & spoken))
    b["asked_old"] = b.get("asked_old") or bool(again)
    notes += again
    # D-773: a wardrobe told in full moves the camera back to show it. Asked once, then the writer's reading stands.
    if b["poses"] and not b.get("asked_bare") and not (spoken or _STORY_CLOTHES.search(story)):
        for s in people:
            long = [x for x in re.split(r"\s*[,;]\s*(?:and\s+)?", details.get(s["at"].lower(), "")) if places_of(x) and len(x.split()) > 4]
            if s["pics"] and len(long) > 1:
                b["asked_bare"] = True
                notes.append(L.note("L41", "block", f"The definition of {s['at']} tells the clothing in full, and the photographs already show it: "
                                                    "keep only the pieces inside the final framing, each by its bare noun."))
    return notes


def check(b, got, order):
    fields = b["fmt"]["fields"]
    notes = L.field_notes(got, fields, order)
    body = "\n".join(got.get(f, "") for f in fields)
    desc = got.get("detailed_description", "")
    if desc and not re.search(r"[^\W\d_]{2,}", re.sub(r"<[^>]*>", "", desc)):
        notes.append(L.note("L33", "block", "Describe the visible composition in words."))
    if L.META_WORDS.search(got.get("summary", "")) or L.META_WORDS.search(desc):
        notes.append(L.note("L34", "block", "Only the visible result belongs in the picture."))
    for tag in sorted({m[0] for m in L.TAG.finditer(body)} - b["tags"].keys()):
        notes.append(L.note("L2", "block", f"{tag} has no selected photograph."))
    for name in b["absent"]:
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", body, re.I):
            notes.append(L.note("L18", "block", f"{name} is outside the selected cast."))
    for at in b["idle"]:
        notes.append(L.note("L42", "warn", f"{at} is sent but the story never names it: say what it gives to the picture, or switch it off."))
    # Lettering she quoted may be in any script
    unquoted = {f: L._QUOTED.sub("", got.get(f, "")) for f in fields}
    return notes + L.script_notes(unquoted, fields) + L.picture_owner_notes(b, got)


def noun_of(s):
    if s["kind"] == "person":
        return "creature" if s["creature"] else {"m": "man", "f": "woman"}.get(s["sex"], "person")
    return NOUNS[s["kind"]]


def definition(s, detail, pose):
    """`The woman in <Picture 1>, ..., is <Subject 1>.` Every photograph by its own number."""
    pics = listed([p["tag"] for p in s["pics"]] + s["also"])
    detail = re.sub(r"^(?:an?|the)\s+", "", detail, flags=re.I) if s["kind"] == "place" and not s["source"] else detail
    lead, many = "The " + noun_of(s) + " in ", len(s["pics"]) > 1
    if s["kind"] == "person":       # "a freckled woman in a cap" already says who she is: once is enough
        m = re.match(rf"(?:an?\s+|the\s+)?((?:[\w-]+\s+){{0,5}}{noun_of(s)})\b(?!['\u2019])[\s,]*", detail, re.I)
        lead, detail = (f"The {m[1]} in ", detail[m.end():]) if m else (lead, detail)
    if s["source"]:
        lead = "The scene in "
        if pose:
            detail = ", ".join(filter(None, (detail, "apart from " + listed([the(p["who"]) for p in pose]))))
    elif s["kind"] == "place":
        head, _, detail = (detail or s["pics"][0]["note"] or "visible content").partition(",")
        lead = f"The {head.strip()} in "
    elif s["kind"] == "style":
        lead = "The visual style " + ("shared by " if many else "of ")
    elif s["kind"] == "background" and many:
        lead = "The single place seen in "
    return f"{lead}{pics}" + (f", {detail.strip()}," if detail.strip() else "") + f" is <Subject {s['n']}>."


def untouched(b, s, parts):
    """The edited scene survives whole only when somebody else's place is all that was taken from it."""
    keep, bar, change = parts["told"].get(s["at"].lower(), "").partition("|")
    whole = re.search(r"\bfully[ _]preserved\b", keep, re.I) or bar and not phrase(change)
    return bool(whole and parts["pose"] and not any(x["kind"] == "style" for x in b["slots"]))


def relation(b, s, parts):
    """One relationship per Subject. The code answers for what an outfit, a prop, a place or a style may bring along."""
    me, pics, kind = f"<Subject {s['n']}>", listed([p["tag"] for p in s["pics"]]), s["kind"]
    if kind == "cloth":
        wearer = parts["wearer"].get(s["n"])
        return (f"{me} supplies only the garments, with their cut, material, color and details" + (f", transferred to {wearer}" if wearer else "")
                + f"; the wearer, pose, background and page labels of {pics} are not part of the target image.")
    if kind == "item":
        return f"{me} supplies only the object itself; the surroundings and people of {pics} are not part of the target image."
    if kind == "background":
        return f"{me} supplies only the place; the people in {pics} are not part of the target image."
    styled = any(x["kind"] == "style" for x in b["slots"])
    if kind == "style":
        source = next((f"<Subject {x['n']}>" for x in b["slots"] if x["source"]), "")
        return (f"{me} supplies only the medium, line, texture, palette and " + ("contrast" if source else "handling of light")
                + " transferred to the whole image" + (f", while the light keeps the direction it has in {source}" if source else "")
                + f"; the people, objects, places and composition of {pics} are not part of the target image.")
    line = parts["told"].get(s["at"].lower(), "")
    keep, _, change = line.partition("|")
    if "|" in change:       # bars used as commas: a list of what remains, with no second side
        keep, change = re.sub(r"\s*\|\s*", ", ", line), ""
    keep, change = enumerated(phrase(keep)), enumerated(phrase(change))
    swapped = bool(parts["pose"])
    if s["source"]:
        if untouched(b, s, parts):
            return f"{me} is fully preserved."
        if swapped:         # who leaves is said once, with who comes in: the rest of her line is what else changes
            def stems(x):
                return {w[:4] for w in re.findall(r"[a-z]{3,}", x.lower())} - {"the", "and", "with"}
            leaving = set().union(*(stems(p["who"]) for p in parts["pose"].values()))
            keep = without(keep, lambda x: any(x.lower().startswith(p["who"].lower() + mark) for p in parts["pose"].values() for mark in ("'s", "\u2019s")))
            rest = without(change, lambda x: re.match(r"(?:his|her|their)\b", x, re.I) or leaving & stems(x) or places_of(x))
            change = ", ".join(filter(None, (listed([f"{the(p['who'])}, whose place <Subject {n}> takes" for n, p in parts["pose"].items()]), rest)))
        if styled:
            keep = without(keep, _RENDERED.search)
            keep = re.sub(r"(^|, |and )(?:the )?light(?:ing)?(?=$|,| and )", r"\1direction of light", keep, flags=re.I)
        keep = keep or "the people, objects, place, composition and direction of light that the change does not touch"
        change = change or ("" if styled else "only what the target image describes as different")
    elif kind == "place":
        if not keep or not change:
            return f"{me} supplies only this content; the rest of {pics} is not part of the target image."
    else:
        worn, pose = parts["worn"][s["n"]], parts["pose"].get(s["n"])
        new = listed([tag for tag, _, _ in worn])
        bare = not new and _BARE.search(" ".join((b["story"], s["look"], parts["details"].get(s["at"].lower(), ""))))
        if pose:            # what the place decides is not hers to keep
            keep = without(keep, lambda x: echoed(x, _POSED + " eyes gaze tilt head position scale"))
        if pose and keep and not re.search(r"\b(?:identity|faces?|facial|features|likeness)\b", keep, re.I):
            keep = enumerated(f"identity, {keep}")
        if bare:
            keep = without(keep, lambda x: places_of(x) or _CLOTHES.search(x))
        if new:
            rest = without(keep, lambda x: _CLOTHES.search(x) and not _OTHER.search(x))
            keep = rest if rest == keep or not rest else f"{rest}, with any clothing that {new} does not replace"
        elif pose and not bare and not (_STORY_CLOTHES.search(b["story"]) or places_of(b["story"])):
            if keep and not (places_of(keep) or _CLOTHES.search(keep)):
                keep += ", with the same clothing"
        keep = keep or ("the identity, face, hair and body shape" + (f", with any clothing that {new} does not replace" if new else "" if bare else ", with the same clothing"))
        if pose:            # taking a place always costs the same things
            change = "the pose, position, scale, expression and lighting"
        change = change or "the pose, lighting, framing and surroundings"
        if new and not (places_of(change) or _CLOTHES.search(change)):
            change += f", with the clothing supplied by {new}"
    if styled and not _RENDERED.search(change):
        change = ", with ".join(filter(None, (change, "the medium, texture, palette and contrast of the rendering")))
    if re.search(r"\b(?:remains?|stays?|changes?|becomes?)\b", keep + " " + change, re.I):
        return f"{me} is partially preserved; {keep}; {change}."
    return f"{me} is partially preserved, keeping {keep} while changing {change}."


def pose_lines(b, s, pose):
    """The one who leaves lends the pose, never the wardrobe, unless the story strips them."""
    label, pic = f"<Subject {pose['n']}>", b["edit"]
    also = f" and the {re.sub(r'^(?:the|an?|his|her|their) +', '', pose['taken'], flags=re.I)}" if pose["taken"] else ""
    kept = [part for part in ("tilt of the head", "gaze") if not b["hers"][part]]       # what she speaks of is hers, the photo keeps the rest
    posed = ", ".join(filter(None, (pose["pose"], kept and f"with {listed(['the ' + x for x in kept])} exactly as in {pic}")))
    return (f"The pose, position and expression{also} of {the(pose['who'])} in {pic}" + (f", {posed}," if posed else "") + f" is {label}.",
            f"{label} supplies only {listed(['the pose', 'position', 'scale', 'expression', *reversed(kept)])}{also} transferred to <Subject {s['n']}>; "
            f"the identity and {'other ' if also else ''}clothing of that person are not part of the target image.")


def paragraph(b, got, parts):
    """Definitions, the target, one relationship each, the new details: one breath, no labels, no names."""
    slots, text = b["slots"], got.get("detailed_description", "")
    sections = [text]
    if b["manifest"]:
        shown, poses = [s for s in slots if s["pics"]], parts["pose"]
        lent = [pose_lines(b, s, poses[s["n"]]) for s in slots if s["n"] in poses]
        target = re.sub(r"^(?:in )?(?:the|this) (?:target |final |finished )?(?:image|picture|scene)\b,?\s*", "", got.get("summary", ""), flags=re.I)
        if target != got.get("summary", ""):
            target = "The target image " + (target if re.match(r"[a-z]+s\b", target) else "shows this scene: " + target)
        else:
            target = "The target image " + (f"shows this scene: {target}" if target else
                                            "brings together " + listed([f"<Subject {s['n']}>" for s in shown]) + " in one composition")
        def gone(s):            # who leaves the scene, when its definition would still bring them along
            said = parts["details"].get(s["at"].lower(), "")
            return [p for p in poses.values() if s["source"] and (untouched(b, s, parts) or (m := _SOMEBODY.search(p["who"]))
                                                                  and re.search(rf"\b{m[0]}\b", said, re.I))]
        sections = [*(definition(s, parts["details"].get(s["at"].lower(), ""), gone(s)) for s in shown), *(x[0] for x in lent),
                    target, *(relation(b, s, parts) for s in shown), *(x[1] for x in lent), text]
    whole = " ".join(x if re.search(r"[.!?][\"'\u201d]?$", x) else x + "." for x in (" ".join(x.split()) for x in sections) if x)
    whole = L.PIC.sub(lambda m: m[0] if m[0] in b["tags"] else "", whole)
    # A subject without a photograph is new to the picture: words, never a number
    bare, met, numbers = {str(s["n"]): s for s in slots if not s["pics"]}, set(), {}
    nouns = [noun_of(s) for s in bare.values()]

    def name(m):
        s = bare.get(m[1])
        if not s:
            used = next((p for p in b["poses"].values() if str(p["n"]) == m[1] and p["slot"]["n"] not in parts.get("pose", {})), None)
            return "the pose" if used else f"<Subject {numbers.setdefault(m[1], len(numbers) + 1)}>"
        noun = noun_of(s)
        if nouns.count(noun) > 1:
            said = s["name"]
        elif m[1] in met or whole[m.end():m.end() + 2] in ("'s", "\u2019s"):
            said = "the " + noun
        else:
            if re.match(r",\s+an?\s", whole[m.end():]):       # the writer already introduces them
                met.add(m[1])
                return "\0"
            said = ("an " if noun[0] in "aeiou" else "a ") + noun
        if m[1] not in met and b["manifest"] and whole[m.end():m.end() + 1] not in ("'", "\u2019"):
            detail = parts["details"].get(s["at"].lower()) or s["look"].strip(" .")
            said += f", {detail}," if detail else ""
        met.add(m[1])
        return said[0].upper() + said[1:] if re.search(r"(?:^|[.!?]\s)$", whole[:m.start()]) else said

    whole = re.sub(r"\0,\s+", "", _SUBJECT.sub(name, whole))
    whole = re.sub(r"\s+(?=[,.;])", "", re.sub(r"\s{2,}", " ", whole))
    whole = re.sub(r",(?=[,.;])", "", whole)
    return whole[:1].upper() + whole[1:]


def about_him(b, parts, sentence):
    """Does this sentence speak of the one whose place is taken, when he and she are not the same sex? By his noun, or by his place."""
    for s in b["slots"]:
        pose = parts["pose"].get(s["n"])
        noun = pose and _SOMEBODY.search(pose["who"])
        if noun and s["sex"] in ("m", "f"):
            male = not re.match(r"w|g", noun[0], re.I)
            if male != (s["sex"] == "m") and re.search(
                    rf"\b{noun[0]}\b|\b{'his' if male else 'her'}\s+(?:[\w-]+\s+)?(?:place|position|spot|seat|stead)\b", sentence, re.I):
                return True
    return False


def strangers(b, parts, written, fixed):
    """The people already in the edited photograph have no handle, so her M / F says nothing of them: a sentence about one of
    them alone, or about the one who leaves, keeps the writer's he or she. Hands off, darling, that one isn't yours."""
    cast = {str(s["n"]) for s in b["slots"] if s["kind"] == "person"} | {str(p["n"]) for p in b["poses"].values()}
    was, now = (re.split(r"(?<=[.!?])\s+", x) for x in (written, fixed))
    if len(was) != len(now):
        return fixed
    return " ".join(w if about_him(b, parts, w) or _SOMEBODY.search(w) and not cast & set(_SUBJECT.findall(w)) else n for w, n in zip(was, now))


def held(b, parts, got):
    """Who takes a place never gets a head or a gaze of the writer's own making: the photograph holds both. Asked once, never cut."""
    enters, notes = {str(n) for n in parts.get("pose", {})}, []
    for part, rx in (("tilt of the head", _TILT), ("gaze", _GAZE)):
        if b["hers"][part] or not enters:
            continue
        for field in ("summary", "detailed_description"):
            who = set()
            for sentence in re.split(r"(?<=[.!?])\s+", got.get(field, "")):
                named = set(_SUBJECT.findall(sentence)) & {str(s["n"]) for s in b["slots"] if s["kind"] == "person"}
                who = named or who
                if who & enters and rx.search(sentence) and (named or _HERS.match(sentence)) and not re.search(r"\bsource (?:image|photograph)\b", sentence, re.I):  # sends back to the photograph: just what was asked
                    at = {f"<Subject {s['n']}>": s["at"] for s in b["slots"]}
                    said = re.sub(r"<Subject \d+>", lambda m: at.get(m[0], "the source"), sentence)
                    near = max(0, rx.search(said).start() - 120) if rx.search(said) else 0
                    notes.append(L.note("L40", "block", f"{field} tells the {part} of somebody who takes a place, and the REQUEST does not. Write this "
                                                        f"sentence again without it, the source image holds it: \"{said[near:near + 240]}\""))
                    break
    return notes


def answer(profile, scene, b, raw):
    parsed, order, _ = L.parse(raw, _FIELDS)
    fields = b["fmt"]["fields"]
    authored = {f: visual_request(parsed[f]) for f in fields if f in parsed}
    got, notes, parts = L.compile_names(b, authored)
    if b["manifest"]:
        got["retention_analysis"] = "\n".join(parts["told"].values())
    notes += L.check(b, {f: got.get(f, "") if authored.get(f) else "" for f in fields}, order)
    written, got = got, L.pronouns_follow_definition(got, b)
    if b["edit"]:
        got.update({f: strangers(b, parts, written[f], got[f]) for f in ("summary", "detailed_description") if f in written})
    ours = {f: " ".join(x for x in re.split(r"(?<=[.!?])\s+", text) if not about_him(b, parts, x)) for f, text in got.items()} if b["edit"] else got
    notes += (held(b, parts, got) if b["edit"] else []) + L.they_notes(got, b) + L.pronoun_notes(ours, b)
    final = paragraph(b, got, parts)
    return final, notes, [], "", final
